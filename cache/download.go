package cache

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	// Packages
	client "github.com/mutablelogic/go-client"
	llama "github.com/mutablelogic/go-llama"
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// ProgressFn is called as a model's file downloads, with the file's name,
// the bytes received, and the size, which is 0 when it isn't known. It's
// called when the download starts, at most twice a second, and when it ends.
// Return an error to stop the download.
type ProgressFn func(file string, received, total int64) error

// download writes a response body to a file, calling the progress function
type download struct {
	f        *os.File
	url      string // URL of the file, before any redirect
	file     string
	fn       ProgressFn
	offset   int64 // Bytes of the file already downloaded, to resume from
	status   int   // Status of the response
	received int64
	total    int64
	last     time.Time
}

// partial is where a partial download is from, so it's resumed only from
// the same URL, and while the file is the same
type partial struct {
	URL  string `json:"url"`
	ETag string `json:"etag"`
}

var _ client.Unmarshaler = (*download)(nil)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// How often the progress function is called, at most
const progressInterval = 500 * time.Millisecond

// The suffixes of a partial download, and of where it's from
const (
	partSuffix = ".part"
	metaSuffix = ".json"
)

// errRestart restarts a download from the start
var errRestart = errors.New("restart download")

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// download writes the source's file to the directory, returning its size.
// It's written to a hidden partial file, which is renamed when it's
// complete. A download which fails keeps it, to resume from, when the server
// gave the file a strong ETag, so it can tell when the file has changed.
func (m *Manager) download(ctx context.Context, src *source, dir string, fn ProgressFn) (int64, error) {
	size, err := m.downloadOnce(ctx, src, dir, fn, true)
	if errors.Is(err, errRestart) {
		size, err = m.downloadOnce(ctx, src, dir, fn, false)
	}
	return size, err
}

// downloadOnce downloads the source's file, resuming the partial file when
// resume is true, and there's one from the same URL
func (m *Manager) downloadOnce(ctx context.Context, src *source, dir string, fn ProgressFn, resume bool) (_ int64, err error) {
	part := filepath.Join(dir, "."+src.file+partSuffix)
	meta := part + metaSuffix

	// Open the partial file, and what it's from, holding the manager's read
	// lock so Prune doesn't remove the directory as it's made
	m.mu.RLock()
	f, err := func() (*os.File, error) {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, err
		}
		return os.OpenFile(part, os.O_CREATE|os.O_WRONLY, 0o644)
	}()
	m.mu.RUnlock()
	if err != nil {
		return 0, err
	}
	d := &download{f: f, url: src.url.String(), file: src.file, fn: fn}
	defer func() {
		f.Close()
		if err != nil && !d.resumable() {
			os.Remove(part)
			os.Remove(meta)
			m.removeEmpty(dir)
		}
	}()

	// Resume from the end of the partial file, when it's from the same URL,
	// and the file hasn't changed, which If-Range checks
	opts := []client.RequestOpt{
		client.OptReqEndpoint(src.url.String()),
		client.OptNoTimeout(),
		client.OptResponse(d.response),
	}
	var from partial
	if info, err := f.Stat(); err == nil && info.Size() > 0 && resume && readJSON(meta, &from) == nil && from.URL == src.url.String() && strongETag(from.ETag) {
		d.offset = info.Size()
		opts = append(opts,
			client.OptReqHeader("Range", fmt.Sprintf("bytes=%d-", d.offset)),
			client.OptReqHeader("If-Range", from.ETag),
		)
	}

	// Download, with no timeout but the context's, as models are large
	if err := m.client.DoWithContext(ctx, client.NewRequestEx(http.MethodGet, types.ContentTypeAny), d, opts...); err != nil {
		return 0, err
	}
	if d.total > 0 && d.received != d.total {
		return 0, llama.ErrOpenFailed.Withf("%s: received %d of %d bytes", src.file, d.received, d.total)
	}

	// Rename the complete file
	if err := f.Close(); err != nil {
		return 0, err
	}
	if err := os.Rename(part, filepath.Join(dir, src.file)); err != nil {
		return 0, err
	}
	os.Remove(meta)
	return d.received, nil
}

// response checks the response's status, before its body is read, and
// records where the partial file is from, so a download which fails can
// resume. A range which can't be satisfied restarts the download.
func (d *download) response(resp *http.Response) error {
	d.status = resp.StatusCode
	switch {
	case resp.StatusCode == http.StatusRequestedRangeNotSatisfiable && d.offset > 0:
		return errRestart
	case resp.StatusCode < 200 || resp.StatusCode > 299:
		return nil
	}
	// A response which isn't the rest of the file replaces the partial file,
	// which is emptied before the new ETag is recorded, so the old bytes are
	// never resumed as the new file's
	if resp.StatusCode != http.StatusPartialContent {
		d.offset = 0
		if err := d.f.Truncate(0); err != nil {
			return err
		}
	}
	etag := resp.Header.Get("ETag")
	if !strongETag(etag) {
		etag = ""
	}
	return writeJSON(d.f.Name()+metaSuffix, partial{URL: d.url, ETag: etag})
}

// resumable returns true when the partial file can be resumed from: it has
// some of the file, from the URL, which has a strong ETag
func (d *download) resumable() bool {
	var from partial
	info, err := os.Stat(d.f.Name())
	return err == nil && info.Size() > 0 && readJSON(d.f.Name()+metaSuffix, &from) == nil && from.URL == d.url && strongETag(from.ETag)
}

// Unmarshal writes the response body, appending it to the partial file
// when it's the rest of it, or replacing it, calling the progress function
func (d *download) Unmarshal(header http.Header, r io.Reader) error {
	if d.status != http.StatusPartialContent {
		d.offset = 0
	} else if start, size, ok := contentRange(header.Get("Content-Range")); !ok || start != d.offset {
		return llama.ErrOpenFailed.Withf("%s: unexpected range %q", d.file, header.Get("Content-Range"))
	} else {
		d.total = size
	}
	if err := d.f.Truncate(d.offset); err != nil {
		return err
	}
	if _, err := d.f.Seek(d.offset, io.SeekStart); err != nil {
		return err
	}
	d.received = d.offset
	if d.total == 0 {
		if size, err := strconv.ParseInt(header.Get(types.ContentLengthHeader), 10, 64); err == nil && size > 0 {
			d.total = size
		}
	}
	if err := d.progress(true); err != nil {
		return err
	}
	if _, err := io.Copy(d, r); err != nil {
		return err
	}
	return d.progress(true)
}

// Write writes to the file, calling the progress function at most every
// progressInterval
func (d *download) Write(p []byte) (int, error) {
	n, err := d.f.Write(p)
	d.received += int64(n)
	if err != nil {
		return n, err
	}
	return n, d.progress(false)
}

// progress calls the progress function, when it's time to, or always
func (d *download) progress(always bool) error {
	if d.fn == nil || (!always && time.Since(d.last) < progressInterval) {
		return nil
	}
	d.last = time.Now()
	return d.fn(d.file, d.received, d.total)
}

// contentRange returns the start, and the size of the file, of a
// Content-Range header, such as bytes 100-199/200, when the size is known
func contentRange(value string) (int64, int64, bool) {
	var start, end, size int64
	if _, err := fmt.Sscanf(value, "bytes %d-%d/%d", &start, &end, &size); err != nil || start > end || end >= size {
		return 0, 0, false
	}
	return start, size, true
}

// strongETag returns true when the ETag is a strong one, which If-Range
// needs, and not a weak one, such as W/"abc"
func strongETag(etag string) bool {
	return strings.HasPrefix(etag, `"`) && strings.HasSuffix(etag, `"`) && len(etag) >= 2
}
