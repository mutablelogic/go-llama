package cache

import (
	"context"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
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
	w        io.Writer
	file     string
	fn       ProgressFn
	received int64
	total    int64
	last     time.Time
}

var _ client.Unmarshaler = (*download)(nil)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// How often the progress function is called, at most
const progressInterval = 500 * time.Millisecond

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// download writes the source's file to the directory, returning its size.
// It's written to a hidden temporary file, which is renamed when it's
// complete, so a download which fails leaves no file.
func (m *Manager) download(ctx context.Context, src *source, dir string, fn ProgressFn) (_ int64, err error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return 0, err
	}
	f, err := os.CreateTemp(dir, "."+src.file+".*")
	if err != nil {
		return 0, err
	}
	defer func() {
		f.Close()
		if err != nil {
			os.Remove(f.Name())
		}
	}()

	// Download, with no timeout but the context's, as models are large
	d := &download{w: f, file: src.file, fn: fn}
	if err := m.client.DoWithContext(ctx, client.NewRequestEx(http.MethodGet, types.ContentTypeAny), d,
		client.OptReqEndpoint(src.url.String()),
		client.OptNoTimeout(),
	); err != nil {
		return 0, err
	}
	if d.total > 0 && d.received != d.total {
		return 0, llama.ErrOpenFailed.Withf("%s: received %d of %d bytes", src.file, d.received, d.total)
	}

	// Rename the complete file
	if err := f.Close(); err != nil {
		return 0, err
	}
	if err := os.Rename(f.Name(), filepath.Join(dir, src.file)); err != nil {
		return 0, err
	}
	return d.received, nil
}

// Unmarshal writes the response body, calling the progress function
func (d *download) Unmarshal(header http.Header, r io.Reader) error {
	if size, err := strconv.ParseInt(header.Get(types.ContentLengthHeader), 10, 64); err == nil && size > 0 {
		d.total = size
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
	n, err := d.w.Write(p)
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
