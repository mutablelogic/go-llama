package cache

import (
	"context"
	"net/http"
	"os"
	"path/filepath"
	"time"

	// Packages
	schema "github.com/mutablelogic/go-llama/cache/schema"
)

// Source is what parseSource returns, for the tests
type Source struct {
	URL, Repo, Variant, File, Path string
}

// ParseSource parses a model's URL, for the tests
func ParseSource(url string) (*Source, error) {
	src, err := parseSource(url)
	if err != nil {
		return nil, err
	}
	return &Source{URL: src.url.String(), Repo: src.repo, Variant: src.variant, File: src.file, Path: src.path()}, nil
}

// CommonModels returns the common models, for the tests
var CommonModels = commonModels

// Prune prunes the cache as of now, for the tests
func (m *Manager) Prune(now time.Time) error {
	return m.prune(context.Background(), now)
}

// Lock locks a model's path, as a download does, for the tests
func (m *Manager) Lock(path string) func() {
	unlock, err := m.locks.lock(context.Background(), path)
	if err != nil {
		panic(err)
	}
	return unlock
}

// Response runs a download's response check on the partial file at path,
// resumed from offset, with a response of the status and ETag, for the tests
func Response(path, url string, offset int64, status int, etag string) error {
	f, err := os.OpenFile(path, os.O_WRONLY, 0)
	if err != nil {
		return err
	}
	defer f.Close()
	d := &download{f: f, url: url, offset: offset}
	return d.response(&http.Response{StatusCode: status, Header: http.Header{"Etag": {etag}}})
}

// ReadManifest returns a model's manifest, as it's written, for the tests
func (m *Manager) ReadManifest(path string) (*schema.Model, error) {
	return m.readManifest(filepath.Join(m.path, filepath.FromSlash(path)))
}

// UnloadIdle unloads the models idle as of now, for the tests
func (m *Manager) UnloadIdle(now time.Time) ([]string, error) {
	return m.unloadIdle(now)
}

// Touch resets a loaded model's idle time, as a use of it does, for the tests
func (m *Manager) Touch(path string) {
	m.touch(path)
}
