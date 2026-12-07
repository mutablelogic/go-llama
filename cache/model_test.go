package cache_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	// Packages
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	assert "github.com/stretchr/testify/assert"
)

const testModel = "../testdata/stories260K.gguf"

// server serves the test model at any path ending in .gguf
func server(t *testing.T) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, ".gguf") {
			http.NotFound(w, r)
			return
		}
		http.ServeFile(w, r, testModel)
	}))
	t.Cleanup(srv.Close)
	return srv
}

// newManager returns a manager of a new directory
func newManager(t *testing.T) *cache.Manager {
	t.Helper()
	manager, err := cache.New(context.Background(), t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { manager.Close() })
	return manager
}

func Test_LoadModel_001(t *testing.T) {
	// A model is downloaded to its directory, with its manifest
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	want, err := os.ReadFile(testModel)
	if err != nil {
		t.Fatal(err)
	}

	var calls int
	var received, total int64
	model, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", func(file string, r, n int64) error {
		assert.Equal("stories-Q8_0.gguf", file)
		calls, received, total = calls+1, r, n
		return nil
	})
	if !assert.NoError(err) {
		t.FailNow()
	}

	// The model
	assert.Equal("127.0.0.1/org/repo/Q8_0", model.Path)
	assert.Equal("127.0.0.1/org/repo", model.Repo)
	assert.Equal("Q8_0", model.Variant)
	assert.Equal([]schema.ModelFile{{Name: "stories-Q8_0.gguf", Size: int64(len(want)), Type: schema.FileModel}}, model.Files)
	assert.False(model.CreatedAt.IsZero())

	// The progress, at the start and end at least
	assert.GreaterOrEqual(calls, 2)
	assert.Equal(int64(len(want)), received)
	assert.Equal(int64(len(want)), total)

	// The file, and the manifest, and nothing else
	dir := filepath.Join(manager.Path(), filepath.FromSlash(model.Path))
	got, err := os.ReadFile(filepath.Join(dir, "stories-Q8_0.gguf"))
	assert.NoError(err)
	assert.Equal(want, got)
	data, err := os.ReadFile(filepath.Join(dir, ".model.json"))
	assert.NoError(err)
	var manifest schema.Model
	assert.NoError(json.Unmarshal(data, &manifest))
	assert.Equal(model.Path, manifest.Path)
	assert.Equal(model.Files, manifest.Files)
	assert.True(model.CreatedAt.Equal(manifest.CreatedAt))
	entries, err := os.ReadDir(dir)
	assert.NoError(err)
	assert.Len(entries, 2)
}

func Test_LoadModel_002(t *testing.T) {
	// A download which fails leaves no files
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	_, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/missing.bin", nil)
	assert.Error(err)
	assertNoFiles(t, manager.Path())
}

func Test_LoadModel_003(t *testing.T) {
	// The progress function stops the download, and leaves no files
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	errStop := errors.New("stop")
	_, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/model.gguf", func(string, int64, int64) error {
		return errStop
	})
	assert.ErrorIs(err, errStop)
	assertNoFiles(t, manager.Path())
}

func Test_LoadModel_004(t *testing.T) {
	// A cancelled context stops the download
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := manager.LoadModel(ctx, srv.URL+"/org/repo/model.gguf", nil)
	assert.ErrorIs(err, context.Canceled)
	assertNoFiles(t, manager.Path())
}

// assertNoFiles checks there are no files in the directory, or under it
func assertNoFiles(t *testing.T, dir string) {
	t.Helper()
	filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			t.Errorf("unexpected file: %s", path)
		}
		return nil
	})
}

func Test_LoadModel_005(t *testing.T) {
	// A model from Hugging Face, which redirects to its CDN
	if testing.Short() {
		t.Skip("skipping download in short mode")
	}
	assert := assert.New(t)
	manager := newManager(t)
	model, err := manager.LoadModel(context.Background(), "hf://ggml-org/tiny-voca-GGUF/tiny-voca-F32.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	t.Log(model)
	assert.Equal("ggml-org/tiny-voca-GGUF/F32", model.Path)
	if assert.Len(model.Files, 1) {
		assert.Greater(model.Files[0].Size, int64(10_000_000))
	}
}
