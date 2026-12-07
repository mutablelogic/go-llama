package cache_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"sync/atomic"
	"testing"
	"time"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	assert "github.com/stretchr/testify/assert"
)

const testPath = "127.0.0.1/org/repo/stories-Q8_0"

// resumeServer serves the test model with an ETag, so a download resumes,
// and records the Range header of the last request. When abort is set, it
// sends half of the file, and drops the connection.
func resumeServer(t *testing.T, etag string, abort *atomic.Bool, rng *atomic.Value) *httptest.Server {
	t.Helper()
	data, err := os.ReadFile(testModel)
	if err != nil {
		t.Fatal(err)
	}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rng.Store(r.Header.Get("Range"))
		w.Header().Set("ETag", etag)
		if abort != nil && abort.Load() {
			w.Header().Set("Content-Length", strconv.Itoa(len(data)))
			w.WriteHeader(http.StatusOK)
			w.Write(data[:len(data)/2])
			w.(http.Flusher).Flush()
			panic(http.ErrAbortHandler)
		}
		http.ServeFile(w, r, testModel)
	}))
	t.Cleanup(srv.Close)
	return srv
}

// writePartial writes the first n bytes of the test model as a partial
// download, from the URL, with the ETag
func writePartial(t *testing.T, dir, url, etag string, n int) {
	t.Helper()
	data, err := os.ReadFile(testModel)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".stories-Q8_0.gguf.part"), data[:n], 0o644); err != nil {
		t.Fatal(err)
	}
	meta := `{"url":"` + url + `","etag":` + strconv.Quote(etag) + `}`
	if err := os.WriteFile(filepath.Join(dir, ".stories-Q8_0.gguf.part.json"), []byte(meta), 0o644); err != nil {
		t.Fatal(err)
	}
}

// assertComplete checks the model's file is the test model, and nothing of
// the partial download is left
func assertComplete(t *testing.T, dir string) {
	t.Helper()
	want, err := os.ReadFile(testModel)
	if err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join(dir, "stories-Q8_0.gguf"))
	if assert.NoError(t, err) {
		assert.Equal(t, want, got)
	}
	assert.NoFileExists(t, filepath.Join(dir, ".stories-Q8_0.gguf.part"))
	assert.NoFileExists(t, filepath.Join(dir, ".stories-Q8_0.gguf.part.json"))
}

func Test_Resume_001(t *testing.T) {
	// A download which drops keeps its partial file, and the next resumes it
	assert := assert.New(t)
	var abort atomic.Bool
	var rng atomic.Value
	abort.Store(true)
	srv, manager := resumeServer(t, `"v1"`, &abort, &rng), newManager(t)
	url := srv.URL + "/org/repo/stories-Q8_0.gguf"
	dir := filepath.Join(manager.Path(), filepath.FromSlash(testPath))

	_, err := manager.DownloadModel(context.Background(), url, nil)
	assert.Error(err)
	info, err := os.Stat(filepath.Join(dir, ".stories-Q8_0.gguf.part"))
	if assert.NoError(err) {
		assert.Positive(info.Size())
	}

	abort.Store(false)
	var first int64 = -1
	_, err = manager.DownloadModel(context.Background(), url, func(_ string, received, _ int64) error {
		if first < 0 {
			first = received
		}
		return nil
	})
	if assert.NoError(err) {
		assert.Equal("bytes="+strconv.FormatInt(info.Size(), 10)+"-", rng.Load())
		assert.Equal(info.Size(), first, "progress starts where it resumed")
		assertComplete(t, dir)
	}
}

func Test_Resume_002(t *testing.T) {
	// A partial file of a file which has changed is replaced
	var rng atomic.Value
	srv, manager := resumeServer(t, `"v2"`, nil, &rng), newManager(t)
	url := srv.URL + "/org/repo/stories-Q8_0.gguf"
	dir := filepath.Join(manager.Path(), filepath.FromSlash(testPath))
	writePartial(t, dir, url, `"v1"`, 1000)

	_, err := manager.DownloadModel(context.Background(), url, nil)
	if assert.NoError(t, err) {
		assert.Equal(t, "bytes=1000-", rng.Load())
		assertComplete(t, dir)
	}
}

func Test_Resume_003(t *testing.T) {
	// A partial file from another URL, or without a strong ETag, isn't
	// resumed
	for name, meta := range map[string][2]string{
		"url":  {"https://example.com/org/repo/stories-Q8_0.gguf", `"v1"`},
		"weak": {"", `W/"v1"`},
	} {
		t.Run(name, func(t *testing.T) {
			var rng atomic.Value
			srv, manager := resumeServer(t, `"v1"`, nil, &rng), newManager(t)
			url := srv.URL + "/org/repo/stories-Q8_0.gguf"
			if meta[0] == "" {
				meta[0] = url
			}
			dir := filepath.Join(manager.Path(), filepath.FromSlash(testPath))
			writePartial(t, dir, meta[0], meta[1], 1000)

			_, err := manager.DownloadModel(context.Background(), url, nil)
			if assert.NoError(t, err) {
				assert.Empty(t, rng.Load())
				assertComplete(t, dir)
			}
		})
	}
}

func Test_Resume_004(t *testing.T) {
	// A partial file which is the whole file can't be resumed, so the
	// download restarts
	var rng atomic.Value
	srv, manager := resumeServer(t, `"v1"`, nil, &rng), newManager(t)
	url := srv.URL + "/org/repo/stories-Q8_0.gguf"
	dir := filepath.Join(manager.Path(), filepath.FromSlash(testPath))
	data, err := os.ReadFile(testModel)
	if err != nil {
		t.Fatal(err)
	}
	writePartial(t, dir, url, `"v1"`, len(data))

	_, err = manager.DownloadModel(context.Background(), url, nil)
	if assert.NoError(t, err) {
		assert.Empty(t, rng.Load(), "the restart doesn't ask for a range")
		assertComplete(t, dir)
	}
}

func Test_Resume_005(t *testing.T) {
	// When a resumed download gets the whole file, as it has changed, the
	// partial file is emptied before its new ETag is recorded, so a process
	// which stops then doesn't keep the old bytes as the new file's
	assert := assert.New(t)
	dir := t.TempDir()
	url := "https://example.com/org/repo/stories-Q8_0.gguf"
	writePartial(t, dir, url, `"v1"`, 1000)
	part := filepath.Join(dir, ".stories-Q8_0.gguf.part")

	assert.NoError(cache.Response(part, url, 1000, http.StatusOK, `"v2"`))
	info, err := os.Stat(part)
	if assert.NoError(err) {
		assert.Zero(info.Size())
	}
	meta, err := os.ReadFile(part + ".json")
	if assert.NoError(err) {
		assert.Contains(string(meta), `v2`)
	}

	// The rest of the file keeps it
	writePartial(t, dir, url, `"v1"`, 1000)
	assert.NoError(cache.Response(part, url, 1000, http.StatusPartialContent, `"v1"`))
	info, err = os.Stat(part)
	if assert.NoError(err) {
		assert.Equal(int64(1000), info.Size())
	}
}

func Test_Prune_001(t *testing.T) {
	// Old partial downloads and temporary files, and empty directories, are
	// removed, but not manifests, models, or what's downloading
	assert := assert.New(t)
	manager := newManager(t)
	root := manager.Path()
	now := time.Now()
	file := func(path string, age time.Duration) string {
		path = filepath.Join(root, filepath.FromSlash(path))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(path, now.Add(-age), now.Add(-age)); err != nil {
			t.Fatal(err)
		}
		return path
	}
	day := 24 * time.Hour

	oldPart := file("org/a/m/.m.gguf.part", 8*day)
	oldMeta := file("org/a/m/.m.gguf.part.json", 8*day)
	newPart := file("org/b/m/.m.gguf.part", day)
	oldTemp := file("org/c/m/.model.json.123", 2*time.Hour)
	newTemp := file("org/c/m/.model.json.456", time.Minute)
	manifest := file("org/d/m/.model.json", 30*day)
	model := file("org/d/m/m.gguf", 30*day)
	locked := file("org/e/m/.m.gguf.part", 8*day)
	gitignore := file("org/g/m/.gitignore", 30*day)
	hidden := file("org/g/m/.notes.part.txt", 30*day)
	empty := filepath.Join(root, "org", "f", "m")
	if err := os.MkdirAll(empty, 0o755); err != nil {
		t.Fatal(err)
	}

	unlock := manager.Lock("org/e/m")
	assert.NoError(manager.Prune(now))
	unlock()

	assert.NoFileExists(oldPart)
	assert.NoFileExists(oldMeta)
	assert.NoDirExists(filepath.Dir(oldPart), "emptied directories are removed")
	assert.FileExists(newPart)
	assert.NoFileExists(oldTemp)
	assert.FileExists(newTemp)
	assert.FileExists(manifest)
	assert.FileExists(model)
	assert.FileExists(locked)
	assert.FileExists(gitignore, "not the cache's")
	assert.FileExists(hidden, "not the cache's")
	assert.NoDirExists(filepath.Join(root, "org", "f"))
	assert.DirExists(filepath.Join(root, "org"))
}

func Test_Run_001(t *testing.T) {
	// Run prunes when it starts, and returns when the context is cancelled
	manager := newManager(t)
	empty := filepath.Join(manager.Path(), "org", "repo")
	if err := os.MkdirAll(empty, 0o755); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error)
	go func() { done <- manager.Run(ctx, nil) }()
	assert.Eventually(t, func() bool {
		_, err := os.Stat(empty)
		return os.IsNotExist(err)
	}, time.Second, 10*time.Millisecond)
	cancel()
	assert.NoError(t, <-done)
}

func Test_Run_002(t *testing.T) {
	// Run returns ErrConflict when it's running already, and Running is
	// true while it runs
	assert := assert.New(t)
	manager := newManager(t)
	assert.False(manager.Running())

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan error)
	go func() { done <- manager.Run(ctx, nil) }()
	assert.Eventually(manager.Running, time.Second, 10*time.Millisecond)
	assert.ErrorIs(manager.Run(context.Background(), nil), llama.ErrConflict)

	cancel()
	assert.NoError(<-done)
	assert.False(manager.Running())
}
