package cache_test

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	// Packages
	client "github.com/mutablelogic/go-client"
	llama "github.com/mutablelogic/go-llama"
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

// roundTripper is a function which is an http.RoundTripper
type roundTripper func(*http.Request) (*http.Response, error)

func (fn roundTripper) RoundTrip(r *http.Request) (*http.Response, error) {
	return fn(r)
}

// hfManager returns a manager of a new directory, whose requests to Hugging
// Face, or anywhere, get the file at path
func hfManager(t *testing.T, path string) *cache.Manager {
	t.Helper()
	return hfHandler(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, path)
	}))
}

// hfHandler returns a manager of a new directory, whose requests to Hugging
// Face, or anywhere, go to the handler
func hfHandler(t *testing.T, handler http.Handler) *cache.Manager {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	target, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	manager, err := cache.New(context.Background(), t.TempDir(), cache.WithClientOpts(client.OptTransport(func(http.RoundTripper) http.RoundTripper {
		return roundTripper(func(r *http.Request) (*http.Response, error) {
			r = r.Clone(r.Context())
			r.URL.Scheme, r.URL.Host = target.Scheme, target.Host
			return http.DefaultTransport.RoundTrip(r)
		})
	})))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { manager.Close() })
	return manager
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

func Test_DownloadModel_001(t *testing.T) {
	// A model is downloaded to its directory, with its manifest
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	want, err := os.ReadFile(testModel)
	if err != nil {
		t.Fatal(err)
	}

	var calls int
	var received, total int64
	model, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", func(file string, r, n int64) error {
		assert.Equal("stories-Q8_0.gguf", file)
		calls, received, total = calls+1, r, n
		return nil
	})
	if !assert.NoError(err) {
		t.FailNow()
	}

	// The model
	assert.Equal("127.0.0.1/org/repo/stories-Q8_0", model.Path)
	assert.Equal("127.0.0.1/org/repo", model.Repo)
	assert.Equal("Q8_0", model.Variant)
	assert.Equal([]schema.ModelFile{{Name: "stories-Q8_0.gguf", Size: int64(len(want)), Type: schema.FileModel, URL: srv.URL + "/org/repo/stories-Q8_0.gguf"}}, model.Files)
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

func Test_DownloadModel_002(t *testing.T) {
	// A download which fails leaves no files
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	_, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/missing.bin", nil)
	assert.Error(err)
	assertNoFiles(t, manager.Path())
}

func Test_DownloadModel_003(t *testing.T) {
	// The progress function stops the download, and leaves no files
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	errStop := errors.New("stop")
	_, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/model.gguf", func(string, int64, int64) error {
		return errStop
	})
	assert.ErrorIs(err, errStop)
	assertNoFiles(t, manager.Path())
}

func Test_DownloadModel_004(t *testing.T) {
	// A cancelled context stops the download
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err := manager.DownloadModel(ctx, srv.URL+"/org/repo/model.gguf", nil)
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

func Test_DownloadModel_005(t *testing.T) {
	// A model from Hugging Face, which redirects to its CDN
	if testing.Short() {
		t.Skip("skipping download in short mode")
	}
	assert := assert.New(t)
	manager := newManager(t)
	model, err := manager.DownloadModel(context.Background(), "hf://ggml-org/tiny-voca-GGUF/tiny-voca-F32.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	t.Log(model)
	assert.Equal("ggml-org/tiny-voca-GGUF/tiny-voca-F32", model.Path)
	if assert.Len(model.Files, 2, "the model and its mmproj") {
		assert.Equal(schema.FileModel, model.Files[0].Type)
		assert.Greater(model.Files[0].Size, int64(10_000_000))
		assert.Equal(schema.FileMMProj, model.Files[1].Type)
		assert.Positive(model.Files[1].Size)
	}
}

func Test_DownloadModel_006(t *testing.T) {
	// A model already in the cache is returned, without a download
	assert := assert.New(t)
	var requests int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		http.ServeFile(w, r, testModel)
	}))
	t.Cleanup(srv.Close)
	manager := newManager(t)

	first, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	assert.Equal(schema.ModelCached, first.Status)
	second, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", func(string, int64, int64) error {
		t.Error("unexpected progress")
		return nil
	})
	if assert.NoError(err) {
		assert.Equal(first, second)
	}
	assert.Equal(1, requests)
}

func Test_DownloadModel_007(t *testing.T) {
	// A file from another URL doesn't replace the file in the cache
	assert := assert.New(t)
	srv1, srv2, manager := server(t), server(t), newManager(t)
	first, err := manager.DownloadModel(context.Background(), srv1.URL+"/org/repo/stories-Q8_0.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	_, err = manager.DownloadModel(context.Background(), srv2.URL+"/org/repo/stories-Q8_0.gguf", nil)
	assert.ErrorIs(err, llama.ErrInvalidArgument)

	// The model is still from the first URL
	model, err := manager.GetModel(context.Background(), first.Path)
	if assert.NoError(err) {
		assert.Equal(first.Files, model.Files)
	}
}

func Test_DownloadModel_008(t *testing.T) {
	// Calls which load a model at once download it once
	assert := assert.New(t)
	var requests atomic.Int32
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		<-release
		http.ServeFile(w, r, testModel)
	}))
	t.Cleanup(srv.Close)
	manager := newManager(t)

	var wg sync.WaitGroup
	models := make([]*schema.Model, 4)
	errs := make([]error, len(models))
	for i := range models {
		wg.Go(func() {
			models[i], errs[i] = manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
		})
	}
	time.Sleep(100 * time.Millisecond)
	close(release)
	wg.Wait()

	assert.Equal(int32(1), requests.Load())
	for i := range models {
		if assert.NoError(errs[i]) {
			assert.Equal(models[0], models[i])
		}
	}
}

func Test_DownloadModel_009(t *testing.T) {
	// A call which waits for another's download stops when its context does
	assert := assert.New(t)
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-release
		http.ServeFile(w, r, testModel)
	}))
	t.Cleanup(srv.Close)
	manager := newManager(t)

	done := make(chan error)
	go func() {
		_, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
		done <- err
	}()
	time.Sleep(100 * time.Millisecond)

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	_, err := manager.DownloadModel(ctx, srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	assert.ErrorIs(err, context.DeadlineExceeded)

	close(release)
	assert.NoError(<-done)
}

func Test_DownloadModel_010(t *testing.T) {
	// The parts of a split model are one model, with both files
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	first, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/Big-Q8_0-00001-of-00002.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	second, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/Big-Q8_0-00002-of-00002.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	assert.Equal(first.Path, second.Path)
	assert.Equal(first.CreatedAt, second.CreatedAt)
	if assert.Len(second.Files, 2) {
		assert.Equal("Big-Q8_0-00001-of-00002.gguf", second.Files[0].Name)
		assert.Equal("Big-Q8_0-00002-of-00002.gguf", second.Files[1].Name)
	}

	// Each is in the cache, and both are deleted with the model
	again, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/Big-Q8_0-00001-of-00002.gguf", nil)
	if assert.NoError(err) {
		assert.Equal(second, again)
	}
	_, err = manager.DeleteModel(context.Background(), second.Path)
	assert.NoError(err)
	assert.NoDirExists(filepath.Join(manager.Path(), "127.0.0.1"))

	// Downloaded the other way around, the model's file is still its first
	// part, which llama.cpp loads
	for _, part := range []string{"00002", "00001"} {
		if _, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/Big-Q8_0-"+part+"-of-00002.gguf", nil); err != nil {
			t.Fatal(err)
		}
	}
	model, err := manager.GetModel(context.Background(), second.Path)
	if assert.NoError(err) && assert.Len(model.Files, 2) {
		assert.Equal("Big-Q8_0-00002-of-00002.gguf", model.Files[0].Name)
		assert.Equal("Big-Q8_0-00001-of-00002.gguf", model.File(schema.FileModel).Name)
	}
}

func Test_DownloadModel_011(t *testing.T) {
	// A common model's file has the common model's type, such as Silero's,
	// which is vad
	assert := assert.New(t)
	manager := hfManager(t, testModel)
	model, err := manager.DownloadModel(context.Background(), "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	assert.Equal("Silero VAD", model.Family)
	if assert.Len(model.Files, 1) {
		assert.Equal(schema.FileVAD, model.Files[0].Type)
	}
}

func Test_DownloadModel_012(t *testing.T) {
	// A model's family is its GGUF file's base name, or name, or the common
	// model's, which is curated, when it's one of them. Its engine is the
	// common model's, or else llama.cpp for a GGUF file and whisper.cpp for
	// any other.
	for _, test := range []struct {
		file, url, family string
		engine            schema.Engine
	}{
		{"../testdata/all-MiniLM-L6-v2-Q4_K_M.gguf", "https://example.com/org/repo/all-MiniLM-L6-v2-Q4_K_M.gguf", "all-MiniLM-L6-v2", schema.EngineLlamaCpp},
		{testModel, "https://example.com/org/repo/stories-Q8_0.gguf", "llama", schema.EngineLlamaCpp},
		{"../testdata/jfk.wav", "https://example.com/org/repo/ggml-tiny.bin", "", schema.EngineWhisper},
		{testModel, "https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf", "Qwen3", schema.EngineLlamaCpp},
		{"../testdata/jfk.wav", "https://huggingface.co/ggml-org/parakeet-GGUF/resolve/main/ggml-parakeet-tdt-0.6b-v3-q4_0.bin", "Parakeet", schema.EngineParakeet},
		{testModel, "https://huggingface.co/ggml-org/Kokoro-82M-GGUF/resolve/main/Kokoro-82M-F32.gguf", "Kokoro", schema.EngineLlamaTTS},
	} {
		t.Run(test.url, func(t *testing.T) {
			manager := hfManager(t, test.file)
			model, err := manager.DownloadModel(context.Background(), test.url, nil)
			if assert.NoError(t, err) {
				assert.Equal(t, test.family, model.Family)
				assert.Equal(t, test.engine, model.Engine)
			}

			// The engine is in the model's manifest
			manifest, err := manager.ReadManifest(model.Path)
			if assert.NoError(t, err) {
				assert.Equal(t, test.engine, manifest.Engine)
			}
		})
	}
}

const (
	kokoroPath   = "ggml-org/Kokoro-82M-GGUF/Kokoro-82M-F32"
	kokoroMMProj = "https://huggingface.co/ggml-org/Kokoro-82M-GGUF/resolve/main/mmproj-Kokoro-82M-F16.gguf"
)

func Test_DownloadModel_013(t *testing.T) {
	// A common model, by its path, or the URL of any of its files, loads all
	// its files into its directory
	for _, name := range []string{kokoroPath, kokoroMMProj} {
		t.Run(name, func(t *testing.T) {
			assert := assert.New(t)
			manager := hfManager(t, testModel)
			model, err := manager.DownloadModel(context.Background(), name, nil)
			if !assert.NoError(err) {
				t.FailNow()
			}
			assert.Equal(kokoroPath, model.Path)
			assert.Equal(schema.ModelCached, model.Status)
			assert.Equal("Kokoro", model.Family)
			if assert.Len(model.Files, 2) {
				assert.Equal(schema.ModelFile{Name: "Kokoro-82M-F32.gguf", Size: model.Files[0].Size, Type: schema.FileModel, URL: "https://huggingface.co/ggml-org/Kokoro-82M-GGUF/resolve/main/Kokoro-82M-F32.gguf"}, model.Files[0])
				assert.Equal(schema.ModelFile{Name: "mmproj-Kokoro-82M-F16.gguf", Size: model.Files[1].Size, Type: schema.FileMMProj, URL: kokoroMMProj}, model.Files[1])
			}
			for _, file := range model.Files {
				assert.FileExists(filepath.Join(manager.Path(), filepath.FromSlash(kokoroPath), file.Name))
			}

			// One model is listed as cached
			list, err := manager.ListModels(context.Background(), schema.ModelListRequest{Status: schema.ModelCached})
			if assert.NoError(err) && assert.Len(list.Body, 1) {
				assert.Equal(kokoroPath, list.Body[0].Path)
			}
		})
	}
}

func Test_DownloadModel_014(t *testing.T) {
	// A path which isn't a common model's isn't found
	manager := newManager(t)
	for _, name := range []string{"org/repo/model", "org/../model", ""} {
		_, err := manager.DownloadModel(context.Background(), name, nil)
		assert.ErrorIs(t, err, llama.ErrNotFound, name)
	}
}

func Test_DownloadModel_015(t *testing.T) {
	// When a model's second file fails, its first is kept, and the next load
	// downloads only the second
	assert := assert.New(t)
	var fail atomic.Bool
	var requests atomic.Int32
	fail.Store(true)
	manager := hfHandler(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		if fail.Load() && strings.Contains(r.URL.Path, "mmproj") {
			http.Error(w, "unavailable", http.StatusServiceUnavailable)
			return
		}
		http.ServeFile(w, r, testModel)
	}))

	_, err := manager.DownloadModel(context.Background(), kokoroPath, nil)
	assert.Error(err)
	model, err := manager.GetModel(context.Background(), kokoroPath)
	if assert.NoError(err) {
		assert.Equal(schema.ModelCached, model.Status)
		assert.Len(model.Files, 1)
	}

	fail.Store(false)
	requests.Store(0)
	model, err = manager.DownloadModel(context.Background(), kokoroPath, nil)
	if assert.NoError(err) {
		assert.Len(model.Files, 2)
	}
	assert.Equal(int32(1), requests.Load(), "only the second file")
}

func Test_DownloadModel_016(t *testing.T) {
	// A manifest which can't be read isn't replaced, and nothing is
	// downloaded
	assert := assert.New(t)
	var requests atomic.Int32
	manager := hfHandler(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		http.ServeFile(w, r, testModel)
	}))
	dir := filepath.Join(manager.Path(), "example.com", "org", "repo", "stories-Q8_0")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".model.json"), []byte("{not json"), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := manager.DownloadModel(context.Background(), "https://example.com/org/repo/stories-Q8_0.gguf", nil)
	assert.ErrorIs(err, llama.ErrInvalidModel)
	assert.Zero(requests.Load())
	data, err := os.ReadFile(filepath.Join(dir, ".model.json"))
	if assert.NoError(err) {
		assert.Equal("{not json", string(data))
	}
}

func Test_DeleteModel_006(t *testing.T) {
	// Deleting a model waits for its first download, which has no manifest
	// until it's done
	assert := assert.New(t)
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-release
		http.ServeFile(w, r, testModel)
	}))
	t.Cleanup(srv.Close)
	manager := newManager(t)

	done := make(chan error)
	go func() {
		_, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
		done <- err
	}()
	time.Sleep(100 * time.Millisecond)

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	_, err := manager.DeleteModel(ctx, "127.0.0.1/org/repo/stories-Q8_0")
	assert.ErrorIs(err, context.DeadlineExceeded, "waits, rather than not finding it")

	close(release)
	assert.NoError(<-done)
	_, err = manager.DeleteModel(context.Background(), "127.0.0.1/org/repo/stories-Q8_0")
	assert.NoError(err)
}

func Test_GetModel_001(t *testing.T) {
	// A model in the cache, a common model, and neither
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	loaded, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}

	// In the cache
	model, err := manager.GetModel(context.Background(), loaded.Path)
	if assert.NoError(err) {
		assert.Equal(loaded, model)
		assert.Equal(schema.ModelCached, model.Status)
	}

	// A common model
	model, err = manager.GetModel(context.Background(), "ggerganov/whisper.cpp/ggml-tiny-q5_1")
	if assert.NoError(err) {
		assert.Equal(schema.ModelAvailable, model.Status)
		assert.Equal("Whisper", model.Family)
	}

	// Neither
	_, err = manager.GetModel(context.Background(), "org/repo/missing")
	assert.ErrorIs(err, llama.ErrNotFound)
}

func Test_GetModel_002(t *testing.T) {
	// A path which isn't a directory within the cache
	manager := newManager(t)
	for _, path := range []string{"", "/org/repo", "org/../repo", "org/.hidden", "org//repo", "org/repo/"} {
		t.Run(path, func(t *testing.T) {
			_, err := manager.GetModel(context.Background(), path)
			assert.ErrorIs(t, err, llama.ErrInvalidArgument)
		})
	}
}

func Test_DeleteModel_001(t *testing.T) {
	// A model is removed, with its directory, and returned as it was
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	loaded, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	deleted, err := manager.DeleteModel(context.Background(), loaded.Path)
	if assert.NoError(err) {
		assert.Equal(loaded, deleted)
	}
	assert.NoDirExists(filepath.Join(manager.Path(), "127.0.0.1"))
	_, err = manager.GetModel(context.Background(), loaded.Path)
	assert.ErrorIs(err, llama.ErrNotFound)

	// It's not there to delete again
	_, err = manager.DeleteModel(context.Background(), loaded.Path)
	assert.ErrorIs(err, llama.ErrNotFound)
}

func Test_DeleteModel_002(t *testing.T) {
	// A common model which isn't in the cache can't be deleted, and once a
	// cached one is, it's available again
	assert := assert.New(t)
	manager := newManager(t)
	common, err := cache.CommonModels()
	if err != nil {
		t.Fatal(err)
	}
	want := common[0]
	_, err = manager.DeleteModel(context.Background(), want.Path)
	assert.ErrorIs(err, llama.ErrNotFound)

	dir := filepath.Join(manager.Path(), filepath.FromSlash(want.Path))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".model.json"), []byte(`{"files":[{"name":"`+want.Files[0].Name+`","type":"model"}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, want.Files[0].Name), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	deleted, err := manager.DeleteModel(context.Background(), want.Path)
	if assert.NoError(err) {
		assert.Equal(schema.ModelCached, deleted.Status)
	}
	model, err := manager.GetModel(context.Background(), want.Path)
	if assert.NoError(err) {
		assert.Equal(schema.ModelAvailable, model.Status)
	}
}

func Test_DeleteModel_003(t *testing.T) {
	// A model in another's directory isn't removed with it
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	outer, err := manager.DownloadModel(context.Background(), srv.URL+"/models/tiny.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	inner, err := manager.DownloadModel(context.Background(), srv.URL+"/models/tiny/inner.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	assert.Equal(outer.Path+"/inner", inner.Path)

	_, err = manager.DeleteModel(context.Background(), outer.Path)
	assert.NoError(err)
	model, err := manager.GetModel(context.Background(), inner.Path)
	if assert.NoError(err) {
		assert.Equal(inner, model)
	}
	assert.FileExists(filepath.Join(manager.Path(), filepath.FromSlash(inner.Path), "inner.gguf"))
	assert.NoFileExists(filepath.Join(manager.Path(), filepath.FromSlash(outer.Path), "tiny.gguf"))
}

func Test_DeleteModel_004(t *testing.T) {
	// Deleting a model waits for its lock, held as it downloads, until the
	// context is done
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	loaded, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	unlock := manager.Lock(loaded.Path)
	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()
	_, err = manager.DeleteModel(ctx, loaded.Path)
	assert.ErrorIs(err, context.DeadlineExceeded)
	assert.FileExists(filepath.Join(manager.Path(), filepath.FromSlash(loaded.Path), "stories-Q8_0.gguf"))

	// Once it's released, the model is deleted
	unlock()
	_, err = manager.DeleteModel(context.Background(), loaded.Path)
	assert.NoError(err)
}

func Test_DeleteModel_005(t *testing.T) {
	// A path which isn't a directory within the cache
	manager := newManager(t)
	_, err := manager.DeleteModel(context.Background(), "org/../repo")
	assert.ErrorIs(t, err, llama.ErrInvalidArgument)
}

func Test_ListModels_001(t *testing.T) {
	// An empty cache lists the common models, as available, sorted by path
	assert := assert.New(t)
	manager := newManager(t)
	list, err := manager.ListModels(context.Background(), schema.ModelListRequest{})
	if !assert.NoError(err) {
		t.FailNow()
	}
	models := list.Body
	assert.NotEmpty(models)
	for i, model := range models {
		assert.Equal(schema.ModelAvailable, model.Status, model.Path)
		if i > 0 {
			assert.Less(models[i-1].Path, model.Path)
		}
	}
}

func Test_ListModels_002(t *testing.T) {
	// A downloaded model is listed as cached
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	loaded, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	list, err := manager.ListModels(context.Background(), schema.ModelListRequest{})
	if !assert.NoError(err) {
		t.FailNow()
	}
	models := list.Body
	var found *schema.Model
	for _, model := range models {
		if model.Path == loaded.Path {
			found = model
		}
	}
	if assert.NotNil(found) {
		assert.Equal(schema.ModelCached, found.Status)
		assert.Equal(loaded.Files, found.Files)
		assert.Equal(loaded.CreatedAt, found.CreatedAt)
	}
}

func Test_ListModels_003(t *testing.T) {
	// A cached common model is listed once, as cached, with the common
	// model's family, description and capabilities
	assert := assert.New(t)
	manager := newManager(t)
	common, err := cache.CommonModels()
	if err != nil {
		t.Fatal(err)
	}
	want := common[len(common)-1]

	// Write its manifest, as if it were downloaded
	dir := filepath.Join(manager.Path(), filepath.FromSlash(want.Path))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(schema.Model{Repo: want.Repo, Variant: want.Variant, Files: []schema.ModelFile{{Name: want.Files[0].Name, Size: 1, Type: schema.FileModel}}})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".model.json"), data, 0o644); err != nil {
		t.Fatal(err)
	}

	list, err := manager.ListModels(context.Background(), schema.ModelListRequest{})
	if !assert.NoError(err) {
		t.FailNow()
	}
	models := list.Body
	var found []*schema.Model
	for _, model := range models {
		if model.Path == want.Path {
			found = append(found, model)
		}
	}
	if assert.Len(found, 1) {
		assert.Equal(schema.ModelCached, found[0].Status)
		assert.Equal(want.Family, found[0].Family)
		assert.Equal(want.Description, found[0].Description)
		assert.Equal(want.Capabilities, found[0].Capabilities)
		assert.Equal(int64(1), found[0].Files[0].Size)
	}
}

func Test_ListModels_004(t *testing.T) {
	// Models are filtered, and paged after filtering
	assert := assert.New(t)
	srv, manager := server(t), newManager(t)
	if _, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil); err != nil {
		t.Fatal(err)
	}
	list := func(req schema.ModelListRequest) *schema.ModelList {
		t.Helper()
		resp, err := manager.ListModels(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		return resp
	}

	// By status
	cached := list(schema.ModelListRequest{Status: schema.ModelCached})
	if assert.Len(cached.Body, 1) {
		assert.Equal(uint64(1), cached.Count)
		assert.Equal("stories-Q8_0.gguf", cached.Body[0].Files[0].Name)
	}

	// By family, ignoring case, and capability and repository
	whisper := list(schema.ModelListRequest{Family: "whisper"})
	assert.Len(whisper.Body, 5)
	for _, model := range whisper.Body {
		assert.Equal("Whisper", model.Family)
	}
	assert.Equal(whisper.Count, list(schema.ModelListRequest{Family: "whisper", Capability: "transcribe"}).Count)
	assert.Equal(whisper.Count-1, list(schema.ModelListRequest{Capability: "translate"}).Count, "large-v3-turbo doesn't translate")
	assert.Equal(whisper.Count, list(schema.ModelListRequest{Repo: "ggerganov/whisper.cpp"}).Count)
	assert.Zero(list(schema.ModelListRequest{Family: "whisper", Status: schema.ModelCached}).Count)

	// By engine: whisper.cpp runs Whisper and Silero VAD, and llama.cpp the
	// model in the cache
	assert.Equal(whisper.Count+1, list(schema.ModelListRequest{Engine: schema.EngineWhisper}).Count)
	assert.Equal(uint64(1), list(schema.ModelListRequest{Engine: schema.EngineLlamaCpp, Status: schema.ModelCached}).Count)
	assert.Equal(uint64(1), list(schema.ModelListRequest{Engine: schema.EngineParakeet}).Count)

	// Paged
	limit := uint64(2)
	page := list(schema.ModelListRequest{Family: "whisper", OffsetLimit: schema.OffsetLimit{Offset: 1, Limit: &limit}})
	assert.Equal(uint64(5), page.Count)
	assert.Equal(whisper.Body[1:3], page.Body)
	page = list(schema.ModelListRequest{Family: "whisper", OffsetLimit: schema.OffsetLimit{Offset: 4, Limit: &limit}})
	assert.Equal(whisper.Body[4:], page.Body)
	page = list(schema.ModelListRequest{Family: "whisper", OffsetLimit: schema.OffsetLimit{Offset: 10}})
	assert.Empty(page.Body)
	assert.Equal(uint64(5), page.Count)
}

func commonModels(t *testing.T) []*schema.Model {
	t.Helper()
	models, err := cache.CommonModels()
	if err != nil {
		t.Fatal(err)
	}
	return models
}

func Test_Models_001(t *testing.T) {
	// Each common model has a family, capabilities, a description, and files
	// whose URLs are models' URLs, and a directory of its own
	paths := map[string]string{}
	for _, model := range commonModels(t) {
		t.Run(model.Files[0].Name, func(t *testing.T) {
			assert := assert.New(t)
			assert.NotEmpty(model.Path)
			assert.Empty(paths[model.Path], "same directory as %s", paths[model.Path])
			paths[model.Path] = model.Files[0].Name
			assert.Equal(schema.ModelAvailable, model.Status)
			assert.NotEmpty(model.Family)
			assert.NotEmpty(model.Capabilities)
			assert.NotEmpty(model.Description)
			assert.Contains([]schema.FileType{schema.FileModel, schema.FileVAD}, model.Files[0].Type, "the first file is the model")
			for _, file := range model.Files {
				assert.Contains([]schema.FileType{schema.FileModel, schema.FileMMProj, schema.FileVoice, schema.FileVAD}, file.Type)
				assert.NotEmpty(file.Name)
				assert.Zero(file.Size)
			}
		})
	}
}

func Test_Models_002(t *testing.T) {
	// Each common model's files exist
	if testing.Short() {
		t.Skip("skipping requests in short mode")
	}
	client := &http.Client{Timeout: 30 * time.Second}
	for _, model := range commonModels(t) {
		for _, file := range model.Files {
			t.Run(file.URL, func(t *testing.T) {
				req, err := http.NewRequestWithContext(context.Background(), http.MethodHead, file.URL, nil)
				if err != nil {
					t.Fatal(err)
				}
				resp, err := client.Do(req)
				if err != nil {
					t.Fatal(err)
				}
				resp.Body.Close()
				assert.Equal(t, http.StatusOK, resp.StatusCode)
			})
		}
	}
}

func Test_DownloadModel_017(t *testing.T) {
	// A model cached without an engine gets one when it's downloaded again,
	// though it has no files to download, and it's in its manifest
	for _, test := range []struct {
		url    string
		engine schema.Engine
	}{
		{"https://example.com/org/repo/stories-Q8_0.gguf", schema.EngineLlamaCpp},
		{"https://huggingface.co/ggml-org/Kokoro-82M-GGUF/resolve/main/Kokoro-82M-F32.gguf", schema.EngineLlamaTTS},
	} {
		t.Run(test.url, func(t *testing.T) {
			assert := assert.New(t)
			manager := hfManager(t, testModel)
			model, err := manager.DownloadModel(context.Background(), test.url, nil)
			if !assert.NoError(err) {
				t.FailNow()
			}

			// Remove the engine from the manifest, as it was before engines
			path := filepath.Join(manager.Path(), filepath.FromSlash(model.Path), ".model.json")
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			var manifest map[string]any
			if err := json.Unmarshal(data, &manifest); err != nil {
				t.Fatal(err)
			}
			delete(manifest, "engine")
			if data, err = json.Marshal(manifest); err != nil {
				t.Fatal(err)
			} else if err := os.WriteFile(path, data, 0o644); err != nil {
				t.Fatal(err)
			}

			// Downloaded again, it has its engine, in its manifest
			model, err = manager.DownloadModel(context.Background(), test.url, nil)
			if assert.NoError(err) {
				assert.Equal(test.engine, model.Engine)
			}
			if manifest, err := manager.ReadManifest(model.Path); assert.NoError(err) {
				assert.Equal(test.engine, manifest.Engine)
			}
		})
	}
}
