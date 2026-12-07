package cache_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	assert "github.com/stretchr/testify/assert"
)

// engine is an engine for the tests, which counts its loads and unloads,
// and fails to load when err is set
type engine struct {
	name     schema.Engine
	wait     chan struct{} // Load waits for it, when it isn't nil, once loading is sent
	loading  chan struct{}
	err      error
	loads    atomic.Int32
	unloads  atomic.Int32
	closeErr error
}

type instance struct {
	engine *engine
}

func (e *engine) Name() schema.Engine {
	return e.name
}

func (e *engine) Load(_ context.Context, model *schema.Model, dir string) (llama.Instance, error) {
	if e.wait != nil {
		e.loading <- struct{}{}
		<-e.wait
	}
	if e.err != nil {
		return nil, e.err
	}
	if _, err := os.Stat(filepath.Join(dir, model.File(schema.FileModel).Name)); err != nil {
		return nil, err
	}
	e.loads.Add(1)
	return &instance{engine: e}, nil
}

func (i *instance) Close() error {
	i.engine.unloads.Add(1)
	return i.engine.closeErr
}

// loadManager returns a manager with the engine
func loadManager(t *testing.T, e *engine) *cache.Manager {
	t.Helper()
	manager, err := cache.New(context.Background(), t.TempDir(), cache.WithEngine(e))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { manager.Close() })
	return manager
}

func Test_WithEngine_001(t *testing.T) {
	// An engine is added once, by its name
	assert := assert.New(t)
	_, err := cache.New(context.Background(), t.TempDir(), cache.WithEngine(nil))
	assert.ErrorIs(err, llama.ErrInvalidArgument)
	_, err = cache.New(context.Background(), t.TempDir(), cache.WithEngine(&engine{name: schema.EngineLlamaCpp}), cache.WithEngine(&engine{name: schema.EngineLlamaCpp}))
	assert.ErrorIs(err, llama.ErrInvalidArgument)
}

func Test_LoadModel_001(t *testing.T) {
	// A model is downloaded, then loaded once, and is loaded until it's
	// unloaded
	assert := assert.New(t)
	e := &engine{name: schema.EngineLlamaCpp}
	srv, manager := server(t), loadManager(t, e)
	url := srv.URL + "/org/repo/stories-Q8_0.gguf"

	model, err := manager.LoadModel(context.Background(), url, 0, nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	assert.Equal(schema.ModelLoaded, model.Status)
	assert.Equal(schema.EngineLlamaCpp, model.Engine)
	assert.Equal(int32(1), e.loads.Load())

	// Loaded again, by its URL, it isn't loaded twice
	again, err := manager.LoadModel(context.Background(), url, 0, nil)
	if assert.NoError(err) {
		assert.Equal(model, again)
	}
	assert.Equal(int32(1), e.loads.Load())

	// It's loaded, in GetModel and ListModels
	got, err := manager.GetModel(context.Background(), model.Path)
	if assert.NoError(err) {
		assert.Equal(schema.ModelLoaded, got.Status)
	}
	list, err := manager.ListModels(context.Background(), schema.ModelListRequest{Status: schema.ModelLoaded})
	if assert.NoError(err) && assert.Len(list.Body, 1) {
		assert.Equal(model.Path, list.Body[0].Path)
	}

	// It can't be deleted while it's loaded
	_, err = manager.DeleteModel(context.Background(), model.Path)
	assert.ErrorIs(err, llama.ErrConflict)

	// Unloaded, it's in the cache, and can be deleted
	unloaded, err := manager.UnloadModel(context.Background(), model.Path)
	if assert.NoError(err) {
		assert.Equal(schema.ModelCached, unloaded.Status)
	}
	assert.Equal(int32(1), e.unloads.Load())
	_, err = manager.UnloadModel(context.Background(), model.Path)
	assert.ErrorIs(err, llama.ErrNotFound)
	_, err = manager.DeleteModel(context.Background(), model.Path)
	assert.NoError(err)
}

func Test_LoadModel_002(t *testing.T) {
	// A model whose engine isn't added isn't loaded, though it's downloaded
	assert := assert.New(t)
	srv, manager := server(t), loadManager(t, &engine{name: schema.EngineWhisper})
	_, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", 0, nil)
	assert.ErrorIs(err, llama.ErrNotImplemented)
	list, err := manager.ListModels(context.Background(), schema.ModelListRequest{Status: schema.ModelCached})
	if assert.NoError(err) {
		assert.Len(list.Body, 1)
	}
}

func Test_LoadModel_003(t *testing.T) {
	// The engine's error is returned, and the model isn't loaded
	assert := assert.New(t)
	e := &engine{name: schema.EngineLlamaCpp, err: errors.New("no memory")}
	srv, manager := server(t), loadManager(t, e)
	_, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", 0, nil)
	assert.ErrorIs(err, e.err)
	list, err := manager.ListModels(context.Background(), schema.ModelListRequest{Status: schema.ModelLoaded})
	if assert.NoError(err) {
		assert.Empty(list.Body)
	}
}

func Test_LoadModel_004(t *testing.T) {
	// Concurrent loads of a model load it once
	assert := assert.New(t)
	e := &engine{name: schema.EngineLlamaCpp}
	srv, manager := server(t), loadManager(t, e)
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			model, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", 0, nil)
			if assert.NoError(err) {
				assert.Equal(schema.ModelLoaded, model.Status)
			}
		})
	}
	wg.Wait()
	assert.Equal(int32(1), e.loads.Load())
}

func Test_LoadModel_005(t *testing.T) {
	// Closing the manager unloads its models, and returns their errors
	assert := assert.New(t)
	e := &engine{name: schema.EngineLlamaCpp, closeErr: errors.New("busy")}
	srv := server(t)
	manager, err := cache.New(context.Background(), t.TempDir(), cache.WithEngine(e))
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a-Q8_0.gguf", "b-Q8_0.gguf"} {
		if _, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/"+name, 0, nil); err != nil {
			t.Fatal(err)
		}
	}
	assert.ErrorIs(manager.Close(), e.closeErr)
	assert.Equal(int32(2), e.unloads.Load())
	assert.NoError(manager.Close())
}

func Test_UnloadModel_001(t *testing.T) {
	// A model which isn't loaded, or an invalid path, isn't unloaded
	assert := assert.New(t)
	manager := loadManager(t, &engine{name: schema.EngineLlamaCpp})
	_, err := manager.UnloadModel(context.Background(), "org/repo/missing")
	assert.ErrorIs(err, llama.ErrNotFound)
	_, err = manager.UnloadModel(context.Background(), "../x")
	assert.ErrorIs(err, llama.ErrInvalidArgument)
}

func Test_LoadModel_006(t *testing.T) {
	// A model idle for longer than its keep-alive is unloaded, unless it's
	// zero, and a load or use of it resets its idle time
	assert := assert.New(t)
	e := &engine{name: schema.EngineLlamaCpp}
	srv, manager := server(t), loadManager(t, e)
	load := func(name string, keepAlive time.Duration) *schema.Model {
		t.Helper()
		model, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/"+name, keepAlive, nil)
		if err != nil {
			t.Fatal(err)
		}
		return model
	}
	start := time.Now()
	forever := load("forever-Q8_0.gguf", 0)
	short := load("short-Q8_0.gguf", time.Minute)
	long := load("long-Q8_0.gguf", time.Hour)

	// Each expires after its keep-alive, except the model kept loaded
	assert.Zero(forever.ExpiresAt)
	assert.WithinDuration(start.Add(time.Minute), short.ExpiresAt, 2*time.Second)
	assert.WithinDuration(start.Add(time.Hour), long.ExpiresAt, 2*time.Second)
	if model, err := manager.GetModel(context.Background(), short.Path); assert.NoError(err) {
		assert.Equal(short.ExpiresAt, model.ExpiresAt)
	}

	// Nothing is idle yet
	unloaded, err := manager.UnloadIdle(time.Now())
	assert.NoError(err)
	assert.Empty(unloaded)

	// After two minutes, the model with a minute's keep-alive is unloaded
	unloaded, err = manager.UnloadIdle(time.Now().Add(2 * time.Minute))
	assert.NoError(err)
	assert.Equal([]string{short.Path}, unloaded)
	assert.Equal(int32(1), e.unloads.Load())
	if model, err := manager.GetModel(context.Background(), short.Path); assert.NoError(err) {
		assert.Equal(schema.ModelCached, model.Status)
		assert.Zero(model.ExpiresAt)
	}

	// Loaded again, with a minute's keep-alive, the long model isn't idle
	// after thirty seconds
	if model := load("long-Q8_0.gguf", time.Minute); assert.NotZero(model.ExpiresAt) {
		assert.WithinDuration(time.Now().Add(time.Minute), model.ExpiresAt, 2*time.Second)
	}
	unloaded, err = manager.UnloadIdle(time.Now().Add(30 * time.Second))
	assert.NoError(err)
	assert.Empty(unloaded)

	// A use of it resets its idle time
	manager.Touch(long.Path)
	unloaded, err = manager.UnloadIdle(time.Now().Add(2 * time.Minute))
	assert.NoError(err)
	assert.Equal([]string{long.Path}, unloaded)

	// The model with no keep-alive is never unloaded
	unloaded, err = manager.UnloadIdle(time.Now().Add(1000 * time.Hour))
	assert.NoError(err)
	assert.Empty(unloaded)
	if model, err := manager.GetModel(context.Background(), forever.Path); assert.NoError(err) {
		assert.Equal(schema.ModelLoaded, model.Status)
	}
}

func Test_LoadModel_007(t *testing.T) {
	// A negative keep-alive isn't valid, and an idle model whose lock is
	// held, as it's loading or in use, isn't unloaded
	assert := assert.New(t)
	srv, manager := server(t), loadManager(t, &engine{name: schema.EngineLlamaCpp})
	_, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", -time.Second, nil)
	assert.ErrorIs(err, llama.ErrInvalidArgument)

	model, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", time.Minute, nil)
	if !assert.NoError(err) {
		t.FailNow()
	}
	unlock := manager.Lock(model.Path)
	unloaded, err := manager.UnloadIdle(time.Now().Add(time.Hour))
	unlock()
	assert.NoError(err)
	assert.Empty(unloaded)
	unloaded, err = manager.UnloadIdle(time.Now().Add(time.Hour))
	assert.NoError(err)
	assert.Equal([]string{model.Path}, unloaded)
}

func Test_LoadModel_008(t *testing.T) {
	// A model which loads as the manager closes is unloaded, and a model
	// isn't loaded once it's closed
	assert := assert.New(t)
	e := &engine{name: schema.EngineLlamaCpp, wait: make(chan struct{}), loading: make(chan struct{})}
	srv := server(t)
	manager, err := cache.New(context.Background(), t.TempDir(), cache.WithEngine(e))
	if err != nil {
		t.Fatal(err)
	}
	done := make(chan error)
	go func() {
		_, err := manager.LoadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", 0, nil)
		done <- err
	}()
	<-e.loading
	assert.NoError(manager.Close())
	close(e.wait)
	assert.ErrorIs(<-done, llama.ErrConflict)
	assert.Equal(int32(1), e.loads.Load())
	assert.Equal(int32(1), e.unloads.Load())

	_, err = manager.LoadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", 0, nil)
	assert.ErrorIs(err, llama.ErrConflict)
}
