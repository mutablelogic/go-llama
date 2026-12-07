package cache

import (
	"context"
	"errors"
	"path/filepath"
	"time"

	// Packages
	otel "github.com/mutablelogic/go-client/pkg/otel"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	attribute "go.opentelemetry.io/otel/attribute"
)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// errClosed is the error of a load once the manager is closed
var errClosed = llama.ErrConflict.With("cache is closed")

// LoadModel loads a model into memory, with the engine named by its Engine,
// downloading it first when it isn't in the cache, and returns it. The name
// and progress function are DownloadModel's. Run unloads the model once
// it's been idle for longer than the keep-alive, or never when it's zero. A
// model which is loaded isn't loaded again, but gets the keep-alive, and
// isn't idle. Returns ErrInvalidArgument when the keep-alive is negative,
// ErrConflict when the manager is closed, or closes as the model loads,
// ErrNotImplemented when there's no engine for the model, or the engine
// can't load it, and DownloadModel's errors.
func (m *Manager) LoadModel(ctx context.Context, name string, keepAlive time.Duration, fn ProgressFn) (_ *schema.Model, err error) {
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "cache.LoadModel",
		attribute.String("arg.name", name),
		attribute.String("arg.keep_alive", keepAlive.String()),
	)
	defer func() { endSpan(err) }()

	if keepAlive < 0 {
		return nil, llama.ErrInvalidArgument.Withf("negative keep-alive: %v", keepAlive)
	} else if m.isClosed() {
		return nil, errClosed
	}

	// Download the model, when it isn't in the cache, and load it
	model, err := m.DownloadModel(ctx, name, fn)
	if err != nil {
		return nil, err
	}
	return m.load(ctx, model.Path, keepAlive)
}

// load loads the model at the path, which is in the cache, with the
// keep-alive, unless it's loaded, when it gets the keep-alive, and returns
// it. Returns ErrNotFound when it isn't in the cache.
func (m *Manager) load(ctx context.Context, path string, keepAlive time.Duration) (*schema.Model, error) {
	// Wait for any other load, unload or delete of the model
	unlock, err := m.locks.lock(ctx, path)
	if err != nil {
		return nil, err
	}
	defer unlock()

	// The model as it is now, which may have been deleted, or loaded,
	// since it downloaded
	model, err := m.GetModel(ctx, path)
	if err != nil {
		return nil, err
	} else if model.Status == schema.ModelLoaded {
		m.loadedMu.Lock()
		if loaded := m.loaded[model.Path]; loaded != nil {
			loaded.keepAlive, loaded.used = keepAlive, time.Now()
		}
		m.loadedMu.Unlock()
		m.withLoaded(model)
		return model, nil
	} else if model.Status != schema.ModelCached {
		return nil, llama.ErrNotFound.Withf("model not in the cache: %q", model.Path)
	}

	// Load it with its engine
	engine, exists := m.engines[model.Engine]
	if !exists {
		return nil, llama.ErrNotImplemented.Withf("no engine %q for model %q", model.Engine, model.Path)
	}
	instance, err := engine.Load(ctx, model, filepath.Join(m.path, filepath.FromSlash(model.Path)))
	if err != nil {
		return nil, err
	}
	// Keep it loaded, unless the manager closed as it loaded
	m.loadedMu.Lock()
	if m.closed {
		m.loadedMu.Unlock()
		return nil, errors.Join(errClosed, instance.Close())
	}
	m.loaded[model.Path] = &loadedModel{instance: instance, keepAlive: keepAlive, used: time.Now()}
	m.loadedMu.Unlock()

	// Return the model, which is loaded
	m.withLoaded(model)
	return model, nil
}

// UnloadModel unloads the model at the path from memory, and returns it,
// which is then in the cache. Returns ErrNotFound when the model isn't
// loaded, ErrConflict when a task is using it, and the engine's error when
// it can't unload it, though it's no longer loaded.
func (m *Manager) UnloadModel(ctx context.Context, path string) (_ *schema.Model, err error) {
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "cache.UnloadModel",
		attribute.String("arg.path", path),
	)
	defer func() { endSpan(err) }()

	// Wait for any load of the model
	if !validPath(path) {
		return nil, llama.ErrInvalidArgument.Withf("invalid path: %q", path)
	}
	unlock, err := m.locks.lock(ctx, path)
	if err != nil {
		return nil, err
	}
	defer unlock()

	// Remove the model from those loaded, unless it's in use, and close it
	m.loadedMu.Lock()
	loaded, exists := m.loaded[path]
	if exists && loaded.users > 0 {
		m.loadedMu.Unlock()
		return nil, llama.ErrConflict.Withf("model is in use: %q", path)
	}
	delete(m.loaded, path)
	m.loadedMu.Unlock()
	if !exists {
		return nil, llama.ErrNotFound.Withf("model not loaded: %q", path)
	}
	if err := loaded.instance.Close(); err != nil {
		return nil, err
	}

	// Return the model, which is in the cache
	return m.GetModel(ctx, path)
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// release releases the loaded model, which a task was using, which is then
// idle from now, or closed when it's the last use of it once the manager is
// closed, returning the error of closing it
func (m *Manager) release(path string, loaded *loadedModel) error {
	m.loadedMu.Lock()
	loaded.users--
	loaded.used = time.Now()
	closing := m.closed && loaded.users == 0
	if closing {
		delete(m.loaded, path)
	}
	m.loadedMu.Unlock()
	if closing {
		return loaded.instance.Close()
	}
	return nil
}

// isClosed returns true once the manager is closed
func (m *Manager) isClosed() bool {
	m.loadedMu.Lock()
	defer m.loadedMu.Unlock()
	return m.closed
}

// touch resets the idle time of the model at the path, when it's loaded,
// as each use of it does
func (m *Manager) touch(path string) {
	m.loadedMu.Lock()
	defer m.loadedMu.Unlock()
	if loaded := m.loaded[path]; loaded != nil {
		loaded.used = time.Now()
	}
}

// unloadIdle unloads, as of now, the models which have been idle for
// longer than their keep-alive, except those which are loading or in use,
// and returns their paths, and any errors in closing them
func (m *Manager) unloadIdle(now time.Time) ([]string, error) {
	idle := func(loaded *loadedModel) bool {
		return loaded.users == 0 && loaded.keepAlive > 0 && now.Sub(loaded.used) > loaded.keepAlive
	}

	// The models which are idle
	m.loadedMu.Lock()
	var paths []string
	for path, loaded := range m.loaded {
		if idle(loaded) {
			paths = append(paths, path)
		}
	}
	m.loadedMu.Unlock()

	// Unload each, unless it's locked, or was used since
	var unloaded []string
	var result error
	for _, path := range paths {
		unlock, ok := m.locks.tryLock(path)
		if !ok {
			continue
		}
		m.loadedMu.Lock()
		loaded := m.loaded[path]
		if loaded != nil && idle(loaded) {
			delete(m.loaded, path)
		} else {
			loaded = nil
		}
		m.loadedMu.Unlock()
		if loaded != nil {
			unloaded = append(unloaded, path)
			result = errors.Join(result, loaded.instance.Close())
		}
		unlock()
	}
	return unloaded, result
}

// withLoaded sets a cached model's status to loaded, when it's loaded, and
// when it expires, which is when it's unloaded unless it's used, when it
// has a keep-alive
func (m *Manager) withLoaded(model *schema.Model) {
	m.loadedMu.Lock()
	defer m.loadedMu.Unlock()
	if loaded, exists := m.loaded[model.Path]; exists {
		model.Status = schema.ModelLoaded
		if loaded.keepAlive > 0 {
			model.ExpiresAt = loaded.used.Add(loaded.keepAlive).UTC().Truncate(time.Second)
		}
	}
}
