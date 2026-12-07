package cache

import (
	"context"
	"errors"
	"path/filepath"
	"time"

	// Packages
	otel "github.com/mutablelogic/go-client/pkg/otel"
	llama "github.com/mutablelogic/go-llama"
	attribute "go.opentelemetry.io/otel/attribute"
)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// DefaultKeepAlive is how long a model which a task loads stays loaded
// while it isn't used
const DefaultKeepAlive = 5 * time.Minute

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// WithModel calls the function with the model at the path, loading it with
// DefaultKeepAlive when it isn't loaded, and keeps it loaded until the
// function returns: it isn't idle, and isn't unloaded. A common model's
// files which aren't in the cache are downloaded first. A model which is in
// use when the manager closes is unloaded once the function returns, and
// the error of that is returned too. Returns ErrNotFound when there's no
// model, LoadModel's errors, and the function's.
func (m *Manager) WithModel(ctx context.Context, path string, fn func(llama.Instance) error) (err error) {
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "cache.WithModel",
		attribute.String("arg.path", path),
	)
	defer func() { endSpan(err) }()

	for {
		m.loadedMu.Lock()
		if m.closed {
			m.loadedMu.Unlock()
			return errClosed
		} else if loaded := m.loaded[path]; loaded != nil {
			loaded.users++
			loaded.used = time.Now()
			m.loadedMu.Unlock()
			defer func() { err = errors.Join(err, m.release(path, loaded)) }()
			return fn(loaded.instance)
		}
		m.loadedMu.Unlock()

		// Load it, downloading first the files of a common model which
		// aren't in the cache, such as an mmproj whose download failed, and
		// then use it, unless it's unloaded first, when it's loaded again
		common, err := catalogue()
		if err != nil {
			return err
		} else if common[path] != nil {
			_, err = m.LoadModel(ctx, path, DefaultKeepAlive, nil)
		} else {
			_, err = m.load(ctx, path, DefaultKeepAlive)
		}
		if err != nil {
			return err
		}
	}
}

// WithVoice calls the function with the voice's clip, and keeps the voice
// until the function returns: it isn't deleted. Returns ErrNotFound when
// there's no voice, and the function's error.
func (m *Manager) WithVoice(ctx context.Context, name string, fn func(llama.VoiceClip) error) (err error) {
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "cache.WithVoice",
		attribute.String("arg.name", name),
	)
	defer func() { endSpan(err) }()

	// Read the voice, and use it, while it's locked, so it isn't deleted
	// as it's read
	unlock, err := m.lockVoice(ctx, name)
	if err != nil {
		return err
	}
	// Uses are counted by the voice's path, as names ignore case
	key := voicePath(name)
	voice, err := m.readVoice(name)
	if err == nil {
		m.loadedMu.Lock()
		m.voiceUsers[key]++
		m.loadedMu.Unlock()
	}
	unlock()
	if err != nil {
		return err
	}
	defer func() {
		m.loadedMu.Lock()
		if m.voiceUsers[key]--; m.voiceUsers[key] == 0 {
			delete(m.voiceUsers, key)
		}
		m.loadedMu.Unlock()
	}()

	return fn(llama.VoiceClip{
		Name:       voice.Name,
		Path:       filepath.Join(m.voiceDir(name), voice.File),
		Transcript: voice.Transcript,
		Language:   voice.Language,
	})
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// voiceInUse returns true when a task is using the voice
func (m *Manager) voiceInUse(name string) bool {
	m.loadedMu.Lock()
	defer m.loadedMu.Unlock()
	return m.voiceUsers[voicePath(name)] > 0
}
