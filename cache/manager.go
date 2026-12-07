// Package cache keeps models, and voices for text to speech, in a
// directory, and the models in use loaded: models for llama.cpp (completion,
// chat, embeddings), text to speech, and speech to text with whisper.cpp and
// parakeet.
package cache

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"time"

	// Packages
	client "github.com/mutablelogic/go-client"
	otel "github.com/mutablelogic/go-client/pkg/otel"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	attribute "go.opentelemetry.io/otel/attribute"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Manager keeps models and voices in a directory. It's safe to use concurrently.
type Manager struct {
	mu      sync.RWMutex
	locks   locks       // Locks on models' paths, while they download
	running atomic.Bool // True while Run runs
	path    string
	tracer  trace.Tracer
	client  *client.Client // Downloads models
	engines map[schema.Engine]llama.Engine

	// Models loaded into memory, by path, and whether the manager is
	// closed, so a model which loads as it closes is unloaded
	loadedMu   sync.Mutex
	loaded     map[string]*loadedModel
	voiceUsers map[string]int // tasks which are using each voice
	closed     bool
}

// loadedModel is a model loaded into memory, which is unloaded when it's
// been idle for longer than its keep-alive, unless that's zero
type loadedModel struct {
	instance  llama.Instance
	keepAlive time.Duration
	used      time.Time
	users     int // tasks which are using it, which keep it loaded
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// The client's endpoint, which each download replaces with its URL
const defaultEndpoint = "https://" + hostHuggingFace + "/"

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// New returns a manager of the models and voices in the directory at path, which must
// exist and be writable. Returns ErrInvalidArgument when there's no path, it
// isn't a writable directory, or an option isn't valid.
func New(ctx context.Context, path string, opts ...Opt) (_ *Manager, err error) {
	var o opt
	if err := o.apply(opts); err != nil {
		return nil, err
	}
	_, endSpan := otel.StartSpan(o.tracer, ctx, "cache.New",
		attribute.String("arg.path", path),
	)
	defer func() { endSpan(err) }()

	// The directory, which must be writable
	if path == "" {
		return nil, llama.ErrInvalidArgument.With("missing cache directory")
	}
	if path, err = filepath.Abs(path); err != nil {
		return nil, err
	}
	if info, err := os.Stat(path); err != nil {
		return nil, llama.ErrInvalidArgument.Withf("cache directory: %v", err)
	} else if !info.IsDir() {
		return nil, llama.ErrInvalidArgument.Withf("not a directory: %q", path)
	}
	if f, err := os.CreateTemp(path, ".write-test-*"); err != nil {
		return nil, llama.ErrInvalidArgument.Withf("cache directory isn't writable: %v", err)
	} else {
		f.Close()
		os.Remove(f.Name())
	}

	// The client which downloads models: the tracer's options, then the
	// client options, so they can replace them
	clientOpts := []client.ClientOpt{client.OptEndpoint(defaultEndpoint)}
	if o.tracer != nil {
		clientOpts = append(clientOpts, client.OptTracer(o.tracer))
	}
	c, err := client.New(append(clientOpts, o.clientOpts...)...)
	if err != nil {
		return nil, err
	}

	return &Manager{path: path, tracer: o.tracer, client: c, engines: o.engines, loaded: make(map[string]*loadedModel), voiceUsers: make(map[string]int)}, nil
}

// Close unloads the models which are loaded, and returns any errors. A
// model which is loading as it closes is unloaded once it's loaded.
func (m *Manager) Close() error {
	m.loadedMu.Lock()
	defer m.loadedMu.Unlock()
	m.closed = true
	var result error
	for path, loaded := range m.loaded {
		// A model in use is closed once it's released
		if loaded.users == 0 {
			result = errors.Join(result, loaded.instance.Close())
			delete(m.loaded, path)
		}
	}
	return result
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Path returns the absolute path of the cache's directory
func (m *Manager) Path() string {
	return m.path
}
