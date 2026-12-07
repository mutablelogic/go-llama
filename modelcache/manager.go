// Package modelcache keeps models in a directory, and the ones in use
// loaded: models for llama.cpp (completion, chat, embeddings), text to
// speech, and speech to text with whisper.cpp and parakeet.
package modelcache

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync"

	// Packages
	otel "github.com/mutablelogic/go-client/pkg/otel"
	llama "github.com/mutablelogic/go-llama"
	attribute "go.opentelemetry.io/otel/attribute"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Manager keeps models in a directory. It's safe to use concurrently.
type Manager struct {
	mu     sync.RWMutex
	path   string
	tracer trace.Tracer
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// DefaultDir is the directory of the models in the user's cache directory,
// when New isn't given one
const DefaultDir = "go-llama/models"

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// New returns a manager of the models in the directory at path, which is
// made when it doesn't exist. An empty path is DefaultDir in the user's
// cache directory. Returns ErrInvalidArgument when an option isn't valid, or
// the path isn't a directory.
func New(ctx context.Context, path string, opts ...Opt) (_ *Manager, err error) {
	var o opt
	if err := o.apply(opts); err != nil {
		return nil, err
	}
	_, endSpan := otel.StartSpan(o.tracer, ctx, "modelcache.New",
		attribute.String("arg.path", path),
	)
	defer func() { endSpan(err) }()

	// The directory, made if it doesn't exist
	if path == "" {
		dir, err := os.UserCacheDir()
		if err != nil {
			return nil, err
		}
		path = filepath.Join(dir, DefaultDir)
	}
	if path, err = filepath.Abs(path); err != nil {
		return nil, err
	}
	if info, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
		if err := os.MkdirAll(path, 0o755); err != nil {
			return nil, err
		}
	} else if err != nil {
		return nil, err
	} else if !info.IsDir() {
		return nil, llama.ErrInvalidArgument.Withf("not a directory: %q", path)
	}

	return &Manager{path: path, tracer: o.tracer}, nil
}

// Close releases the manager's resources
func (m *Manager) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	return nil
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Path returns the absolute path of the models' directory
func (m *Manager) Path() string {
	return m.path
}
