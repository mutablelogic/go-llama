// Package parakeet is the engine which runs parakeet's speech to text
// models
package parakeet

import (
	"context"
	"path/filepath"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	sys "github.com/mutablelogic/go-llama/sys/parakeet"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Engine loads parakeet's models
type Engine struct{}

// Model is a parakeet model, loaded into memory
type Model struct {
	ctx *sys.Context
}

var _ llama.Engine = (*Engine)(nil)

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// New returns the engine
func New() *Engine {
	return &Engine{}
}

// Close unloads the model
func (m *Model) Close() error {
	if m.ctx != nil {
		sys.Parakeet_free(m.ctx)
		m.ctx = nil
	}
	return nil
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Name returns the engine's name
func (*Engine) Name() schema.Engine {
	return schema.EngineParakeet
}

// Load loads the model's model file, in the directory. Returns
// ErrNotImplemented when it hasn't one, and ErrInternal when parakeet can't
// load it.
func (*Engine) Load(_ context.Context, model *schema.Model, dir string) (llama.Instance, error) {
	file := model.File(schema.FileModel)
	if file == nil {
		return nil, llama.ErrNotImplemented.Withf("%s: no model file", model.Path)
	}
	path := filepath.Join(dir, file.Name)
	ctx := sys.Parakeet_init_from_file_with_params(path, sys.DefaultContextParams())
	if ctx == nil {
		return nil, llama.ErrInternal.Withf("parakeet: can't load %q", path)
	}
	return &Model{ctx: ctx}, nil
}
