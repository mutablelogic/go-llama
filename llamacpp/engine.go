// Package llamacpp is the engine which runs llama.cpp's models: chat,
// vision and embedding models
package llamacpp

import (
	"context"
	"path/filepath"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	sys "github.com/mutablelogic/go-llama/sys/llamacpp"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Engine loads llama.cpp's models
type Engine struct{}

// Model is a llama.cpp model, loaded into memory
type Model struct {
	model *sys.Model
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
	var err error
	if m.model != nil {
		err = m.model.Close()
		m.model = nil
	}
	return err
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Name returns the engine's name
func (*Engine) Name() schema.Engine {
	return schema.EngineLlamaCpp
}

// Load loads the model's model file, in the directory. Returns
// ErrNotImplemented when it hasn't one.
func (*Engine) Load(_ context.Context, model *schema.Model, dir string) (llama.Instance, error) {
	file := model.File(schema.FileModel)
	if file == nil {
		return nil, llama.ErrNotImplemented.Withf("%s: no model file", model.Path)
	}
	m, err := sys.LoadModel(filepath.Join(dir, file.Name), sys.DefaultModelParams())
	if err != nil {
		return nil, err
	}
	return &Model{model: m}, nil
}
