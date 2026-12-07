package llama

import (
	"context"
	"io"

	// Packages
	schema "github.com/mutablelogic/go-llama/cache/schema"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Engine loads the models which it runs into memory, such as whisper.cpp's.
// A model's engine is its schema.Model.Engine.
type Engine interface {
	// Name returns the engine's name, which is the Engine of the models it runs
	Name() schema.Engine

	// Load loads the model, whose files are in the directory, into memory.
	// Returns ErrNotImplemented when the engine can't load it, such as when
	// it hasn't the file the engine needs.
	Load(ctx context.Context, model *schema.Model, dir string) (Instance, error)
}

// Instance is a model loaded into memory, which Close unloads
type Instance interface {
	io.Closer
}
