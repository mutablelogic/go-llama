// Package parakeet is the engine which runs parakeet's speech to text
// models
package parakeet

import (
	"context"
	"path/filepath"

	// Packages
	otel "github.com/mutablelogic/go-client/pkg/otel"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	sys "github.com/mutablelogic/go-llama/sys/parakeet"
	attribute "go.opentelemetry.io/otel/attribute"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Engine loads parakeet's models
type Engine struct {
	tracer trace.Tracer
}

// Model is a parakeet model, loaded into memory
type Model struct {
	ctx *sys.Context
}

var _ llama.Engine = (*Engine)(nil)

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// New returns the engine. Returns an error when an option isn't valid.
func New(opts ...Opt) (*Engine, error) {
	var o opt
	if err := o.apply(opts); err != nil {
		return nil, err
	}
	return &Engine{tracer: o.tracer}, nil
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
func (e *Engine) Load(ctx context.Context, model *schema.Model, dir string) (_ llama.Instance, err error) {
	_, endSpan := otel.StartSpan(e.tracer, ctx, "parakeet.Load",
		attribute.String("arg.model", model.Path),
	)
	defer func() { endSpan(err) }()

	file := model.File(schema.FileModel)
	if file == nil {
		return nil, llama.ErrNotImplemented.Withf("%s: no model file", model.Path)
	}
	path := filepath.Join(dir, file.Name)
	handle := sys.Parakeet_init_from_file_with_params(path, sys.DefaultContextParams())
	if handle == nil {
		return nil, llama.ErrInternal.Withf("parakeet: can't load %q", path)
	}
	return &Model{ctx: handle}, nil
}
