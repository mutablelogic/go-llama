// Package whisper is the engine which runs whisper.cpp's speech to text
// models
package whisper

import (
	"context"
	"path/filepath"

	// Packages
	otel "github.com/mutablelogic/go-client/pkg/otel"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	sys "github.com/mutablelogic/go-llama/sys/whisper"
	attribute "go.opentelemetry.io/otel/attribute"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Engine loads whisper.cpp's models
type Engine struct {
	tracer trace.Tracer
}

// Model is a whisper.cpp model, loaded into memory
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
		sys.Whisper_free(m.ctx)
		m.ctx = nil
	}
	return nil
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Name returns the engine's name
func (*Engine) Name() schema.Engine {
	return schema.EngineWhisper
}

// Load loads the model's model file, in the directory. Returns
// ErrNotImplemented when it hasn't one, such as a voice activity detection
// model, which isn't loaded yet, and ErrInternal when whisper.cpp can't load
// it.
func (e *Engine) Load(ctx context.Context, model *schema.Model, dir string) (_ llama.Instance, err error) {
	_, endSpan := otel.StartSpan(e.tracer, ctx, "whisper.Load",
		attribute.String("arg.model", model.Path),
	)
	defer func() { endSpan(err) }()

	file := model.File(schema.FileModel)
	if file == nil {
		return nil, llama.ErrNotImplemented.Withf("%s: no model file", model.Path)
	}
	path := filepath.Join(dir, file.Name)
	handle := sys.Whisper_init_from_file_with_params(path, sys.DefaultContextParams())
	if handle == nil {
		return nil, llama.ErrInternal.Withf("whisper: can't load %q", path)
	}
	return &Model{ctx: handle}, nil
}
