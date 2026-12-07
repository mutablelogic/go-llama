// Package llamatts is the engine which runs llama.cpp's text to speech
// models, each of which has a model and its mmproj
package llamatts

import (
	"context"
	"errors"
	"path/filepath"

	// Packages
	otel "github.com/mutablelogic/go-client/pkg/otel"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	sys "github.com/mutablelogic/go-llama/sys/llamacpp"
	attribute "go.opentelemetry.io/otel/attribute"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Engine loads llama.cpp's text to speech models
type Engine struct {
	tracer trace.Tracer
}

// Model is a text to speech model, and its audio pipeline, loaded into
// memory
type Model struct {
	sem    chan struct{} // speaks one request at a time, and isn't closed as it does
	model  *sys.Model
	speech *sys.Speech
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

// Close unloads the audio pipeline, then the model, once it isn't speaking
func (m *Model) Close() error {
	m.sem <- struct{}{}
	defer func() { <-m.sem }()
	var result error
	if m.speech != nil {
		result = errors.Join(result, m.speech.Close())
		m.speech = nil
	}
	if m.model != nil {
		result = errors.Join(result, m.model.Close())
		m.model = nil
	}
	return result
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Name returns the engine's name
func (*Engine) Name() schema.Engine {
	return schema.EngineLlamaTTS
}

// Load loads the model's model file, and its mmproj, in the directory.
// Returns ErrNotImplemented when it hasn't both, and sys/llamacpp's
// ErrNoSpeech when the mmproj doesn't generate audio.
func (e *Engine) Load(ctx context.Context, model *schema.Model, dir string) (_ llama.Instance, err error) {
	_, endSpan := otel.StartSpan(e.tracer, ctx, "llamatts.Load",
		attribute.String("arg.model", model.Path),
	)
	defer func() { endSpan(err) }()

	file, mmproj := model.File(schema.FileModel), model.File(schema.FileMMProj)
	if file == nil || mmproj == nil {
		return nil, llama.ErrNotImplemented.Withf("%s: text to speech needs a model file and an mmproj", model.Path)
	}
	m, err := sys.LoadModel(filepath.Join(dir, file.Name), sys.DefaultModelParams())
	if err != nil {
		return nil, err
	}
	speech, err := sys.NewSpeech(m, filepath.Join(dir, mmproj.Name), sys.DefaultSpeechParams())
	if err != nil {
		return nil, errors.Join(err, m.Close())
	}
	return &Model{model: m, speech: speech, sem: make(chan struct{}, 1)}, nil
}
