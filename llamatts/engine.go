// Package llamatts is the engine which runs llama.cpp's text to speech
// models, each of which has a model and its mmproj
package llamatts

import (
	"context"
	"errors"
	"path/filepath"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	sys "github.com/mutablelogic/go-llama/sys/llamacpp"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Engine loads llama.cpp's text to speech models
type Engine struct{}

// Model is a text to speech model, and its audio pipeline, loaded into
// memory
type Model struct {
	model  *sys.Model
	speech *sys.Speech
}

var _ llama.Engine = (*Engine)(nil)

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// New returns the engine
func New() *Engine {
	return &Engine{}
}

// Close unloads the audio pipeline, then the model
func (m *Model) Close() error {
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
func (*Engine) Load(_ context.Context, model *schema.Model, dir string) (llama.Instance, error) {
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
	return &Model{model: m, speech: speech}, nil
}
