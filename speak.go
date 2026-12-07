package llama

import (
	// Packages
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Speaker is an engine which speaks text, such as llama.cpp's text to
// speech engine
type Speaker interface {
	// SpeakTask returns a task which speaks the request's text with its
	// model, and clones its voice, calling the function with the audio as
	// it's made, and whose result is a SpeakResult. Returns
	// ErrInvalidArgument when the request isn't valid.
	SpeakTask(req SpeakRequest, fn AudioFn) (Task, error)
}

// AudioFn is called with audio as it's made: float32 PCM, its channels
// interleaved. An error stops the task.
type AudioFn func(samples []float32, sampleRate, channels int) error

// SpeakRequest is a request to speak text with a model, in a voice of the
// model's, or a clone of a voice
type SpeakRequest struct {
	Model    string  `json:"model" help:"Path of the model" example:"ggml-org/tiny-voca-GGUF/tiny-voca-F32"`
	Text     string  `json:"text" help:"Text to speak" example:"Hello, world"`
	Language string  `json:"language,omitempty" help:"Language of the text, or the clone's, or the model's" example:"en" optional:""`
	Voice    string  `json:"voice,omitempty" help:"Voice of the model's, or its first" optional:""`
	Clone    string  `json:"clone,omitempty" help:"Name of a voice to clone, for the models which clone voices" optional:""`
	Speed    float32 `json:"speed,omitempty" help:"Speed of the speech, where 1 is the model's pace" example:"1.0" optional:""`
	Seed     *uint32 `json:"seed,omitempty" help:"Seed of the audio's sampling, or a random one" optional:""`
}

// SpeakResult is what a speak task returned
type SpeakResult struct {
	SampleRate int     `json:"sample_rate" help:"Sample rate of the audio, in Hz" example:"24000"`
	Channels   int     `json:"channels" help:"Channels of the audio, which are interleaved" example:"1"`
	Samples    uint64  `json:"samples" help:"Samples of the audio, in each channel"`
	Duration   float64 `json:"duration" help:"Length of the audio, in seconds" example:"2.5"`
	Frames     int     `json:"frames,omitempty" help:"Frames the model generated, for models which generate frames"`
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// TaskSpeak is the kind of a task which speaks
const TaskSpeak = "speak"

///////////////////////////////////////////////////////////////////////////////
// STRINGIFY

func (r SpeakRequest) String() string {
	return types.Stringify(r)
}

func (r SpeakResult) String() string {
	return types.Stringify(r)
}
