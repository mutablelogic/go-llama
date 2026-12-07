package llama

import (
	"context"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Task is a unit of work, which an engine makes from a request, such as
// speaking some text, and a task manager runs
type Task interface {
	// Kind returns what the task does, such as speak
	Kind() string

	// Run runs the task, until it's done, or its context is cancelled
	Run(ctx TaskContext) error
}

// TaskContext is a task's context, which is cancelled when the task is,
// with which a task says how far it's got, and what it returned, and uses
// the resources which it needs, such as its model, which are kept for it
// while it uses them
type TaskContext interface {
	context.Context

	// Progress says how far the task has got, in units of the task's own,
	// such as samples of audio. The total is zero when it isn't known.
	Progress(current, total uint64)

	// Result sets what the task returned. It can be called more than once,
	// such as with each segment of a transcription, and the last is kept.
	Result(any)

	// WithModel calls the function with the model at the path, loading it
	// when it isn't loaded, and keeps it loaded until the function returns
	WithModel(path string, fn func(Instance) error) error

	// WithVoice calls the function with the voice's clip, and keeps the
	// voice until the function returns
	WithVoice(name string, fn func(VoiceClip) error) error
}

// Resources are what tasks use, such as models, which a task manager's
// tasks get through their TaskContext
type Resources interface {
	// WithModel calls the function with the model at the path, loading it
	// when it isn't loaded, and keeps it loaded until the function returns
	WithModel(ctx context.Context, path string, fn func(Instance) error) error

	// WithVoice calls the function with the voice's clip, and keeps the
	// voice until the function returns
	WithVoice(ctx context.Context, name string, fn func(VoiceClip) error) error
}

// VoiceClip is a voice's clip, which a text to speech model clones, and
// what's known of it
type VoiceClip struct {
	Name       string // Name of the voice
	Path       string // WAV, MP3 or FLAC file
	Transcript string // What's said in the clip, when it's known
	Language   string // Language spoken in the clip, when it's known
}
