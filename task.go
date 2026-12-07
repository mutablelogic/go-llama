package llama

import (
	"context"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Task is a unit of work, made from a request, such as speaking some
// text, which a task manager runs
type Task interface {
	// Kind returns what the task does, such as speak
	Kind() string

	// Run runs the task, until it's done, or its context is cancelled
	Run(ctx TaskContext) error
}

// TaskContext is a task's context, which is cancelled when the task is,
// with which a task says how far it's got, and what it returned
type TaskContext interface {
	context.Context

	// Progress says how far the task has got, in units of the task's own,
	// such as samples of audio. The total is zero when it isn't known.
	Progress(current, total uint64)

	// Result sets what the task returned. It can be called more than once,
	// such as with each segment of a transcription, and the last is kept.
	Result(any)
}

// VoiceClip is a voice's clip, which a text to speech model clones, and
// what's known of it
type VoiceClip struct {
	Name       string // Name of the voice
	Path       string // WAV, MP3 or FLAC file
	Transcript string // What's said in the clip, when it's known
	Language   string // Language spoken in the clip, when it's known
}
