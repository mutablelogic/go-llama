package llama

import (
	"context"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Task is a unit of work, which a loaded model makes from a request, such
// as speaking some text, and a task manager runs
type Task interface {
	// Kind returns what the task does, such as speak
	Kind() string

	// Run runs the task, until it's done, or its context is cancelled
	Run(ctx TaskContext) error
}

// TaskContext is a task's context, which is cancelled when the task is, and
// the functions which say how far the task has got, and what it returned
type TaskContext struct {
	context.Context

	// Progress says how far the task has got, in units of the task's own,
	// such as samples of audio. The total is zero when it isn't known.
	Progress func(current, total uint64)

	// Result sets what the task returned. It can be called more than once,
	// such as with each segment of a transcription, and the last is kept.
	Result func(any)
}
