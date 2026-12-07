// Package task runs tasks, such as transcribing audio, which engines make,
// in a pool, which runs at most a number of them at once, and queues the
// rest, in the order they're added
package task

import (
	"context"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Task is a unit of work, which an engine makes from a request, such as a
// transcription of a model, and the manager runs, once the pool has room
type Task interface {
	// Kind returns what the task does, such as transcribe
	Kind() string

	// Run runs the task, until it's done, or its context is cancelled
	Run(ctx Context) error
}

// Context is a task's context, which is cancelled when the task is, and
// the functions which say how far the task has got, and what it returned
type Context struct {
	context.Context

	// Progress says how far the task has got, in units of the task's own,
	// such as bytes or seconds of audio. The total is zero when it isn't
	// known.
	Progress func(current, total uint64)

	// Result sets what the task returned. It can be called more than once,
	// such as with each segment of a transcription, and the last is kept.
	Result func(any)
}
