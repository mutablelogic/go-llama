package task

import (
	"context"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/task/schema"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// taskContext is a running task's context
type taskContext struct {
	context.Context
	manager *Manager
	entry   *entry
}

var _ llama.TaskContext = (*taskContext)(nil)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Progress sets how far the task has got
func (c *taskContext) Progress(current, total uint64) {
	c.manager.update(c.entry, func(status *schema.Task) {
		status.Progress = &schema.Progress{Current: current, Total: total}
	})
}

// Result sets what the task returned
func (c *taskContext) Result(result any) {
	c.manager.update(c.entry, func(status *schema.Task) {
		status.Result = result
	})
}

// WithModel calls the function with the model, from the manager's
// resources. Returns ErrNotImplemented when it has none.
func (c *taskContext) WithModel(path string, fn func(llama.Instance) error) error {
	if c.manager.resources == nil {
		return llama.ErrNotImplemented.With("the task manager has no models")
	}
	return c.manager.resources.WithModel(c, path, fn)
}

// WithVoice calls the function with the voice's clip, from the manager's
// resources. Returns ErrNotImplemented when it has none.
func (c *taskContext) WithVoice(name string, fn func(llama.VoiceClip) error) error {
	if c.manager.resources == nil {
		return llama.ErrNotImplemented.With("the task manager has no voices")
	}
	return c.manager.resources.WithVoice(c, name, fn)
}
