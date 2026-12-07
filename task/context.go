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
