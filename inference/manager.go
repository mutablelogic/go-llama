// Package inference runs the cache's models on requests, such as speaking
// text, as tasks, which its task manager queues and runs
package inference

import (
	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	task "github.com/mutablelogic/go-llama/task"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Manager makes tasks of requests, which run the cache's models, which it
// loads, and keeps loaded, and its voices, which it keeps, while they run,
// and queues and runs them
type Manager struct {
	*cache.Manager
	tasks *task.Manager
	dir   string // of the files which tasks make
}

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// New returns a manager of the cache's models and voices, with the options
func New(cache *cache.Manager, opts ...Opt) (*Manager, error) {
	if cache == nil {
		return nil, llama.ErrInvalidArgument.With("no cache")
	}
	var o opt
	if err := o.apply(opts); err != nil {
		return nil, err
	}
	tasks, err := task.New(o.tasks...)
	if err != nil {
		return nil, err
	}
	return &Manager{Manager: cache, tasks: tasks, dir: o.dir}, nil
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Tasks returns the task manager, which queues and runs the tasks
func (m *Manager) Tasks() *task.Manager {
	return m.tasks
}
