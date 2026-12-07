// Package inference runs the cache's models on requests, such as speaking
// text, as tasks, which a task manager runs
package inference

import (
	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Manager makes tasks of requests, which run the cache's models, which it
// loads, and keeps loaded, and its voices, which it keeps, while they run
type Manager struct {
	*cache.Manager
}

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// New returns a manager of the cache's models and voices
func New(cache *cache.Manager) (*Manager, error) {
	if cache == nil {
		return nil, llama.ErrInvalidArgument.With("no cache")
	}
	return &Manager{Manager: cache}, nil
}
