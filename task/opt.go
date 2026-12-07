package task

import (
	// Packages
	llama "github.com/mutablelogic/go-llama"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Opt is an option of the manager
type Opt func(*opt) error

type opt struct {
	concurrency int
	tracer      trace.Tracer
	resources   llama.Resources
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// DefaultConcurrency is how many tasks run at once, by default, as a model
// usually runs one task at a time
const DefaultConcurrency = 1

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

func (o *opt) apply(opts []Opt) error {
	o.concurrency = DefaultConcurrency
	for _, fn := range opts {
		if err := fn(o); err != nil {
			return err
		}
	}
	return nil
}

///////////////////////////////////////////////////////////////////////////////
// OPTIONS

// WithConcurrency sets how many tasks run at once, which is at least one
func WithConcurrency(n int) Opt {
	return func(o *opt) error {
		if n < 1 {
			return llama.ErrInvalidArgument.Withf("concurrency must be at least one, not %d", n)
		}
		o.concurrency = n
		return nil
	}
}

// WithTracer sets the tracer of the manager's spans, and its tasks'
func WithTracer(tracer trace.Tracer) Opt {
	return func(o *opt) error {
		o.tracer = tracer
		return nil
	}
}

// WithResources sets the resources, such as models, which tasks use, such
// as a cache. Without them, a task can't use any.
func WithResources(resources llama.Resources) Opt {
	return func(o *opt) error {
		o.resources = resources
		return nil
	}
}
