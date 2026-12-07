package inference

import (
	// Packages
	task "github.com/mutablelogic/go-llama/task"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Opt is an option of the manager
type Opt func(*opt) error

type opt struct {
	tasks []task.Opt
}

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

func (o *opt) apply(opts []Opt) error {
	for _, fn := range opts {
		if err := fn(o); err != nil {
			return err
		}
	}
	return nil
}

///////////////////////////////////////////////////////////////////////////////
// OPTIONS

// WithConcurrency sets how many tasks run at once, which is at least one,
// or task.DefaultConcurrency
func WithConcurrency(n int) Opt {
	return func(o *opt) error {
		o.tasks = append(o.tasks, task.WithConcurrency(n))
		return nil
	}
}

// WithTracer sets the tracer of the tasks' spans
func WithTracer(tracer trace.Tracer) Opt {
	return func(o *opt) error {
		o.tasks = append(o.tasks, task.WithTracer(tracer))
		return nil
	}
}
