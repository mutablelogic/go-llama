package inference

import (
	"os"
	"path/filepath"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	task "github.com/mutablelogic/go-llama/task"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Opt is an option of the manager
type Opt func(*opt) error

type opt struct {
	dir   string
	tasks []task.Opt
}

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

func (o *opt) apply(opts []Opt) error {
	o.dir = filepath.Join(os.TempDir(), "go-llama")
	for _, fn := range opts {
		if err := fn(o); err != nil {
			return err
		}
	}
	return nil
}

///////////////////////////////////////////////////////////////////////////////
// OPTIONS

// WithDir sets the directory of the files which tasks make, such as audio,
// which is made when it's needed, rather than a go-llama directory in the
// system's temporary directory
func WithDir(dir string) Opt {
	return func(o *opt) error {
		if dir == "" {
			return llama.ErrInvalidArgument.With("no directory")
		}
		o.dir = dir
		return nil
	}
}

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
