package cache

import (
	// Packages
	client "github.com/mutablelogic/go-client"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Opt is an option of the manager
type Opt func(*opt) error

type opt struct {
	tracer     trace.Tracer
	clientOpts []client.ClientOpt
	engines    map[schema.Engine]llama.Engine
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

// WithClientOpts appends options of the HTTP client which downloads
// models, such as its user agent, a token, or a transport
func WithClientOpts(opts ...client.ClientOpt) Opt {
	return func(o *opt) error {
		o.clientOpts = append(o.clientOpts, opts...)
		return nil
	}
}

// WithTracer sets the tracer which traces the manager's operations, and
// its downloads, or none, when it's nil
func WithTracer(tracer trace.Tracer) Opt {
	return func(o *opt) error {
		o.tracer = tracer
		return nil
	}
}

// WithEngine adds an engine, which loads the models whose Engine is its
// name. Returns ErrInvalidArgument when it's nil, or there's already an
// engine with its name.
func WithEngine(engine llama.Engine) Opt {
	return func(o *opt) error {
		if engine == nil {
			return llama.ErrInvalidArgument.With("missing engine")
		}
		name := engine.Name()
		if _, exists := o.engines[name]; exists {
			return llama.ErrInvalidArgument.Withf("engine %q: already added", name)
		}
		if o.engines == nil {
			o.engines = make(map[schema.Engine]llama.Engine)
		}
		o.engines[name] = engine
		return nil
	}
}
