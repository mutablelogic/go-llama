//go:build !client

// Package cmd has the inference manager's flags, which create it over a
// cache, with its HTTP API, for a server
package cmd

import (
	"context"

	// Packages
	cache "github.com/mutablelogic/go-llama/cache"
	inference "github.com/mutablelogic/go-llama/inference"
	httphandler "github.com/mutablelogic/go-llama/inference/httphandler"
	server "github.com/mutablelogic/go-server"
	cmd "github.com/mutablelogic/go-server/pkg/cmd"
	httprouter "github.com/mutablelogic/go-server/pkg/httprouter"
	errgroup "golang.org/x/sync/errgroup"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Flags are how many tasks run at once
type Flags struct {
	Concurrency int `name:"concurrency" env:"LLAMA_CONCURRENCY" default:"1" help:"Tasks which run at once"`
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// WithInferenceManager creates the inference manager over the cache, with
// the command's tracer, whose tasks' files, such as audio, are in the
// command's cache folder, registers its HTTP API, and its tasks', with the
// server, when it isn't nil, and calls the function with the manager, and
// the command, whose context is cancelled when the tasks stop running with
// an error. The tasks run until the function returns, when the running ones
// are cancelled, and waited for.
func (flags *Flags) WithInferenceManager(ctx server.Cmd, runner *cmd.RunServer, cache *cache.Manager, fn func(server.Cmd, *inference.Manager) error) error {
	output, err := ctx.CacheDir()
	if err != nil {
		return err
	}
	manager, err := inference.New(cache, inference.WithConcurrency(flags.Concurrency), inference.WithTracer(ctx.Tracer()), inference.WithDir(output))
	if err != nil {
		return err
	}

	// The HTTP API
	if runner != nil {
		runner.Register(func(router *httprouter.Router) error {
			ctx.Logger().DebugContext(ctx.Context(), "registering inference handlers")
			return httphandler.RegisterHandlers(manager, router)
		})
	}

	// Run the tasks, and the function, until the function returns, or the
	// tasks stop with an error, which cancels the function's context
	group, errctx := errgroup.WithContext(ctx.Context())
	runCtx, cancel := context.WithCancel(errctx)
	group.Go(func() error {
		return manager.Run(runCtx, ctx.Logger())
	})
	group.Go(func() error {
		defer cancel()
		return fn(ctx.WithContext(errctx), manager)
	})
	return group.Wait()
}
