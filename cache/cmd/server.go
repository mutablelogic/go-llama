//go:build !client

// Package cmd has the cache's flags, which create the cache, its engines,
// and its HTTP API, for a server
package cmd

import (
	"context"
	"errors"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	httphandler "github.com/mutablelogic/go-llama/cache/httphandler"
	llamacpp "github.com/mutablelogic/go-llama/llamacpp"
	llamatts "github.com/mutablelogic/go-llama/llamatts"
	parakeet "github.com/mutablelogic/go-llama/parakeet"
	whisper "github.com/mutablelogic/go-llama/whisper"
	server "github.com/mutablelogic/go-server"
	cmd "github.com/mutablelogic/go-server/pkg/cmd"
	httprouter "github.com/mutablelogic/go-server/pkg/httprouter"
	errgroup "golang.org/x/sync/errgroup"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Flags are the cache's directory, and which engines load its models
type Flags struct {
	Path     string `name:"path" env:"LLAMA_CACHE" type:"existingdir" help:"Directory of the cache's models and voices, which must be writable (default: the user's cache folder)"`
	LlamaCpp bool   `name:"llamacpp" default:"true" negatable:"" help:"Load llama.cpp's chat, vision and embedding models"`
	LlamaTTS bool   `name:"llamatts" default:"true" negatable:"" help:"Load llama.cpp's text to speech models"`
	Whisper  bool   `name:"whisper" default:"true" negatable:"" help:"Load whisper.cpp's speech to text models"`
	Parakeet bool   `name:"parakeet" default:"true" negatable:"" help:"Load parakeet's speech to text models"`
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// WithCacheManager creates the engines which are on, and the cache, in the
// directory, or the command's cache folder when there's none, with the
// command's tracer, and its client options for the cache's downloads, such
// as logging them when it's debugging, registers the cache's HTTP API with the
// server, when it isn't nil, and calls the function with the cache, and the
// command, whose context is cancelled when the cache stops running with an
// error. The cache runs, pruning itself and unloading idle models, until the
// function returns, and is then closed, which unloads its models.
func (flags *Flags) WithCacheManager(ctx server.Cmd, runner *cmd.RunServer, fn func(server.Cmd, *cache.Manager) error) (result error) {
	// The engines, and the cache
	engines, err := flags.engines(ctx)
	if err != nil {
		return err
	}
	_, clientOpts, err := ctx.ClientEndpoint()
	if err != nil {
		return err
	}
	opts := []cache.Opt{cache.WithTracer(ctx.Tracer()), cache.WithClientOpts(clientOpts...)}
	for _, engine := range engines {
		opts = append(opts, cache.WithEngine(engine))
	}
	path := flags.Path
	if path == "" {
		if path, err = ctx.CacheDir(); err != nil {
			return err
		}
	}
	manager, err := cache.New(ctx.Context(), path, opts...)
	if err != nil {
		return err
	}
	defer func() {
		result = errors.Join(result, manager.Close())
	}()

	// The cache's HTTP API
	if runner != nil {
		runner.Register(func(router *httprouter.Router) error {
			ctx.Logger().DebugContext(ctx.Context(), "registering cache handlers")
			return httphandler.RegisterHandlers(manager, router)
		})
	}

	// Run the cache, and the function, until the function returns, or the
	// cache stops with an error, which cancels the function's context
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

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// engines returns the engines which are on, with the command's tracer
func (flags *Flags) engines(ctx server.Cmd) ([]llama.Engine, error) {
	var result []llama.Engine
	var errs []error
	add := func(engine llama.Engine, err error) {
		if err != nil {
			errs = append(errs, err)
		} else {
			result = append(result, engine)
		}
	}
	tracer := ctx.Tracer()
	if flags.LlamaCpp {
		add(llamacpp.New(llamacpp.WithTracer(tracer)))
	}
	if flags.LlamaTTS {
		add(llamatts.New(llamatts.WithTracer(tracer)))
	}
	if flags.Whisper {
		add(whisper.New(whisper.WithTracer(tracer)))
	}
	if flags.Parakeet {
		add(parakeet.New(parakeet.WithTracer(tracer)))
	}
	return result, errors.Join(errs...)
}
