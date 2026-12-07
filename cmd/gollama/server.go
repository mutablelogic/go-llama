//go:build !client

package main

import (
	// Packages
	cache "github.com/mutablelogic/go-llama/cache"
	cachecmd "github.com/mutablelogic/go-llama/cache/cmd"
	inference "github.com/mutablelogic/go-llama/inference"
	inferencecmd "github.com/mutablelogic/go-llama/inference/cmd"
	server "github.com/mutablelogic/go-server"
	servercmd "github.com/mutablelogic/go-server/pkg/cmd"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// CLI is the server, which is left out with the "client" tag, as it needs
// the engines' libraries
type CLI struct {
	Server    ServerCommands              `embed:""`
	Cache     cachecmd.ClientCommands     `embed:""`
	Inference inferencecmd.ClientCommands `embed:""`
}

type ServerCommands struct {
	RunServer RunServer `cmd:"" name:"run" help:"Run the server." group:"SERVER"`
	servercmd.OpenAPICommands
}

type RunServer struct {
	Cache     cachecmd.Flags     `embed:""`
	Inference inferencecmd.Flags `embed:""`
	servercmd.RunServer
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Run runs the server, with the cache of models and voices, the tasks which
// use them, and their APIs, until it's stopped
func (runner *RunServer) Run(ctx server.Cmd) error {
	ctx.Logger().InfoContext(ctx.Context(), "starting server", "name", ctx.Name(), "version", ctx.Version())
	return runner.Cache.WithCacheManager(ctx, &runner.RunServer, func(ctx server.Cmd, cache *cache.Manager) error {
		return runner.Inference.WithInferenceManager(ctx, &runner.RunServer, cache, func(ctx server.Cmd, _ *inference.Manager) error {
			return runner.RunServer.Run(ctx)
		})
	})
}
