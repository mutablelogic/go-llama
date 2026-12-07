//go:build client

package main

import (
	// Packages
	cachecmd "github.com/mutablelogic/go-llama/cache/cmd"
	inferencecmd "github.com/mutablelogic/go-llama/inference/cmd"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// CLI is the client, which has the commands which call a server, but not
// the commands which run a server. It's built with the "client" tag, which
// leaves the server out of the command packages too.
type CLI struct {
	Cache     cachecmd.ClientCommands     `embed:""`
	Inference inferencecmd.ClientCommands `embed:""`
}
