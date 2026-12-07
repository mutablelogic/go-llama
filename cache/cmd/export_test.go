//go:build !client

package cmd

import (
	// Packages
	llama "github.com/mutablelogic/go-llama"
	server "github.com/mutablelogic/go-server"
)

// Engines returns the engines which are on, for the tests
func (flags *Flags) Engines(ctx server.Cmd) ([]llama.Engine, error) {
	return flags.engines(ctx)
}

// Size is size, for the tests
var Size = size
