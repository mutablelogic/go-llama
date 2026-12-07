package cmd

import (
	"context"
	"fmt"

	// Packages
	otel "github.com/mutablelogic/go-client/pkg/otel"
	httpclient "github.com/mutablelogic/go-llama/httpclient"
	server "github.com/mutablelogic/go-server"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// ClientCommands are the commands which call the cache's API
type ClientCommands struct {
	ModelCommands
	VoiceCommands
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// WithClient creates a client of the server's API, from the command's
// endpoint and options, and calls the function with it, in a span with the
// name
func WithClient(ctx server.Cmd, span string, fn func(context.Context, *httpclient.Client) error) (err error) {
	endpoint, opts, err := ctx.ClientEndpoint()
	if err != nil {
		return err
	}
	client, err := httpclient.New(endpoint, opts...)
	if err != nil {
		return err
	}
	parent, endSpan := otel.StartSpan(ctx.Tracer(), ctx.Context(), span)
	defer func() { endSpan(err) }()
	return fn(parent, client)
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE FUNCTIONS

// size returns a number of bytes, in the largest unit which keeps it at
// least one, or nothing when it's zero
func size(bytes int64) string {
	const unit = 1024
	if bytes <= 0 {
		return ""
	} else if bytes < unit {
		return fmt.Sprintf("%d B", bytes)
	}
	value, exp := float64(bytes)/unit, 0
	for value >= unit && exp < 4 {
		value /= unit
		exp++
	}
	return fmt.Sprintf("%.1f %ciB", value, "KMGTP"[exp])
}
