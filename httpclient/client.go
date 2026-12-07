// Package httpclient is a client of the cache's HTTP API, which needs none
// of the engines' libraries
package httpclient

import (
	// Packages
	client "github.com/mutablelogic/go-client"
	schema "github.com/mutablelogic/go-llama/cache/schema"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Client is a client of the cache's HTTP API, which wraps the base HTTP
// client, with typed methods for its requests
type Client struct {
	*client.Client
}

// ProgressFn is called with each progress event as a model downloads. An
// error stops the download.
type ProgressFn func(schema.ProgressEvent) error

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// New returns a client of the cache's API, at the URL, which is the
// server's API endpoint, such as http://localhost:8084/api, with the
// options
func New(url string, opts ...client.ClientOpt) (*Client, error) {
	c, err := client.New(append(opts, client.OptEndpoint(url))...)
	if err != nil {
		return nil, err
	}
	return &Client{Client: c}, nil
}
