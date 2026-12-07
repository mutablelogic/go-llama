package httpclient_test

import (
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	test "github.com/mutablelogic/go-llama/cache/test"
	httpclient "github.com/mutablelogic/go-llama/httpclient"
	require "github.com/stretchr/testify/require"
)

const modelURL = "https://example.com/org/repo/stories-Q8_0.gguf"

// newClient returns a client of a server, whose exchanges are checked
// against its OpenAPI specification, of a manager which downloads the test
// model from any URL, and loads models with a fake engine for llama.cpp
func newClient(t *testing.T) (*httpclient.Client, *test.Engine) {
	t.Helper()
	engine := &test.Engine{Kind: schema.EngineLlamaCpp}
	manager := test.NewManager(t, test.WithServer(t, test.NewFileServer(t, test.Model)), cache.WithEngine(engine))
	server := test.NewServer(t, manager)
	client, err := httpclient.New(server.URL + test.Prefix)
	require.NoError(t, err)
	return client, engine
}

// status returns the HTTP status of an error
func status(err error) int {
	code, _ := llama.HTTPStatus(err)
	return code
}
