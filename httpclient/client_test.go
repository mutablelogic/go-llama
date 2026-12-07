package httpclient_test

import (
	"context"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	test "github.com/mutablelogic/go-llama/cache/test"
	httpclient "github.com/mutablelogic/go-llama/httpclient"
	inference "github.com/mutablelogic/go-llama/inference"
	inferencehandler "github.com/mutablelogic/go-llama/inference/httphandler"
	httprouter "github.com/mutablelogic/go-server/pkg/httprouter"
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

// newInferenceClient returns a client of a server of a running inference
// manager, whose exchanges are checked against its OpenAPI specification,
// with a model whose engine speaks with the function, and the model's path
func newInferenceClient(t *testing.T, speak func(context.Context, llama.SpeakRequest, *llama.VoiceClip, llama.AudioFn) (llama.SpeakResult, error)) (*httpclient.Client, *inference.Manager, string) {
	t.Helper()
	engine := &test.Engine{Kind: schema.EngineLlamaCpp, Speak: speak}
	cache := test.NewManager(t, test.WithServer(t, test.NewFileServer(t, test.Model)), cache.WithEngine(engine))
	model, err := cache.DownloadModel(context.Background(), modelURL, nil)
	require.NoError(t, err)
	manager, err := inference.New(cache, inference.WithDir(t.TempDir()))
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	stopped := make(chan error)
	go func() {
		stopped <- manager.Run(ctx, nil)
	}()
	t.Cleanup(func() {
		cancel()
		require.NoError(t, <-stopped)
	})
	server := test.NewServerFunc(t, func(router *httprouter.Router) error {
		return inferencehandler.RegisterHandlers(manager, router)
	})
	client, err := httpclient.New(server.URL + test.Prefix)
	require.NoError(t, err)
	return client, manager, model.Path
}

// status returns the HTTP status of an error
func status(err error) int {
	code, _ := llama.HTTPStatus(err)
	return code
}
