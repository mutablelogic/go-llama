package httpclient_test

import (
	"context"
	"errors"
	"net/http"
	"os"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	test "github.com/mutablelogic/go-llama/cache/test"
	httpclient "github.com/mutablelogic/go-llama/httpclient"
	types "github.com/mutablelogic/go-server/pkg/types"
	assert "github.com/stretchr/testify/assert"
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

func Test_Model_001(t *testing.T) {
	// A model is downloaded, got, listed, loaded with its progress,
	// unloaded and deleted
	assert := assert.New(t)
	ctx := context.Background()
	client, engine := newClient(t)

	// Downloaded, then got by its path, which has a "/" in it
	model, err := client.DownloadModel(ctx, schema.ModelDownloadRequest{Name: modelURL}, nil)
	require.NoError(t, err)
	assert.Equal(schema.ModelCached, model.Status)
	got, err := client.GetModel(ctx, model.Path)
	require.NoError(t, err)
	assert.Equal(model, got)

	// Listed, with filters and a limit
	list, err := client.ListModels(ctx, schema.ModelListRequest{Status: schema.ModelCached})
	require.NoError(t, err)
	if assert.Len(list.Body, 1) {
		assert.Equal(model.Path, list.Body[0].Path)
	}
	list, err = client.ListModels(ctx, schema.ModelListRequest{Engine: schema.EngineWhisper, OffsetLimit: schema.OffsetLimit{Offset: 1, Limit: types.Ptr(uint64(2))}})
	require.NoError(t, err)
	assert.Len(list.Body, 2)
	assert.Greater(list.Count, uint64(3))

	// Loaded, streaming its progress, which is none, as it's downloaded
	var events []schema.ProgressEvent
	model, err = client.DownloadModel(ctx, schema.ModelDownloadRequest{Name: modelURL, Load: true, KeepAlive: "5m"}, func(event schema.ProgressEvent) error {
		events = append(events, event)
		return nil
	})
	require.NoError(t, err)
	assert.Equal(schema.ModelLoaded, model.Status)
	assert.NotZero(model.ExpiresAt)
	assert.Equal(1, engine.Loads())
	assert.Empty(events, "nothing to download")

	// A loaded model isn't deleted; unloaded, then deleted
	_, err = client.DeleteModel(ctx, model.Path)
	assert.Equal(http.StatusConflict, status(err))
	model, err = client.UnloadModel(ctx, model.Path)
	require.NoError(t, err)
	assert.Equal(schema.ModelCached, model.Status)
	model, err = client.DeleteModel(ctx, model.Path)
	require.NoError(t, err)
	assert.Equal(schema.ModelCached, model.Status)
	_, err = client.GetModel(ctx, model.Path)
	assert.Equal(http.StatusNotFound, status(err), "deleted, and it's not a common model")
}

func Test_Model_002(t *testing.T) {
	// A download streams each file's progress, and stops when the progress
	// function fails
	assert := assert.New(t)
	ctx := context.Background()
	client, _ := newClient(t)

	var events []schema.ProgressEvent
	model, err := client.DownloadModel(ctx, schema.ModelDownloadRequest{Name: modelURL}, func(event schema.ProgressEvent) error {
		events = append(events, event)
		return nil
	})
	require.NoError(t, err)
	if assert.NotEmpty(events) {
		last := events[len(events)-1]
		assert.Equal(last.Total, last.Received)
		assert.Equal(100.0, last.Percent)
	}
	_, err = client.DeleteModel(ctx, model.Path)
	require.NoError(t, err)

	errStop := errors.New("stop")
	_, err = client.DownloadModel(ctx, schema.ModelDownloadRequest{Name: modelURL}, func(schema.ProgressEvent) error {
		return errStop
	})
	assert.ErrorIs(err, errStop)
}

func Test_Model_003(t *testing.T) {
	// Errors: no name or path, and a server's error is its status
	assert := assert.New(t)
	ctx := context.Background()
	client, _ := newClient(t)

	_, err := client.DownloadModel(ctx, schema.ModelDownloadRequest{Name: " "}, nil)
	assert.ErrorIs(err, llama.ErrInvalidArgument)
	_, err = client.GetModel(ctx, "")
	assert.ErrorIs(err, llama.ErrInvalidArgument)
	_, err = client.DownloadModel(ctx, schema.ModelDownloadRequest{Name: "not/a/model"}, nil)
	assert.Equal(http.StatusNotFound, status(err))
	_, err = client.DownloadModel(ctx, schema.ModelDownloadRequest{Name: "not/a/model"}, func(schema.ProgressEvent) error { return nil })
	assert.ErrorContains(err, "not/a/model", "an error event")
	_, err = client.ListModels(ctx, schema.ModelListRequest{Status: "lost"})
	assert.Equal(http.StatusBadRequest, status(err))
}

func Test_Voice_001(t *testing.T) {
	// A voice is created, got, listed, updated and deleted
	assert := assert.New(t)
	ctx := context.Background()
	client, _ := newClient(t)

	clip, err := os.Open(test.Testdata("jfk.wav"))
	require.NoError(t, err)
	defer clip.Close()
	voice, err := client.CreateVoice(ctx, "jfk", schema.VoiceMeta{Language: "en", Transcript: "ask not"}, clip)
	require.NoError(t, err)
	assert.Equal("jfk", voice.Name)
	assert.Equal("en", voice.Language)
	assert.Equal("ask not", voice.Transcript)
	assert.Equal("wav", voice.Format)

	got, err := client.GetVoice(ctx, "jfk")
	require.NoError(t, err)
	assert.Equal(voice, got)

	list, err := client.ListVoices(ctx, schema.VoiceListRequest{Language: "en"})
	require.NoError(t, err)
	assert.Equal(uint64(1), list.Count)
	list, err = client.ListVoices(ctx, schema.VoiceListRequest{Language: "fr"})
	require.NoError(t, err)
	assert.Zero(list.Count)

	voice, err = client.UpdateVoice(ctx, "jfk", schema.VoiceMeta{Description: "a president"})
	require.NoError(t, err)
	assert.Equal("a president", voice.Description)
	assert.Empty(voice.Language, "replaced")

	_, err = client.DeleteVoice(ctx, "jfk")
	require.NoError(t, err)
	_, err = client.GetVoice(ctx, "jfk")
	assert.Equal(http.StatusNotFound, status(err))
	_, err = client.CreateVoice(ctx, "", schema.VoiceMeta{}, clip)
	assert.ErrorIs(err, llama.ErrInvalidArgument)
}
