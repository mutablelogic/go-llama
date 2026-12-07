package httphandler_test

import (
	"context"
	"net/http"
	"testing"
	"uuid"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	test "github.com/mutablelogic/go-llama/cache/test"
	inference "github.com/mutablelogic/go-llama/inference"
	httphandler "github.com/mutablelogic/go-llama/inference/httphandler"
	taskschema "github.com/mutablelogic/go-llama/task/schema"
	httprouter "github.com/mutablelogic/go-server/pkg/httprouter"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

// engine is a fake engine whose models speak two blocks of a hundred
// samples, calling onSpeak first
type engine struct {
	*test.Engine
	onSpeak func() error
}

type speaker struct {
	llama.Instance
	engine *engine
}

func (e *engine) Load(ctx context.Context, model *schema.Model, dir string) (llama.Instance, error) {
	instance, err := e.Engine.Load(ctx, model, dir)
	if err != nil {
		return nil, err
	}
	return speaker{Instance: instance, engine: e}, nil
}

func (s speaker) Speak(_ context.Context, _ llama.SpeakRequest, _ *llama.VoiceClip, fn llama.AudioFn) (llama.SpeakResult, error) {
	if s.engine.onSpeak != nil {
		if err := s.engine.onSpeak(); err != nil {
			return llama.SpeakResult{}, err
		}
	}
	for range 2 {
		if err := fn(make([]float32, 100), 1000, 1); err != nil {
			return llama.SpeakResult{}, err
		}
	}
	return llama.SpeakResult{SampleRate: 1000, Channels: 1, Samples: 200, Duration: 0.2}, nil
}

// newServer returns a running manager with the engine, a model of it, and
// a server of its API, whose exchanges are checked against its OpenAPI
// specification
func newServer(t *testing.T, e *engine) (*inference.Manager, *test.Server, string) {
	t.Helper()
	m, err := inference.New(test.NewManager(t, cache.WithEngine(e)), inference.WithDir(t.TempDir()))
	require.NoError(t, err)
	srv := test.NewFileServer(t, test.Model)
	model, err := m.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	stopped := make(chan error)
	go func() {
		stopped <- m.Run(ctx, nil)
	}()
	t.Cleanup(func() {
		cancel()
		assert.NoError(t, <-stopped)
	})
	server := test.NewServerFunc(t, func(router *httprouter.Router) error {
		return httphandler.RegisterHandlers(m, router)
	})
	return m, server, model.Path
}

func Test_Speak_001(t *testing.T) {
	// Text is spoken by a task, whose audio is got once it's done, until the
	// task is deleted
	assert := assert.New(t)
	m, server, path := newServer(t, &engine{Engine: &test.Engine{Kind: schema.EngineLlamaCpp}})

	var queued taskschema.Task
	require.Equal(t, http.StatusAccepted, server.JSON(t, http.MethodPost, "speak", llama.SpeakRequest{Model: path, Text: "hello"}, &queued))
	assert.Equal(llama.TaskSpeak, queued.Kind)
	_, err := m.Tasks().Wait(context.Background(), queued.ID)
	require.NoError(t, err)

	var done taskschema.Task
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "task/"+queued.ID.String(), nil, &done))
	assert.Equal(taskschema.StateDone, done.State)
	assert.Equal(map[string]any{"sample_rate": float64(1000), "channels": float64(1), "samples": float64(200), "duration": 0.2}, done.Result)

	status, audio := server.Do(t, http.MethodGet, "speak/"+queued.ID.String(), nil)
	require.Equal(t, http.StatusOK, status)
	assert.Equal("RIFF", string(audio[:4]))
	assert.Len(audio, 44+200*2)

	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodDelete, "task/"+queued.ID.String(), nil, &done))
	status, _ = server.Do(t, http.MethodGet, "speak/"+queued.ID.String(), nil)
	assert.Equal(http.StatusNotFound, status)
}

func Test_Speak_002(t *testing.T) {
	// A request which isn't valid isn't queued, and a task which isn't done,
	// or failed, or isn't there, has no audio
	assert := assert.New(t)
	e := &engine{Engine: &test.Engine{Kind: schema.EngineLlamaCpp}}
	m, server, path := newServer(t, e)
	status, _ := server.Do(t, http.MethodPost, "speak", llama.SpeakRequest{Model: path})
	assert.Equal(http.StatusBadRequest, status, "no text")
	status, _ = server.Do(t, http.MethodGet, "speak/not-a-uuid", nil)
	assert.Equal(http.StatusBadRequest, status)
	status, _ = server.Do(t, http.MethodGet, "speak/"+uuid.New().String(), nil)
	assert.Equal(http.StatusNotFound, status)

	// Running
	speaking, release := make(chan struct{}), make(chan struct{})
	e.onSpeak = func() error {
		close(speaking)
		<-release
		return nil
	}
	var queued taskschema.Task
	require.Equal(t, http.StatusAccepted, server.JSON(t, http.MethodPost, "speak", llama.SpeakRequest{Model: path, Text: "hello"}, &queued))
	<-speaking
	status, _ = server.Do(t, http.MethodGet, "speak/"+queued.ID.String(), nil)
	assert.Equal(http.StatusConflict, status, "running")
	close(release)
	_, err := m.Tasks().Wait(context.Background(), queued.ID)
	require.NoError(t, err)

	// Failed
	require.Equal(t, http.StatusAccepted, server.JSON(t, http.MethodPost, "speak", llama.SpeakRequest{Model: "org/repo/missing", Text: "hello"}, &queued))
	done, err := m.Tasks().Wait(context.Background(), queued.ID)
	require.NoError(t, err)
	assert.Equal(taskschema.StateError, done.State)
	status, _ = server.Do(t, http.MethodGet, "speak/"+queued.ID.String(), nil)
	assert.Equal(http.StatusNotFound, status, "failed")
}
