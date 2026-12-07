package inference_test

import (
	"bytes"
	"context"
	"os"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	test "github.com/mutablelogic/go-llama/cache/test"
	inference "github.com/mutablelogic/go-llama/inference"
	task "github.com/mutablelogic/go-llama/task"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

// engine is a fake engine whose models speak, when speaks is set, two
// blocks of a hundred samples, calling onSpeak first
type engine struct {
	*test.Engine
	speaks  bool
	onSpeak func(*llama.VoiceClip) error
}

type speaker struct {
	llama.Instance
	engine *engine
}

func (e *engine) Load(ctx context.Context, model *schema.Model, dir string) (llama.Instance, error) {
	instance, err := e.Engine.Load(ctx, model, dir)
	if err != nil || !e.speaks {
		return instance, err
	}
	return speaker{Instance: instance, engine: e}, nil
}

func (s speaker) Speak(_ context.Context, _ llama.SpeakRequest, clip *llama.VoiceClip, fn llama.AudioFn) (llama.SpeakResult, error) {
	if s.engine.onSpeak != nil {
		if err := s.engine.onSpeak(clip); err != nil {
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

// newManager returns a running manager with the engine, and a model of
// it, which runs until the test ends
func newManager(t *testing.T, e *engine) (*inference.Manager, *task.Manager, string) {
	t.Helper()
	m, err := inference.New(test.NewManager(t, cache.WithEngine(e)))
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
	return m, m.Tasks(), model.Path
}

func Test_SpeakTask_001(t *testing.T) {
	// A manager needs a cache, and a request needs a model and text, and a
	// voice or clone, not both
	assert := assert.New(t)
	_, err := inference.New(nil)
	assert.ErrorIs(err, llama.ErrInvalidArgument)
	_, err = inference.New(test.NewManager(t), inference.WithConcurrency(0))
	assert.ErrorIs(err, llama.ErrInvalidArgument, "concurrency")
	m, err := inference.New(test.NewManager(t))
	require.NoError(t, err)
	for _, req := range []llama.SpeakRequest{
		{Text: "hello"},
		{Model: "org/repo/model", Text: " "},
		{Model: "org/repo/model", Text: "hello", Speed: -1},
		{Model: "org/repo/model", Text: "hello", Voice: "a", Clone: "b"},
	} {
		_, err := m.SpeakTask(req, nil)
		assert.ErrorIs(err, llama.ErrInvalidArgument, req)
	}
	task, err := m.SpeakTask(llama.SpeakRequest{Model: "org/repo/model", Text: "hello"}, nil)
	require.NoError(t, err)
	assert.Equal(llama.TaskSpeak, task.Kind())
}

func Test_SpeakTask_002(t *testing.T) {
	// A model which speaks speaks, with the audio as it's made, its
	// progress, and result
	assert := assert.New(t)
	e := &engine{Engine: &test.Engine{Kind: schema.EngineLlamaCpp}, speaks: true}
	m, tasks, path := newManager(t, e)
	var samples int
	speak, err := m.SpeakTask(llama.SpeakRequest{Model: path, Text: "hello"}, func(pcm []float32, _, _ int) error {
		samples += len(pcm)
		return nil
	})
	require.NoError(t, err)
	done, err := tasks.Do(context.Background(), speak)
	require.NoError(t, err)
	assert.Equal(200, samples)
	if assert.NotNil(done.Progress) {
		assert.Equal(uint64(200), done.Progress.Current)
	}
	assert.Equal(llama.SpeakResult{SampleRate: 1000, Channels: 1, Samples: 200, Duration: 0.2}, done.Result)
}

func Test_SpeakTask_003(t *testing.T) {
	// A clone's clip is the voice's, which isn't deleted while it's in use,
	// and a voice or model which isn't there, or a model which doesn't
	// speak, isn't used
	assert := assert.New(t)
	e := &engine{Engine: &test.Engine{Kind: schema.EngineLlamaCpp}, speaks: true}
	m, tasks, path := newManager(t, e)
	data, err := os.ReadFile(test.Testdata("jfk.wav"))
	require.NoError(t, err)
	_, err = m.CreateVoice(context.Background(), "jfk", schema.VoiceMeta{Transcript: "ask not"}, bytes.NewReader(data))
	require.NoError(t, err)
	do := func(req llama.SpeakRequest) error {
		req.Text = "hello"
		speak, err := m.SpeakTask(req, nil)
		require.NoError(t, err)
		_, err = tasks.Do(context.Background(), speak)
		return err
	}

	var clip *llama.VoiceClip
	e.onSpeak = func(c *llama.VoiceClip) error {
		clip = c
		_, err := m.DeleteVoice(context.Background(), "jfk")
		assert.ErrorIs(err, llama.ErrConflict, "in use")
		return nil
	}
	require.NoError(t, do(llama.SpeakRequest{Model: path, Clone: "jfk"}))
	if assert.NotNil(clip) {
		assert.Equal("jfk", clip.Name)
		assert.Equal("ask not", clip.Transcript)
	}

	e.onSpeak = nil
	assert.ErrorIs(do(llama.SpeakRequest{Model: path, Clone: "nobody"}), llama.ErrNotFound)
	assert.ErrorIs(do(llama.SpeakRequest{Model: "org/repo/missing"}), llama.ErrNotFound)
	assert.Equal(1, e.Loads(), "only the model which is there is loaded")

	e2 := &engine{Engine: &test.Engine{Kind: schema.EngineLlamaCpp}}
	m, tasks, path = newManager(t, e2)
	speak, err := m.SpeakTask(llama.SpeakRequest{Model: path, Text: "hello"}, nil)
	require.NoError(t, err)
	_, err = tasks.Do(context.Background(), speak)
	assert.ErrorIs(err, llama.ErrInvalidArgument, "doesn't speak")
}
