package llamatts_test

import (
	"context"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	llamatts "github.com/mutablelogic/go-llama/llamatts"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

const tinyVoca = "https://huggingface.co/ggml-org/tiny-voca-GGUF/resolve/main/"

// taskContext runs a task with the model, which it loads with the engine,
// and the voice, which is a test clip, and keeps its progress and result
type taskContext struct {
	context.Context
	engine   *llamatts.Engine
	model    *schema.Model
	dir      string
	progress uint64
	result   any
}

func (c *taskContext) Progress(current, _ uint64) { c.progress = current }
func (c *taskContext) Result(result any)          { c.result = result }

func (c *taskContext) WithModel(path string, fn func(llama.Instance) error) error {
	if path != c.model.Path {
		return llama.ErrNotFound.With(path)
	}
	instance, err := c.engine.Load(c, c.model, c.dir)
	if err != nil {
		return err
	}
	defer instance.Close()
	return fn(instance)
}

func (c *taskContext) WithVoice(name string, fn func(llama.VoiceClip) error) error {
	return fn(llama.VoiceClip{Name: name, Path: "../testdata/jfk.wav", Transcript: "ask not what your country can do for you"})
}

// newContext returns a task context with tiny-voca, which is downloaded
// once to the user's cache directory, or skips the test with -short
func newContext(t *testing.T) *taskContext {
	t.Helper()
	engine, err := llamatts.New()
	require.NoError(t, err)
	model := &schema.Model{Path: "ggml-org/tiny-voca-GGUF/tiny-voca-F32", Engine: schema.EngineLlamaTTS, Files: []schema.ModelFile{
		{Name: "tiny-voca-F32.gguf", Type: schema.FileModel},
		{Name: "mmproj-tiny-voca-F32.gguf", Type: schema.FileMMProj},
	}}
	var dir string
	for _, file := range model.Files {
		dir = filepath.Dir(cachedModel(t, tinyVoca, file.Name))
	}
	return &taskContext{Context: context.Background(), engine: engine, model: model, dir: dir}
}

func Test_SpeakTask_001(t *testing.T) {
	// A request needs a model and text, and a voice or clone, not both
	assert := assert.New(t)
	engine, err := llamatts.New()
	require.NoError(t, err)
	for _, req := range []llama.SpeakRequest{
		{Text: "hello"},
		{Model: "org/repo/model", Text: " "},
		{Model: "org/repo/model", Text: "hello", Speed: -1},
		{Model: "org/repo/model", Text: "hello", Voice: "a", Clone: "b"},
	} {
		_, err := engine.SpeakTask(req, nil)
		assert.ErrorIs(err, llama.ErrInvalidArgument, req)
	}
	task, err := engine.SpeakTask(llama.SpeakRequest{Model: "org/repo/model", Text: "hello"}, nil)
	require.NoError(t, err)
	assert.Equal(llama.TaskSpeak, task.Kind())
}

func Test_SpeakTask_002(t *testing.T) {
	// The text is spoken, with the audio as it's made, and the result
	assert := assert.New(t)
	ctx := newContext(t)
	var samples int
	var rate int
	task, err := ctx.engine.SpeakTask(llama.SpeakRequest{Model: ctx.model.Path, Text: "Hello, world"}, func(pcm []float32, sampleRate, channels int) error {
		samples += len(pcm) / channels
		rate = sampleRate
		return nil
	})
	require.NoError(t, err)
	require.NoError(t, task.Run(ctx))

	result, ok := ctx.result.(llama.SpeakResult)
	require.True(t, ok, ctx.result)
	assert.Greater(result.SampleRate, 0)
	assert.Equal(rate, result.SampleRate)
	assert.Equal(uint64(samples), result.Samples)
	assert.Equal(result.Samples, ctx.progress)
	assert.Greater(result.Duration, 0.2)
	t.Log(result)
}

func Test_SpeakTask_003(t *testing.T) {
	// A model which doesn't clone voices refuses a clone, and a voice it
	// hasn't, and a model which isn't a text to speech model isn't used
	assert := assert.New(t)
	ctx := newContext(t)
	for _, req := range []llama.SpeakRequest{
		{Model: ctx.model.Path, Text: "Hello", Clone: "jfk"},
		{Model: ctx.model.Path, Text: "Hello", Voice: "nobody"},
	} {
		task, err := ctx.engine.SpeakTask(req, nil)
		require.NoError(t, err)
		assert.ErrorIs(task.Run(ctx), llama.ErrInvalidArgument, req)
	}
	task, err := ctx.engine.SpeakTask(llama.SpeakRequest{Model: "org/repo/other", Text: "Hello"}, nil)
	require.NoError(t, err)
	assert.ErrorIs(task.Run(ctx), llama.ErrNotFound)
}

func Test_SpeakTask_004(t *testing.T) {
	// The audio function's error stops the task, and a cancelled context
	// stops it
	assert := assert.New(t)
	ctx := newContext(t)
	errStop := llama.ErrConflict.With("stop")
	task, err := ctx.engine.SpeakTask(llama.SpeakRequest{Model: ctx.model.Path, Text: "Hello, world"}, func([]float32, int, int) error {
		return errStop
	})
	require.NoError(t, err)
	assert.ErrorIs(task.Run(ctx), llama.ErrConflict)

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	ctx.Context = cancelled
	task, err = ctx.engine.SpeakTask(llama.SpeakRequest{Model: ctx.model.Path, Text: "Hello, world"}, nil)
	require.NoError(t, err)
	assert.Error(task.Run(ctx))
}

// cachedModel downloads a model once to the user cache directory, as
// sys/llamacpp's tests do. Skipped with -short.
func cachedModel(t *testing.T, repo, name string) string {
	t.Helper()
	if testing.Short() {
		t.Skip("skipping model download in short mode")
	}
	dir, err := os.UserCacheDir()
	if err != nil {
		t.Skip(err)
	}
	path := filepath.Join(dir, "go-llama", "models", name)
	if _, err := os.Stat(path); err == nil {
		return path
	}
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
	t.Log("downloading", name)
	resp, err := http.Get(repo + name)
	if err != nil {
		t.Skip(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Skip("download: ", resp.Status)
	}
	tmp := path + ".tmp"
	w, err := os.Create(tmp)
	require.NoError(t, err)
	if _, err := io.Copy(w, resp.Body); err != nil {
		w.Close()
		os.Remove(tmp)
		t.Skip(err)
	}
	require.NoError(t, w.Close())
	require.NoError(t, os.Rename(tmp, path))
	return path
}
