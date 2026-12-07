package llamatts_test

import (
	"context"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	llamatts "github.com/mutablelogic/go-llama/llamatts"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

// testModel is a text to speech model, downloaded once
type testModel struct {
	repo, path, model, mmproj string
}

var (
	tinyVoca = testModel{"https://huggingface.co/ggml-org/tiny-voca-GGUF/resolve/main/", "ggml-org/tiny-voca-GGUF/tiny-voca-F32", "tiny-voca-F32.gguf", "mmproj-tiny-voca-F32.gguf"}
	soprano  = testModel{"https://huggingface.co/ggml-org/Soprano-1.1-80M-GGUF/resolve/main/", "ggml-org/Soprano-1.1-80M-GGUF/Soprano-1.1-80M-Q8_0", "Soprano-1.1-80M-Q8_0.gguf", "mmproj-Soprano-1.1-80M-F16.gguf"}
)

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

// newContext returns a task context with the model, which is downloaded
// once to the user's cache directory, or skips the test with -short
func newContext(t *testing.T, m testModel) *taskContext {
	t.Helper()
	engine, err := llamatts.New()
	require.NoError(t, err)
	model := &schema.Model{Path: m.path, Engine: schema.EngineLlamaTTS, Files: []schema.ModelFile{
		{Name: m.model, Type: schema.FileModel},
		{Name: m.mmproj, Type: schema.FileMMProj},
	}}
	var dir string
	for _, file := range model.Files {
		dir = filepath.Dir(cachedModel(t, m.repo, file.Name))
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
	ctx := newContext(t, tinyVoca)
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
	// A model which doesn't clone voices refuses a clone, a voice which
	// isn't the model's goes to its template, when it has one, or is
	// refused, and a model which isn't a text to speech model isn't used
	assert := assert.New(t)
	ctx := newContext(t, tinyVoca)
	run := func(ctx *taskContext, req llama.SpeakRequest) error {
		req.Model, req.Text = ctx.model.Path, "Hello"
		task, err := ctx.engine.SpeakTask(req, nil)
		require.NoError(t, err)
		return task.Run(ctx)
	}
	assert.ErrorIs(run(ctx, llama.SpeakRequest{Clone: "jfk"}), llama.ErrInvalidArgument)
	assert.NoError(run(ctx, llama.SpeakRequest{Voice: "F2"}), "predefined")
	assert.NoError(run(ctx, llama.SpeakRequest{Voice: "nobody"}), "to the template")
	assert.ErrorIs(run(newContext(t, soprano), llama.SpeakRequest{Voice: "nobody"}), llama.ErrInvalidArgument, "no template")

	task, err := ctx.engine.SpeakTask(llama.SpeakRequest{Model: "org/repo/other", Text: "Hello"}, nil)
	require.NoError(t, err)
	assert.ErrorIs(task.Run(ctx), llama.ErrNotFound)
}

func Test_SpeakTask_004(t *testing.T) {
	// The audio function's error stops the task, and a cancelled context
	// stops it
	assert := assert.New(t)
	ctx := newContext(t, tinyVoca)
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
	// A temporary file of its own, as other packages' tests may download
	// the same model at the same time
	w, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".*.tmp")
	require.NoError(t, err)
	if _, err := io.Copy(w, resp.Body); err != nil {
		w.Close()
		os.Remove(w.Name())
		t.Skip(err)
	}
	require.NoError(t, w.Close())
	require.NoError(t, os.Rename(w.Name(), path))
	return path
}

func Test_SpeakTask_005(t *testing.T) {
	// The same seed speaks the same audio, of a model which samples its
	// backbone, whose sampler is seeded from the time, in seconds, when it
	// isn't seeded
	assert := assert.New(t)
	ctx := newContext(t, soprano)
	speak := func(seed uint32) []float32 {
		var samples []float32
		task, err := ctx.engine.SpeakTask(llama.SpeakRequest{Model: ctx.model.Path, Text: "Hello, world", Seed: &seed}, func(pcm []float32, _, _ int) error {
			samples = append(samples, pcm...)
			return nil
		})
		require.NoError(t, err)
		require.NoError(t, task.Run(ctx))
		return samples
	}
	for _, seed := range []uint32{0, 42} {
		first := speak(seed)
		time.Sleep(1100 * time.Millisecond)
		assert.Equal(first, speak(seed), "seed %d", seed)
	}
}
