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

	// jfk is a voice to clone
	jfk = &llama.VoiceClip{Name: "jfk", Path: "../testdata/jfk.wav", Transcript: "ask not what your country can do for you"}
)

// load returns the model, loaded with the engine, which is downloaded once
// to the user's cache directory, and closed when the test ends, or skips
// the test with -short
func load(t *testing.T, m testModel) *llamatts.Model {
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
	instance, err := engine.Load(context.Background(), model, dir)
	require.NoError(t, err)
	t.Cleanup(func() { instance.Close() })
	speaker, ok := instance.(*llamatts.Model)
	require.True(t, ok)
	return speaker
}

func Test_Speak_001(t *testing.T) {
	// The text is spoken, with the audio as it's made, and the result
	assert := assert.New(t)
	model := load(t, tinyVoca)
	var samples, rate int
	result, err := model.Speak(context.Background(), llama.SpeakRequest{Model: tinyVoca.path, Text: "Hello, world"}, nil, func(pcm []float32, sampleRate, channels int) error {
		samples += len(pcm) / channels
		rate = sampleRate
		return nil
	})
	require.NoError(t, err)
	assert.Greater(result.SampleRate, 0)
	assert.Equal(rate, result.SampleRate)
	assert.Equal(uint64(samples), result.Samples)
	assert.Greater(result.Duration, 0.2)
	t.Log(result)
}

func Test_Speak_002(t *testing.T) {
	// A model which doesn't clone voices refuses a clone, and a voice which
	// isn't the model's goes to its template, when it has one, or is
	// refused
	assert := assert.New(t)
	speak := func(model *llamatts.Model, req llama.SpeakRequest, clip *llama.VoiceClip) error {
		req.Text = "Hello"
		_, err := model.Speak(context.Background(), req, clip, nil)
		return err
	}
	model := load(t, tinyVoca)
	assert.ErrorIs(speak(model, llama.SpeakRequest{}, jfk), llama.ErrInvalidArgument)
	assert.NoError(speak(model, llama.SpeakRequest{Voice: "F2"}, nil), "predefined")
	assert.NoError(speak(model, llama.SpeakRequest{Voice: "nobody"}, nil), "to the template")
	assert.ErrorIs(speak(load(t, soprano), llama.SpeakRequest{Voice: "nobody"}, nil), llama.ErrInvalidArgument, "no template")
}

func Test_Speak_003(t *testing.T) {
	// The audio function's error stops it, and a cancelled context stops it,
	// or its wait while it speaks another request
	assert := assert.New(t)
	model := load(t, tinyVoca)
	errStop := llama.ErrConflict.With("stop")
	req := llama.SpeakRequest{Model: tinyVoca.path, Text: "Hello, world"}
	_, err := model.Speak(context.Background(), req, nil, func([]float32, int, int) error {
		return errStop
	})
	assert.ErrorIs(err, llama.ErrConflict)

	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = model.Speak(cancelled, req, nil, nil)
	assert.ErrorIs(err, context.Canceled)

	// While it speaks another request, the wait is cancelled with the
	// context
	release := model.Hold()
	defer release()
	ctx, cancel := context.WithCancel(context.Background())
	result := make(chan error)
	go func() {
		_, err := model.Speak(ctx, req, nil, nil)
		result <- err
	}()
	cancel()
	select {
	case err := <-result:
		assert.ErrorIs(err, context.Canceled)
	case <-time.After(5 * time.Second):
		t.Fatal("the wait wasn't cancelled")
	}
}

func Test_Speak_004(t *testing.T) {
	// The same seed speaks the same audio, of a model which samples its
	// backbone, whose sampler is seeded from the time, in seconds, when it
	// isn't seeded
	assert := assert.New(t)
	model := load(t, soprano)
	speak := func(seed uint32) []float32 {
		var samples []float32
		_, err := model.Speak(context.Background(), llama.SpeakRequest{Model: soprano.path, Text: "Hello, world", Seed: &seed}, nil, func(pcm []float32, _, _ int) error {
			samples = append(samples, pcm...)
			return nil
		})
		require.NoError(t, err)
		return samples
	}
	for _, seed := range []uint32{0, 42} {
		first := speak(seed)
		time.Sleep(1100 * time.Millisecond)
		assert.Equal(first, speak(seed), "seed %d", seed)
	}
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

func Test_ContextSize_001(t *testing.T) {
	// A request's context is the model's, at most 4096 positions
	assert := assert.New(t)
	assert.Equal(uint32(512), llamatts.ContextSize(512))
	assert.Equal(uint32(1024), llamatts.ContextSize(1024))
	assert.Equal(uint32(4096), llamatts.ContextSize(32768))
	assert.Equal(uint32(4096), llamatts.ContextSize(0), "not known")
}
