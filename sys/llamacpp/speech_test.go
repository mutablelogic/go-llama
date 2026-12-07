package llamacpp_test

import (
	"context"
	"errors"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	// Packages
	llamacpp "github.com/mutablelogic/go-llama/sys/llamacpp"
	parakeet "github.com/mutablelogic/go-llama/sys/parakeet"
	assert "github.com/stretchr/testify/assert"
)

const (
	speechRepo   = "https://huggingface.co/ggml-org/Soprano-1.1-80M-GGUF/resolve/main/"
	speechModel  = "Soprano-1.1-80M-Q8_0.gguf"       // approx 85MB
	speechMMProj = "mmproj-Soprano-1.1-80M-F16.gguf" // approx 61MB
	speechText   = "The quick brown fox jumps over the lazy dog."

	// A few sentences
	speechLongText = "The quick brown fox jumps over the lazy dog. " +
		"A journey of a thousand miles begins with a single step. " +
		"All that glitters is not gold, and not all those who wander are lost."

	// Downloaded by the parakeet tests, used to check what was said
	parakeetModel = "ggml-parakeet-tdt-0.6b-v3-q4_0.bin"
)

func TestSpeech(t *testing.T) {
	speech, model := loadSpeech(t)

	t.Run("Info", func(t *testing.T) {
		info := speech.Info()
		t.Logf("%+v", info)
		assert.Equal(t, "soprano", info.Type)
		assert.Greater(t, info.SampleRate, 0)
		assert.Equal(t, 1, info.Channels)
	})

	t.Run("Speak", func(t *testing.T) {
		assert := assert.New(t)
		lctx, sampler := speechContext(t, model)

		var samples []float32
		var rate, calls int
		frames, err := speech.Speak(context.Background(), lctx, sampler, speechText, llamacpp.DefaultSpeakParams(), func(pcm []float32, sampleRate int) error {
			samples = append(samples, pcm...)
			rate = sampleRate
			calls++
			return nil
		})
		if !assert.NoError(err) {
			t.FailNow()
		}
		assert.Equal(1, calls)
		assert.Equal(speech.Info().SampleRate, rate)
		checkSpeech(t, speechText, samples, rate, frames)
	})

	t.Run("Stream", func(t *testing.T) {
		assert := assert.New(t)
		lctx, sampler := speechContext(t, model)

		var samples []float32
		var rate, calls int
		params := llamacpp.DefaultSpeakParams()
		params.Stream = true
		frames, err := speech.Speak(context.Background(), lctx, sampler, speechLongText, params, func(pcm []float32, sampleRate int) error {
			samples = append(samples, pcm...)
			rate = sampleRate
			calls++
			return nil
		})
		if !assert.NoError(err) {
			t.FailNow()
		}
		// Soprano's decoder needs the whole utterance, so it streams in one chunk
		t.Log(calls, "chunks")
		assert.GreaterOrEqual(calls, 1)
		checkSpeech(t, speechLongText, samples, rate, frames)
	})

	t.Run("Stop", func(t *testing.T) {
		lctx, sampler := speechContext(t, model)
		params := llamacpp.DefaultSpeakParams()
		params.Stream = true
		errStop := errors.New("stop")
		_, err := speech.Speak(context.Background(), lctx, sampler, speechText, params, func([]float32, int) error {
			return errStop
		})
		assert.ErrorIs(t, err, errStop)
	})

	t.Run("Cancel", func(t *testing.T) {
		lctx, sampler := speechContext(t, model)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		_, err := speech.Speak(ctx, lctx, sampler, speechText, llamacpp.DefaultSpeakParams(), func([]float32, int) error {
			return nil
		})
		assert.ErrorIs(t, err, context.Canceled)
	})

	t.Run("CancelStream", func(t *testing.T) {
		// Cancelled before the prompt: nothing is generated, though Soprano
		// gives no audio until the end of a stream
		lctx, sampler := speechContext(t, model)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		params := llamacpp.DefaultSpeakParams()
		params.Stream = true
		frames, err := speech.Speak(ctx, lctx, sampler, speechLongText, params, func([]float32, int) error {
			return nil
		})
		assert.ErrorIs(t, err, context.Canceled)
		assert.Zero(t, frames)
	})

	t.Run("Unsupported", func(t *testing.T) {
		lctx, sampler := speechContext(t, model)
		params := llamacpp.DefaultSpeakParams()
		params.Speed = 1.5 // Soprano has no speed control
		_, err := speech.Speak(context.Background(), lctx, sampler, speechText, params, func([]float32, int) error { return nil })
		assert.Error(t, err)
		t.Log(err)
	})

	t.Run("NoVoices", func(t *testing.T) {
		_, err := speech.Voice("nobody")
		assert.Error(t, err)
	})
}

func TestSpeechNotAudio(t *testing.T) {
	model, err := llamacpp.LoadModel(testModel, llamacpp.DefaultModelParams())
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	_, err = llamacpp.NewSpeech(model, "/nonexistent.gguf", llamacpp.DefaultSpeechParams())
	assert.Error(t, err)
}

///////////////////////////////////////////////////////////////////////////////
// HELPERS

func loadSpeech(t *testing.T) (*llamacpp.Speech, *llamacpp.Model) {
	t.Helper()
	modelPath := cachedModel(t, speechRepo, speechModel)
	mmprojPath := cachedModel(t, speechRepo, speechMMProj)

	model, err := llamacpp.LoadModel(modelPath, llamacpp.DefaultModelParams())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { model.Close() })

	speech, err := llamacpp.NewSpeech(model, mmprojPath, llamacpp.DefaultSpeechParams())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { speech.Close() })
	return speech, model
}

func speechContext(t *testing.T, model *llamacpp.Model) (*llamacpp.Context, *llamacpp.Sampler) {
	t.Helper()
	params := llamacpp.DefaultContextParams()
	params.Embeddings = true
	lctx, err := llamacpp.NewContext(model, params)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { lctx.Close() })
	sampler, err := llamacpp.NewSampler(model, llamacpp.SpeechSamplerParams())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { sampler.Close() })
	return lctx, sampler
}

// checkSpeech checks the audio is a plausible length and not silent, and if
// the parakeet model is cached, that it says the text
func checkSpeech(t *testing.T, want string, samples []float32, rate, frames int) {
	t.Helper()
	assert := assert.New(t)
	if !assert.Greater(rate, 0) || !assert.NotEmpty(samples) {
		return
	}
	seconds := float64(len(samples)) / float64(rate)
	var sum float64
	for _, s := range samples {
		sum += float64(s) * float64(s)
	}
	rms := math.Sqrt(sum / float64(len(samples)))
	t.Logf("%d frames, %.2fs at %d Hz, rms %.3f", frames, seconds, rate, rms)
	assert.Greater(frames, 0)
	words := float64(len(strings.Fields(want)))
	assert.Greater(seconds, words*0.15)
	assert.Less(seconds, words*0.8)
	assert.Greater(rms, 0.01)

	// Transcribe it back
	dir, _ := os.UserCacheDir()
	path := filepath.Join(dir, "go-llama", "models", parakeetModel)
	if _, err := os.Stat(path); err != nil {
		t.Log("not transcribing: run the parakeet tests to download", parakeetModel)
		return
	}
	pctx := parakeet.Parakeet_init_from_file_with_params(path, parakeet.DefaultContextParams())
	if !assert.NotNil(pctx) {
		return
	}
	defer parakeet.Parakeet_free(pctx)
	if !assert.NoError(parakeet.Parakeet_full(pctx, parakeet.DefaultFullParams(), resample(samples, rate, parakeet.SampleRate))) {
		return
	}
	var text strings.Builder
	for i := 0; i < pctx.NumSegments(); i++ {
		text.WriteString(pctx.SegmentText(i))
	}
	t.Log("heard:", text.String())
	assert.Equal(normalise(want), normalise(text.String()))
}

// resample by linear interpolation, which is enough for transcription
func resample(in []float32, from, to int) []float32 {
	if from == to {
		return in
	}
	n := int(int64(len(in)) * int64(to) / int64(from))
	out := make([]float32, n)
	for i := range out {
		pos := float64(i) * float64(from) / float64(to)
		j := int(pos)
		if j+1 >= len(in) {
			out[i] = in[len(in)-1]
			continue
		}
		f := float32(pos - float64(j))
		out[i] = in[j]*(1-f) + in[j+1]*f
	}
	return out
}

func normalise(s string) string {
	return strings.Join(strings.FieldsFunc(strings.ToLower(s), func(r rune) bool {
		return !(r >= 'a' && r <= 'z')
	}), " ")
}

// cachedModel downloads a model once to the user cache directory. Skipped
// with -short.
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
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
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
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.Copy(w, resp.Body); err != nil {
		w.Close()
		os.Remove(tmp)
		t.Skip(err)
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(tmp, path); err != nil {
		t.Fatal(err)
	}
	return path
}
