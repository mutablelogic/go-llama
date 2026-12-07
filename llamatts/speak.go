package llamatts

import (
	"errors"
	"math"
	"slices"
	"strings"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	sys "github.com/mutablelogic/go-llama/sys/llamacpp"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// speakTask speaks a request's text
type speakTask struct {
	req llama.SpeakRequest
	fn  llama.AudioFn
}

var _ llama.Speaker = (*Engine)(nil)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// SpeakTask returns a task which speaks the request's text with its model,
// in the model's voice, or a clone of the request's, calling the function,
// when it isn't nil, with the audio as it's made. Returns
// ErrInvalidArgument when there's no model or text, a negative speed, or
// both a voice and a clone.
func (e *Engine) SpeakTask(req llama.SpeakRequest, fn llama.AudioFn) (llama.Task, error) {
	req.Model, req.Text = strings.TrimSpace(req.Model), strings.TrimSpace(req.Text)
	switch {
	case req.Model == "":
		return nil, llama.ErrInvalidArgument.With("no model")
	case req.Text == "":
		return nil, llama.ErrInvalidArgument.With("no text to speak")
	case req.Speed < 0:
		return nil, llama.ErrInvalidArgument.Withf("negative speed: %v", req.Speed)
	case req.Voice != "" && req.Clone != "":
		return nil, llama.ErrInvalidArgument.With("a voice of the model's, or a clone, not both")
	}
	return &speakTask{req: req, fn: fn}, nil
}

// Kind returns the kind of the task
func (*speakTask) Kind() string {
	return llama.TaskSpeak
}

// Run speaks the text with the model, which it keeps loaded, and the voice
// to clone, which it keeps, while it speaks
func (t *speakTask) Run(ctx llama.TaskContext) error {
	return ctx.WithModel(t.req.Model, func(instance llama.Instance) error {
		model, ok := instance.(*Model)
		if !ok {
			return llama.ErrInvalidArgument.Withf("not a text to speech model: %q", t.req.Model)
		} else if t.req.Clone == "" {
			return t.speak(ctx, model, nil)
		}
		return ctx.WithVoice(t.req.Clone, func(clip llama.VoiceClip) error {
			return t.speak(ctx, model, &clip)
		})
	})
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// speak speaks the text, in a voice of the model's, or a clone of the clip
func (t *speakTask) speak(ctx llama.TaskContext, m *Model, clip *llama.VoiceClip) (err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.speech == nil {
		return llama.ErrModelNotLoaded.With(t.req.Model)
	}
	info := m.speech.Info()

	// The voice: one of the model's, or a clone
	params := sys.DefaultSpeakParams()
	params.Stream = true
	params.Lang = t.req.Language
	if t.req.Speed > 0 {
		params.Speed = t.req.Speed
	}
	if t.req.Seed != nil {
		params.Seed = *t.req.Seed
	}
	var voice *sys.Voice
	switch {
	case clip != nil:
		if !info.SpeakerRef {
			return llama.ErrInvalidArgument.Withf("model doesn't clone voices: %q", t.req.Model)
		}
		if voice, err = m.speech.SpeakerFromFile(clip.Path); err != nil {
			return err
		}
		params.SpeakerText = clip.Transcript
		if params.Lang == "" {
			params.Lang = clip.Language
		}
	case slices.Contains(info.Voices, t.req.Voice):
		if voice, err = m.speech.Voice(t.req.Voice); err != nil {
			return err
		}
	case t.req.Voice != "" && info.Template:
		// A voice which isn't predefined goes to the model's template, such
		// as LFM3-Audio's "male"
		params.Voice = t.req.Voice
	case t.req.Voice != "":
		return llama.ErrInvalidArgument.Withf("model has no voice %q: it has %q", t.req.Voice, info.Voices)
	}
	if voice != nil {
		params.Speaker = voice
		defer func() { err = errors.Join(err, voice.Close()) }()
	}

	// A context and sampler for this request
	contextParams := sys.DefaultContextParams()
	contextParams.Embeddings = true
	lctx, err := sys.NewContext(m.model, contextParams)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, lctx.Close()) }()
	// The backbone's sampler gets the seed too, where zero and
	// math.MaxUint32 are random, so a seed of either is another
	samplerParams := sys.SpeechSamplerParams()
	if t.req.Seed != nil {
		switch samplerParams.Seed = *t.req.Seed; samplerParams.Seed {
		case 0, math.MaxUint32:
			samplerParams.Seed = math.MaxUint32 - 1
		}
	}
	sampler, err := sys.NewSampler(m.model, samplerParams)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, sampler.Close()) }()

	// Speak, with the progress as the samples made so far
	channels := max(info.Channels, 1)
	result := llama.SpeakResult{Channels: channels}
	frames, err := m.speech.Speak(ctx, lctx, sampler, t.req.Text, params, func(samples []float32, sampleRate int) error {
		result.SampleRate = sampleRate
		result.Samples += uint64(len(samples) / channels)
		ctx.Progress(result.Samples, 0)
		if t.fn != nil {
			return t.fn(samples, sampleRate, channels)
		}
		return nil
	})
	if err != nil {
		return err
	}
	result.Frames = frames
	if result.SampleRate > 0 {
		result.Duration = float64(result.Samples) / float64(result.SampleRate)
	}
	ctx.Result(result)
	return nil
}
