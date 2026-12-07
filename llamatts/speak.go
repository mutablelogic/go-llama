package llamatts

import (
	"context"
	"errors"
	"math"
	"slices"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	sys "github.com/mutablelogic/go-llama/sys/llamacpp"
)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

var _ llama.Speaker = (*Model)(nil)

// maxContext is the most positions of a request's context, which keeps its
// memory bounded: a model trained with more, such as Qwen3-TTS, with
// 32768, would need gigabytes for each request. It's minutes of speech.
const maxContext = 4096

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Speak speaks the request's text, in a voice of the model's, or a clone
// of the clip's when it isn't nil, calling the function, when it isn't nil,
// with the audio as it's made. A voice which isn't one of the model's goes
// to its template, when it has one. Returns ErrInvalidArgument when the
// model hasn't the voice, or doesn't clone voices, and ErrModelNotLoaded
// once it's closed. It waits for the model to finish speaking another
// request, unless the context is done first, when it returns its error.
func (m *Model) Speak(ctx context.Context, req llama.SpeakRequest, clip *llama.VoiceClip, fn llama.AudioFn) (result llama.SpeakResult, err error) {
	select {
	case m.sem <- struct{}{}:
		defer func() { <-m.sem }()
	case <-ctx.Done():
		return result, ctx.Err()
	}
	if err := ctx.Err(); err != nil {
		return result, err
	} else if m.speech == nil {
		return result, llama.ErrModelNotLoaded.With(req.Model)
	}
	info := m.speech.Info()

	// The voice: one of the model's, or a clone
	params := sys.DefaultSpeakParams()
	params.Stream = true
	params.Lang = req.Language
	if req.Speed > 0 {
		params.Speed = req.Speed
	}
	if req.Seed != nil {
		params.Seed = *req.Seed
	}
	var voice *sys.Voice
	switch {
	case clip != nil:
		if !info.SpeakerRef {
			return result, llama.ErrInvalidArgument.Withf("model doesn't clone voices: %q", req.Model)
		}
		if voice, err = m.speech.SpeakerFromFile(clip.Path); err != nil {
			return result, err
		}
		params.SpeakerText = clip.Transcript
		if params.Lang == "" {
			params.Lang = clip.Language
		}
	case slices.Contains(info.Voices, req.Voice):
		if voice, err = m.speech.Voice(req.Voice); err != nil {
			return result, err
		}
	case req.Voice != "" && info.Template:
		// A voice which isn't predefined goes to the model's template, such
		// as LFM3-Audio's "male"
		params.Voice = req.Voice
	case req.Voice != "":
		return result, llama.ErrInvalidArgument.Withf("model has no voice %q: it has %q", req.Voice, info.Voices)
	}
	if voice != nil {
		params.Speaker = voice
		defer func() { err = errors.Join(err, voice.Close()) }()
	}

	// A context and sampler for this request, whose context is the model's,
	// rather than llama.cpp's default, which is too short for long speech
	contextParams := sys.DefaultContextParams()
	contextParams.NCtx = contextSize(m.model.NCtxTrain())
	contextParams.Embeddings = true
	lctx, err := sys.NewContext(m.model, contextParams)
	if err != nil {
		return result, err
	}
	defer func() { err = errors.Join(err, lctx.Close()) }()
	// The backbone's sampler gets the seed too, where zero and
	// math.MaxUint32 are random, so a seed of either is another
	samplerParams := sys.SpeechSamplerParams()
	if req.Seed != nil {
		switch samplerParams.Seed = *req.Seed; samplerParams.Seed {
		case 0, math.MaxUint32:
			samplerParams.Seed = math.MaxUint32 - 1
		}
	}
	sampler, err := sys.NewSampler(m.model, samplerParams)
	if err != nil {
		return result, err
	}
	defer func() { err = errors.Join(err, sampler.Close()) }()

	// Speak
	result.Channels = max(info.Channels, 1)
	frames, err := m.speech.Speak(ctx, lctx, sampler, req.Text, params, func(samples []float32, sampleRate int) error {
		result.SampleRate = sampleRate
		result.Samples += uint64(len(samples) / result.Channels)
		if fn != nil {
			return fn(samples, sampleRate, result.Channels)
		}
		return nil
	})
	if err != nil {
		return result, err
	}
	result.Frames = frames
	if result.SampleRate > 0 {
		result.Duration = float64(result.Samples) / float64(result.SampleRate)
	}
	return result, nil
}

// contextSize returns the positions of a request's context: the model's
// trained context, at most maxContext, or maxContext when it isn't known
func contextSize(train int32) uint32 {
	if train <= 0 {
		return maxContext
	}
	return uint32(min(train, maxContext))
}
