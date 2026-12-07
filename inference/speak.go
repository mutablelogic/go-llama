package inference

import (
	"strings"

	// Packages
	llama "github.com/mutablelogic/go-llama"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// speakTask speaks a request's text
type speakTask struct {
	manager *Manager
	req     llama.SpeakRequest
	fn      llama.AudioFn
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// SpeakTask returns a task which speaks the request's text with its model,
// in the model's voice, or a clone of the request's, calling the function,
// when it isn't nil, with the audio as it's made, whose progress is the
// samples made so far, and whose result is a SpeakResult. Returns
// ErrInvalidArgument when there's no model or text, a negative speed, or
// both a voice and a clone.
func (m *Manager) SpeakTask(req llama.SpeakRequest, fn llama.AudioFn) (llama.Task, error) {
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
	return &speakTask{manager: m, req: req, fn: fn}, nil
}

// Kind returns the kind of the task
func (*speakTask) Kind() string {
	return llama.TaskSpeak
}

// Delete does nothing, as the task keeps nothing once it's finished
func (*speakTask) Delete() error {
	return nil
}

// Run speaks the text with the model, which it keeps loaded, and the voice
// to clone, which it keeps, while it speaks. Returns ErrNotFound when
// there's no model or voice, and ErrInvalidArgument when the model doesn't
// speak.
func (t *speakTask) Run(ctx llama.TaskContext) error {
	if t.req.Clone == "" {
		return t.speak(ctx, nil)
	}
	return t.manager.WithVoice(ctx, t.req.Clone, func(clip llama.VoiceClip) error {
		return t.speak(ctx, &clip)
	})
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// speak speaks the text with the model, when it's a speaker, in a clone of
// the clip when it isn't nil
func (t *speakTask) speak(ctx llama.TaskContext, clip *llama.VoiceClip) error {
	return t.manager.WithModel(ctx, t.req.Model, func(instance llama.Instance) error {
		speaker, ok := instance.(llama.Speaker)
		if !ok {
			return llama.ErrInvalidArgument.Withf("model doesn't speak: %q", t.req.Model)
		}
		var samples uint64
		result, err := speaker.Speak(ctx, t.req, clip, func(pcm []float32, sampleRate, channels int) error {
			samples += uint64(len(pcm) / max(channels, 1))
			ctx.Progress(samples, 0)
			if t.fn != nil {
				return t.fn(pcm, sampleRate, channels)
			}
			return nil
		})
		if err != nil {
			return err
		}
		ctx.Result(result)
		return nil
	})
}
