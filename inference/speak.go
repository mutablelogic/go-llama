package inference

import (
	"errors"
	"io/fs"
	"os"
	"strings"
	"uuid"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/task/schema"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// speakTask speaks a request's text, to the function, or to a file
type speakTask struct {
	manager *Manager
	req     llama.SpeakRequest
	fn      llama.AudioFn
	file    bool   // the audio goes to a file
	path    string // the file, once it's written
}

// audioResult is the result of a task which spoke to a file, whose path
// isn't shown
type audioResult struct {
	llama.SpeakResult
	Path string `json:"-"`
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

// SpeakFileTask returns a task like SpeakTask's, which writes the audio to
// a WAV file in the manager's directory, which Audio returns once it's
// done, and which is deleted with the task
func (m *Manager) SpeakFileTask(req llama.SpeakRequest) (llama.Task, error) {
	task, err := m.SpeakTask(req, nil)
	if err != nil {
		return nil, err
	}
	task.(*speakTask).file = true
	return task, nil
}

// Audio returns the path of the WAV file of a task which spoke to a file,
// and is done. Returns ErrNotFound when there's no task, or it has no
// audio, such as when it failed, or was cancelled, and ErrConflict when it
// hasn't finished.
func (m *Manager) Audio(id uuid.UUID) (string, error) {
	task, err := m.tasks.Get(id)
	if err != nil {
		return "", err
	} else if !task.State.Finished() {
		return "", llama.ErrConflict.Withf("task %v is %v", id, task.State)
	} else if result, ok := task.Result.(audioResult); !ok || task.State != schema.StateDone {
		return "", llama.ErrNotFound.Withf("task %v has no audio", id)
	} else {
		return result.Path, nil
	}
}

// Kind returns the kind of the task
func (*speakTask) Kind() string {
	return llama.TaskSpeak
}

// Delete deletes the task's file, when it has one
func (t *speakTask) Delete() error {
	if t.path == "" {
		return nil
	} else if err := os.Remove(t.path); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	t.path = ""
	return nil
}

// Run speaks the text with the model, which it keeps loaded, and the voice
// to clone, which it keeps, while it speaks. Returns ErrNotFound when
// there's no model or voice, and ErrInvalidArgument when the model doesn't
// speak.
func (t *speakTask) Run(ctx llama.TaskContext) (err error) {
	if !t.file {
		result, err := t.run(ctx, t.fn)
		if err == nil {
			ctx.Result(result)
		}
		return err
	}

	// Speak to a file, which is closed and removed unless it's written,
	// such as when it fails, or the speaker panics
	if err := os.MkdirAll(t.manager.dir, 0o755); err != nil {
		return err
	}
	f, err := os.CreateTemp(t.manager.dir, "speak-*.wav")
	if err != nil {
		return err
	}
	written := false
	defer func() {
		if !written {
			f.Close()
			err = errors.Join(err, os.Remove(f.Name()))
		}
	}()
	wav := newWAVWriter(f)
	result, err := t.run(ctx, wav.Write)
	if err == nil {
		err = wav.Close()
	}
	if err != nil {
		return err
	} else if err := f.Close(); err != nil {
		return err
	}
	written, t.path = true, f.Name()
	ctx.Result(audioResult{SpeakResult: result, Path: t.path})
	return nil
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// run speaks, in the clone's voice, when there is one, calling the
// function, when it isn't nil, with the audio
func (t *speakTask) run(ctx llama.TaskContext, fn llama.AudioFn) (result llama.SpeakResult, err error) {
	if t.req.Clone == "" {
		return result, t.speak(ctx, nil, fn, &result)
	}
	return result, t.manager.WithVoice(ctx, t.req.Clone, func(clip llama.VoiceClip) error {
		return t.speak(ctx, &clip, fn, &result)
	})
}

// speak speaks the text with the model, when it's a speaker, in a clone of
// the clip when it isn't nil, and sets the result
func (t *speakTask) speak(ctx llama.TaskContext, clip *llama.VoiceClip, fn llama.AudioFn, result *llama.SpeakResult) error {
	return t.manager.WithModel(ctx, t.req.Model, func(instance llama.Instance) error {
		speaker, ok := instance.(llama.Speaker)
		if !ok {
			return llama.ErrInvalidArgument.Withf("model doesn't speak: %q", t.req.Model)
		}
		var samples uint64
		var err error
		*result, err = speaker.Speak(ctx, t.req, clip, func(pcm []float32, sampleRate, channels int) error {
			samples += uint64(len(pcm) / max(channels, 1))
			ctx.Progress(samples, 0)
			if fn != nil {
				return fn(pcm, sampleRate, channels)
			}
			return nil
		})
		return err
	})
}
