package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"
	"uuid"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cachecmd "github.com/mutablelogic/go-llama/cache/cmd"
	httpclient "github.com/mutablelogic/go-llama/httpclient"
	server "github.com/mutablelogic/go-server"
)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// cleanupTimeout is how long cancelling or deleting a task may take, after
// the command is interrupted
const cleanupTimeout = 5 * time.Second

///////////////////////////////////////////////////////////////////////////////
// TYPES

type SpeakCommands struct {
	Speak SpeakCmd `cmd:"" name:"speak" help:"Speak text with a text to speech model, to a WAV file." group:"SPEECH"`
}

type SpeakCmd struct {
	Model    string  `arg:"" name:"model" help:"Path of the text to speech model."`
	Text     string  `arg:"" name:"text" help:"Text to speak."`
	Output   string  `name:"output" short:"o" type:"path" required:"" help:"WAV file to write the audio to."`
	Voice    string  `name:"voice" help:"Voice of the model's, or its first."`
	Clone    string  `name:"clone" help:"Name of a voice to clone, for the models which clone voices."`
	Language string  `name:"language" help:"Language of the text, or the clone's, or the model's."`
	Speed    float32 `name:"speed" help:"Speed of the speech, where 1 is the model's pace."`
	Seed     *uint32 `name:"seed" help:"Seed of the audio's sampling, or a random one."`
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Run queues a task which speaks the text, waits for it, writes its audio
// to the file, and deletes the task. When it's interrupted while the task
// runs, the task is cancelled; when the audio isn't saved, the task is kept.
func (cmd *SpeakCmd) Run(ctx server.Cmd) error {
	debug := ctx.IsDebug()
	req := llama.SpeakRequest{Model: cmd.Model, Text: cmd.Text, Voice: cmd.Voice, Clone: cmd.Clone, Language: cmd.Language, Speed: cmd.Speed, Seed: cmd.Seed}
	return cachecmd.WithClient(ctx, "inference.SpeakCmd", func(ctx context.Context, client *httpclient.Client) error {
		task, err := client.Speak(ctx, req)
		if err != nil {
			return err
		}

		// When there's no snapshot of the finished task, it may still be
		// running, so it's cancelled
		done, err := wait(ctx, client, task.ID)
		if done == nil {
			cleanup, cancel := context.WithTimeout(context.WithoutCancel(ctx), cleanupTimeout)
			defer cancel()
			_, cancelErr := client.CancelTask(cleanup, task.ID)
			return errors.Join(err, cancelErr)
		} else if err != nil {
			return err
		}

		// Save the audio, then delete the task
		if err := saveAudio(ctx, client, task.ID, cmd.Output); err != nil {
			return fmt.Errorf("audio of task %v, which is kept: %w", task.ID, err)
		}
		cleanup, cancel := context.WithTimeout(context.WithoutCancel(ctx), cleanupTimeout)
		defer cancel()
		if _, err := client.DeleteTask(cleanup, task.ID); err != nil {
			return err
		}

		// Say what was spoken
		var result llama.SpeakResult
		if data, err := json.Marshal(done.Result); err != nil {
			return err
		} else if err := json.Unmarshal(data, &result); err != nil {
			return err
		} else if debug {
			fmt.Println(result)
		} else {
			fmt.Printf("Spoke %.1fs of audio to %s\n", result.Duration, cmd.Output)
		}
		return nil
	})
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// saveAudio writes a task's audio to a temporary file beside the path, and
// renames it to the path when it's all written, so a file already there is
// replaced only by complete audio
func saveAudio(ctx context.Context, client *httpclient.Client, id uuid.UUID, path string) (err error) {
	f, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, os.Remove(f.Name()))
		}
	}()
	if err := errors.Join(client.Audio(ctx, id, f), f.Chmod(0o644), f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
