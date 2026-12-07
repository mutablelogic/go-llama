package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cachecmd "github.com/mutablelogic/go-llama/cache/cmd"
	httpclient "github.com/mutablelogic/go-llama/httpclient"
	server "github.com/mutablelogic/go-server"
)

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
// to the file, and deletes the task. When it's interrupted, the task is
// cancelled.
func (cmd *SpeakCmd) Run(ctx server.Cmd) error {
	debug := ctx.IsDebug()
	req := llama.SpeakRequest{Model: cmd.Model, Text: cmd.Text, Voice: cmd.Voice, Clone: cmd.Clone, Language: cmd.Language, Speed: cmd.Speed, Seed: cmd.Seed}
	return cachecmd.WithClient(ctx, "inference.SpeakCmd", func(ctx context.Context, client *httpclient.Client) (err error) {
		task, err := client.Speak(ctx, req)
		if err != nil {
			return err
		}
		done, err := wait(ctx, client, task.ID)
		if ctx.Err() != nil {
			_, cancelErr := client.CancelTask(context.WithoutCancel(ctx), task.ID)
			return errors.Join(err, cancelErr)
		} else if err != nil {
			return err
		}
		defer func() {
			_, deleteErr := client.DeleteTask(ctx, task.ID)
			err = errors.Join(err, deleteErr)
		}()

		// Write the audio to the file, which is removed when it fails
		f, err := os.Create(cmd.Output)
		if err != nil {
			return err
		}
		if err := errors.Join(client.Audio(ctx, task.ID, f), f.Close()); err != nil {
			return errors.Join(err, os.Remove(cmd.Output))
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
