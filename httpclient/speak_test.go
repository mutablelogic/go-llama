package httpclient_test

import (
	"bytes"
	"context"
	"net/http"
	"testing"
	"uuid"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	test "github.com/mutablelogic/go-llama/cache/test"
	schema "github.com/mutablelogic/go-llama/task/schema"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

func Test_Speak_001(t *testing.T) {
	// Text is spoken by a task, whose audio is got once it's done, until
	// the task is deleted
	assert := assert.New(t)
	ctx := context.Background()
	client, manager, path := newInferenceClient(t, test.Silence(200, 1000))

	task, err := client.Speak(ctx, llama.SpeakRequest{Model: path, Text: "hello"})
	require.NoError(t, err)
	assert.Equal(llama.TaskSpeak, task.Kind)
	_, err = manager.Tasks().Wait(ctx, task.ID)
	require.NoError(t, err)

	var audio bytes.Buffer
	require.NoError(t, client.Audio(ctx, task.ID, &audio))
	assert.Equal("RIFF", string(audio.Bytes()[:4]))
	assert.Equal(44+200*2, audio.Len())

	_, err = client.DeleteTask(ctx, task.ID)
	require.NoError(t, err)
	assert.Equal(http.StatusNotFound, status(client.Audio(ctx, task.ID, &audio)))
}

func Test_Speak_002(t *testing.T) {
	// A request which isn't valid isn't queued, and a task which is
	// running, or isn't there, has no audio
	assert := assert.New(t)
	ctx := context.Background()
	speaking, release := make(chan struct{}), make(chan struct{})
	client, manager, path := newInferenceClient(t, func(ctx context.Context, req llama.SpeakRequest, clip *llama.VoiceClip, fn llama.AudioFn) (llama.SpeakResult, error) {
		close(speaking)
		<-release
		return test.Silence(100, 1000)(ctx, req, clip, fn)
	})

	_, err := client.Speak(ctx, llama.SpeakRequest{Model: path})
	assert.Equal(http.StatusBadRequest, status(err), "no text")
	var audio bytes.Buffer
	assert.Equal(http.StatusNotFound, status(client.Audio(ctx, uuid.New(), &audio)))
	assert.ErrorIs(client.Audio(ctx, uuid.New(), nil), llama.ErrInvalidArgument, "no writer")

	task, err := client.Speak(ctx, llama.SpeakRequest{Model: path, Text: "hello"})
	require.NoError(t, err)
	<-speaking
	assert.Equal(http.StatusConflict, status(client.Audio(ctx, task.ID, &audio)), "running")
	close(release)
	done, err := manager.Tasks().Wait(ctx, task.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateDone, done.State)
}
