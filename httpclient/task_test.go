package httpclient_test

import (
	"context"
	"net/http"
	"testing"
	"uuid"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/task/schema"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

func Test_Task_001(t *testing.T) {
	// A running task is listed, got, isn't deleted, and is cancelled, and
	// then deleted
	assert := assert.New(t)
	ctx := context.Background()
	speaking := make(chan struct{})
	client, manager, path := newInferenceClient(t, func(ctx context.Context, _ llama.SpeakRequest, _ *llama.VoiceClip, _ llama.AudioFn) (llama.SpeakResult, error) {
		close(speaking)
		<-ctx.Done()
		return llama.SpeakResult{}, ctx.Err()
	})
	task, err := client.Speak(ctx, llama.SpeakRequest{Model: path, Text: "hello"})
	require.NoError(t, err)
	<-speaking

	list, err := client.ListTasks(ctx, schema.TaskListRequest{State: schema.StateRunning, Kind: llama.TaskSpeak})
	require.NoError(t, err)
	if assert.Equal(uint64(1), list.Count) && assert.Len(list.Body, 1) {
		assert.Equal(task.ID, list.Body[0].ID)
	}
	list, err = client.ListTasks(ctx, schema.TaskListRequest{State: schema.StateDone})
	require.NoError(t, err)
	assert.Zero(list.Count)

	got, err := client.GetTask(ctx, task.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateRunning, got.State)
	_, err = client.DeleteTask(ctx, task.ID)
	assert.Equal(http.StatusConflict, status(err), "running")

	cancelled, err := client.CancelTask(ctx, task.ID)
	require.NoError(t, err)
	assert.Equal(task.ID, cancelled.ID)
	done, err := manager.Tasks().Wait(ctx, task.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateCancelled, done.State)

	deleted, err := client.DeleteTask(ctx, task.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateCancelled, deleted.State)
	_, err = client.GetTask(ctx, task.ID)
	assert.Equal(http.StatusNotFound, status(err))
}

func Test_Task_002(t *testing.T) {
	// A task which isn't there isn't got, cancelled or deleted
	assert := assert.New(t)
	ctx := context.Background()
	client, _, _ := newInferenceClient(t, nil)
	id := uuid.New()
	_, err := client.GetTask(ctx, id)
	assert.Equal(http.StatusNotFound, status(err))
	_, err = client.CancelTask(ctx, id)
	assert.Equal(http.StatusNotFound, status(err))
	_, err = client.DeleteTask(ctx, id)
	assert.Equal(http.StatusNotFound, status(err))
}
