//go:build !client

package cmd_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cachepkg "github.com/mutablelogic/go-llama/cache"
	cacheschema "github.com/mutablelogic/go-llama/cache/schema"
	inference "github.com/mutablelogic/go-llama/inference"
	cmd "github.com/mutablelogic/go-llama/inference/cmd"
	httphandler "github.com/mutablelogic/go-llama/inference/httphandler"
	schema "github.com/mutablelogic/go-llama/task/schema"
	test "github.com/mutablelogic/go-llama/test"
	httprouter "github.com/mutablelogic/go-server/pkg/httprouter"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

// newClientCommand returns a command whose client calls a server of a
// running inference manager, whose exchanges are checked against its
// OpenAPI specification, with a model whose engine speaks with the
// function, and the model's path
func newClientCommand(t *testing.T, speak test.SpeakFn) (command, *inference.Manager, string) {
	t.Helper()
	e := &test.Engine{Kind: cacheschema.EngineLlamaCpp, Speak: speak}
	cache := test.NewManager(t, cachepkg.WithEngine(e))
	srv := test.NewFileServer(t, test.Model)
	model, err := cache.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	require.NoError(t, err)
	manager, err := inference.New(cache, inference.WithDir(t.TempDir()))
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	stopped := make(chan error)
	go func() {
		stopped <- manager.Run(ctx, nil)
	}()
	t.Cleanup(func() {
		cancel()
		require.NoError(t, <-stopped)
	})
	server := test.NewServerFunc(t, func(router *httprouter.Router) error {
		return httphandler.RegisterHandlers(manager, router)
	})
	return command{ctx: context.Background(), endpoint: server.URL + test.Prefix}, manager, model.Path
}

func Test_Speak_001(t *testing.T) {
	// Text is spoken to a WAV file, and the task is deleted, a file already
	// there is replaced, audio which isn't saved is kept, and a task which
	// fails writes no file
	assert := assert.New(t)
	ctx, manager, path := newClientCommand(t, test.Silence(200, 1000))
	output := filepath.Join(t.TempDir(), "speech.wav")
	speak := cmd.SpeakCmd{Model: path, Text: "hello", Output: output}
	require.NoError(t, speak.Run(ctx))
	data, err := os.ReadFile(output)
	require.NoError(t, err)
	assert.Equal("RIFF", string(data[:4]))
	assert.Len(data, 44+200*2)
	list, err := manager.Tasks().List(schema.TaskListRequest{})
	require.NoError(t, err)
	assert.Zero(list.Count, "deleted")

	// A file already there is replaced, leaving no temporary file
	require.NoError(t, os.WriteFile(output, []byte("old"), 0o644))
	require.NoError(t, speak.Run(ctx))
	data, err = os.ReadFile(output)
	require.NoError(t, err)
	assert.Len(data, 44+200*2)
	entries, err := os.ReadDir(filepath.Dir(output))
	require.NoError(t, err)
	assert.Len(entries, 1, "no temporary file")

	// Audio which can't be saved is kept in its task
	speak = cmd.SpeakCmd{Model: path, Text: "hello", Output: filepath.Join(t.TempDir(), "missing", "speech.wav")}
	assert.Error(speak.Run(ctx))
	list, err = manager.Tasks().List(schema.TaskListRequest{})
	require.NoError(t, err)
	assert.Equal(uint64(1), list.Count, "kept")

	missing := filepath.Join(t.TempDir(), "missing.wav")
	speak = cmd.SpeakCmd{Model: "org/repo/missing", Text: "hello", Output: missing}
	assert.ErrorIs(speak.Run(ctx), llama.ErrInternal, "failed")
	assert.NoFileExists(missing)
}

func Test_Task_001(t *testing.T) {
	// A running task is listed, got, isn't deleted, and is cancelled, and
	// then deleted, and an identifier which isn't one isn't used
	assert := assert.New(t)
	ctx, manager, path := newClientCommand(t, func(ctx context.Context, _ llama.SpeakRequest, _ *llama.VoiceClip, _ llama.AudioFn) (llama.SpeakResult, error) {
		<-ctx.Done()
		return llama.SpeakResult{}, ctx.Err()
	})
	speak, err := manager.SpeakFileTask(llama.SpeakRequest{Model: path, Text: "hello"})
	require.NoError(t, err)
	added, err := manager.Tasks().Add(context.Background(), speak)
	require.NoError(t, err)
	id := added.ID.String()
	require.Eventually(t, func() bool {
		got, err := manager.Tasks().Get(added.ID)
		return err == nil && got.State == schema.StateRunning
	}, 5*time.Second, 10*time.Millisecond)

	list := cmd.TaskListCmd{State: "running"}
	assert.NoError(list.Run(ctx))
	list = cmd.TaskListCmd{State: "lost"}
	assert.Error(list.Run(ctx), "not a state")
	get := cmd.TaskGetCmd{ID: id}
	assert.NoError(get.Run(ctx))
	remove := cmd.TaskDeleteCmd{ID: id}
	assert.Error(remove.Run(ctx), "running")

	cancel := cmd.TaskCancelCmd{ID: id}
	require.NoError(t, cancel.Run(ctx))
	waitCtx, cancelWait := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancelWait()
	done, err := manager.Tasks().Wait(waitCtx, added.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateCancelled, done.State)
	require.NoError(t, remove.Run(ctx))
	assert.Error(get.Run(ctx), "deleted")

	get = cmd.TaskGetCmd{ID: "not-a-uuid"}
	assert.ErrorIs(get.Run(ctx), llama.ErrInvalidArgument)
}
