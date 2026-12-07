//go:build !client

package cmd_test

import (
	"context"
	"errors"
	"log/slog"
	"os"
	"path/filepath"
	"testing"

	// Packages
	kong "github.com/alecthomas/kong"
	llama "github.com/mutablelogic/go-llama"
	cachepkg "github.com/mutablelogic/go-llama/cache"
	cacheschema "github.com/mutablelogic/go-llama/cache/schema"
	test "github.com/mutablelogic/go-llama/cache/test"
	inference "github.com/mutablelogic/go-llama/inference"
	cmd "github.com/mutablelogic/go-llama/inference/cmd"
	schema "github.com/mutablelogic/go-llama/task/schema"
	server "github.com/mutablelogic/go-server"
	servercmd "github.com/mutablelogic/go-server/pkg/cmd"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
	trace "go.opentelemetry.io/otel/trace"
)

// command is a server.Cmd for the tests, with a context, a logger and a
// cache folder
type command struct {
	server.Cmd
	ctx      context.Context
	cacheDir func() (string, error)
}

func (c command) Context() context.Context { return c.ctx }
func (c command) WithContext(ctx context.Context) server.Cmd {
	c.ctx = ctx
	return c
}
func (c command) Logger() *slog.Logger { return slog.New(slog.DiscardHandler) }
func (c command) Tracer() trace.Tracer { return nil }
func (c command) CacheDir() (string, error) {
	if c.cacheDir == nil {
		return "", errors.New("no cache folder")
	}
	return c.cacheDir()
}

// task is a task which runs the function
type task func(llama.TaskContext) error

func (task) Kind() string                       { return "test" }
func (fn task) Run(ctx llama.TaskContext) error { return fn(ctx) }
func (task) Delete() error                      { return nil }

// inDir returns a command whose cache folder is the directory
func inDir(ctx context.Context, dir string) command {
	return command{ctx: ctx, cacheDir: func() (string, error) { return dir, nil }}
}

// parse returns the flags, embedded without a prefix, from the arguments
func parse(t *testing.T, args ...string) (cmd.Flags, error) {
	t.Helper()
	var cli struct {
		Inference cmd.Flags `embed:""`
	}
	parser, err := kong.New(&cli)
	require.NoError(t, err)
	_, err = parser.Parse(args)
	return cli.Inference, err
}

func Test_Flags_001(t *testing.T) {
	// One task runs at once, unless it's set
	assert := assert.New(t)
	t.Setenv("LLAMA_CONCURRENCY", "")
	os.Unsetenv("LLAMA_CONCURRENCY")
	flags, err := parse(t)
	if assert.NoError(err) {
		assert.Equal(cmd.Flags{Concurrency: 1}, flags)
	}
	flags, err = parse(t, "--concurrency", "2")
	if assert.NoError(err) {
		assert.Equal(cmd.Flags{Concurrency: 2}, flags)
	}
	_, err = parse(t, "--output", t.TempDir())
	assert.Error(err, "no directory flag")
}

func Test_WithInferenceManager_001(t *testing.T) {
	// The tasks run while the function does, and stop when it returns, with
	// the function's error
	assert := assert.New(t)
	flags := cmd.Flags{Concurrency: 1}
	var runner servercmd.RunServer
	var manager *inference.Manager
	errFn := errors.New("done")
	err := flags.WithInferenceManager(inDir(context.Background(), t.TempDir()), &runner, test.NewManager(t), func(ctx server.Cmd, m *inference.Manager) error {
		manager = m
		assert.NoError(ctx.Context().Err())
		done, err := m.Tasks().Do(ctx.Context(), task(func(llama.TaskContext) error { return nil }))
		if assert.NoError(err, "the tasks run") {
			assert.Equal(schema.StateDone, done.State)
		}
		return errFn
	})
	assert.ErrorIs(err, errFn)
	if assert.NotNil(manager) {
		_, err := manager.Tasks().Add(context.Background(), task(func(llama.TaskContext) error { return nil }))
		assert.ErrorIs(err, llama.ErrConflict, "stopped")
	}
}

func Test_WithInferenceManager_002(t *testing.T) {
	// Flags which aren't valid make no manager, and the function's context
	// is cancelled with the command's
	assert := assert.New(t)
	flags := cmd.Flags{Concurrency: 0}
	err := flags.WithInferenceManager(inDir(context.Background(), t.TempDir()), nil, test.NewManager(t), func(server.Cmd, *inference.Manager) error {
		t.Error("the function isn't called")
		return nil
	})
	assert.ErrorIs(err, llama.ErrInvalidArgument)

	flags = cmd.Flags{Concurrency: 1}
	parent, cancel := context.WithCancel(context.Background())
	err = flags.WithInferenceManager(inDir(parent, t.TempDir()), nil, test.NewManager(t), func(ctx server.Cmd, _ *inference.Manager) error {
		cancel()
		<-ctx.Context().Done()
		return nil
	})
	assert.NoError(err)
}

func Test_WithInferenceManager_003(t *testing.T) {
	// Tasks' files are in the command's cache folder, and there's no
	// manager when there's no folder
	assert := assert.New(t)
	dir := t.TempDir()
	e := &test.Engine{Kind: cacheschema.EngineLlamaCpp}
	cache := test.NewManager(t, cachepkg.WithEngine(speakingEngine{e}))
	srv := test.NewFileServer(t, test.Model)
	model, err := cache.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	require.NoError(t, err)

	flags := cmd.Flags{Concurrency: 1}
	err = flags.WithInferenceManager(inDir(context.Background(), dir), nil, cache, func(ctx server.Cmd, m *inference.Manager) error {
		speak, err := m.SpeakFileTask(llama.SpeakRequest{Model: model.Path, Text: "hello"})
		require.NoError(t, err)
		done, err := m.Tasks().Add(ctx.Context(), speak)
		require.NoError(t, err)
		_, err = m.Tasks().Wait(ctx.Context(), done.ID)
		require.NoError(t, err)
		audio, err := m.Audio(done.ID)
		require.NoError(t, err)
		assert.Equal(dir, filepath.Dir(audio))
		return nil
	})
	assert.NoError(err)

	errDir := errors.New("no folder")
	err = flags.WithInferenceManager(command{ctx: context.Background(), cacheDir: func() (string, error) { return "", errDir }}, nil, cache, func(server.Cmd, *inference.Manager) error {
		t.Error("the function isn't called")
		return nil
	})
	assert.ErrorIs(err, errDir)
}

// speakingEngine is a fake engine whose models speak a block of samples
type speakingEngine struct {
	*test.Engine
}

type speaker struct {
	llama.Instance
}

func (e speakingEngine) Load(ctx context.Context, model *cacheschema.Model, dir string) (llama.Instance, error) {
	instance, err := e.Engine.Load(ctx, model, dir)
	if err != nil {
		return nil, err
	}
	return speaker{instance}, nil
}

func (speaker) Speak(_ context.Context, _ llama.SpeakRequest, _ *llama.VoiceClip, fn llama.AudioFn) (llama.SpeakResult, error) {
	return llama.SpeakResult{SampleRate: 1000, Channels: 1, Samples: 100}, fn(make([]float32, 100), 1000, 1)
}
