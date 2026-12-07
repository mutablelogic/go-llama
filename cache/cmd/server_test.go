package cmd_test

import (
	"context"
	"errors"
	"log/slog"
	"os"
	"testing"
	"time"

	// Packages
	kong "github.com/alecthomas/kong"
	client "github.com/mutablelogic/go-client"
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	cmd "github.com/mutablelogic/go-llama/cache/cmd"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	server "github.com/mutablelogic/go-server"
	servercmd "github.com/mutablelogic/go-server/pkg/cmd"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
	trace "go.opentelemetry.io/otel/trace"
)

// command is a server.Cmd for the tests, with a context and a logger
type command struct {
	server.Cmd
	ctx context.Context
}

func (c command) Context() context.Context { return c.ctx }
func (c command) WithContext(ctx context.Context) server.Cmd {
	c.ctx = ctx
	return c
}
func (c command) Logger() *slog.Logger { return slog.New(slog.DiscardHandler) }
func (c command) Tracer() trace.Tracer { return nil }
func (c command) ClientEndpoint() (string, []client.ClientOpt, error) {
	return "http://localhost/api", []client.ClientOpt{client.OptTimeout(time.Second)}, nil
}

// parse returns the flags, embedded with the prefix "cache.", from the
// arguments
func parse(t *testing.T, args ...string) (cmd.Flags, error) {
	t.Helper()
	var cli struct {
		Cache cmd.Flags `embed:"" prefix:"cache."`
	}
	parser, err := kong.New(&cli)
	require.NoError(t, err)
	_, err = parser.Parse(args)
	return cli.Cache, err
}

// names returns the names of the engines
func names(engines []llama.Engine) []schema.Engine {
	var result []schema.Engine
	for _, engine := range engines {
		result = append(result, engine.Name())
	}
	return result
}

func Test_Flags_001(t *testing.T) {
	// Every engine is on, unless it's negated, and the directory, which must
	// exist, is needed
	assert := assert.New(t)
	dir := t.TempDir()
	t.Setenv("LLAMA_CACHE", "")
	os.Unsetenv("LLAMA_CACHE")

	flags, err := parse(t, "--cache.path", dir)
	if assert.NoError(err) {
		assert.Equal(dir, flags.Path)
		engines, err := flags.Engines(command{ctx: context.Background()})
		if assert.NoError(err) {
			assert.Equal([]schema.Engine{schema.EngineLlamaCpp, schema.EngineLlamaTTS, schema.EngineWhisper, schema.EngineParakeet}, names(engines))
		}
	}

	flags, err = parse(t, "--cache.path", dir, "--no-cache.llamatts", "--no-cache.parakeet")
	if assert.NoError(err) {
		engines, err := flags.Engines(command{ctx: context.Background()})
		if assert.NoError(err) {
			assert.Equal([]schema.Engine{schema.EngineLlamaCpp, schema.EngineWhisper}, names(engines))
		}
	}

	_, err = parse(t)
	assert.Error(err, "the directory is needed")
	_, err = parse(t, "--cache.path", dir+"/missing")
	assert.Error(err, "the directory must exist")

	t.Setenv("LLAMA_CACHE", dir)
	flags, err = parse(t)
	if assert.NoError(err) {
		assert.Equal(dir, flags.Path)
	}
}

func Test_WithCache_001(t *testing.T) {
	// The cache runs while the function does, with the command's client
	// options, and is closed when it returns, with the function's error
	assert := assert.New(t)
	flags := cmd.Flags{Path: t.TempDir(), Whisper: true}
	var runner servercmd.RunServer
	var manager *cache.Manager
	errFn := errors.New("done")
	err := flags.WithCache(command{ctx: context.Background()}, &runner, func(ctx server.Cmd, m *cache.Manager) error {
		manager = m
		assert.NoError(ctx.Context().Err())
		assert.Eventually(m.Running, testTimeout, testTick)
		return errFn
	})
	assert.ErrorIs(err, errFn)
	if assert.NotNil(manager) {
		assert.False(manager.Running())
		_, err := manager.LoadModel(context.Background(), "org/repo/x", 0, nil)
		assert.ErrorIs(err, llama.ErrConflict, "closed")
	}
}

func Test_WithCache_002(t *testing.T) {
	// A directory which isn't one isn't a cache
	flags := cmd.Flags{Path: t.TempDir() + "/missing"}
	called := false
	err := flags.WithCache(command{ctx: context.Background()}, nil, func(server.Cmd, *cache.Manager) error {
		called = true
		return nil
	})
	assert.ErrorIs(t, err, llama.ErrInvalidArgument)
	assert.False(t, called)
}

const (
	testTimeout = 5e9 // 5s
	testTick    = 1e7 // 10ms
)

func Test_WithCache_003(t *testing.T) {
	// The function's context is cancelled with the command's, and the
	// cache stops, without an error, when the function returns
	assert := assert.New(t)
	flags := cmd.Flags{Path: t.TempDir()}
	parent, cancel := context.WithCancel(context.Background())
	err := flags.WithCache(command{ctx: parent}, nil, func(ctx server.Cmd, m *cache.Manager) error {
		assert.Eventually(m.Running, testTimeout, testTick)
		cancel()
		<-ctx.Context().Done()
		return nil
	})
	assert.NoError(err)
}
