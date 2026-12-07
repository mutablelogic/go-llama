//go:build !client

package cmd_test

import (
	"context"
	"errors"
	"log/slog"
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

// command is a server.Cmd for the tests, with a context, a logger and a
// data folder
type command struct {
	server.Cmd
	ctx      context.Context
	dataDir  func() (string, error)
	endpoint string
}

func (c command) Context() context.Context { return c.ctx }
func (c command) WithContext(ctx context.Context) server.Cmd {
	c.ctx = ctx
	return c
}
func (c command) Logger() *slog.Logger { return slog.New(slog.DiscardHandler) }
func (c command) Tracer() trace.Tracer { return nil }
func (c command) DataDir() (string, error) {
	if c.dataDir == nil {
		return "", errors.New("no data folder")
	}
	return c.dataDir()
}
func (c command) IsTerm() int   { return 0 }
func (c command) IsDebug() bool { return false }
func (c command) ClientEndpoint() (string, []client.ClientOpt, error) {
	endpoint := c.endpoint
	if endpoint == "" {
		endpoint = "http://localhost/api"
	}
	return endpoint, []client.ClientOpt{client.OptTimeout(time.Second)}, nil
}

// inDir returns a command whose data folder is the directory
func inDir(ctx context.Context, dir string) command {
	return command{ctx: ctx, dataDir: func() (string, error) { return dir, nil }}
}

// parse returns the flags, embedded without a prefix, from the arguments
func parse(t *testing.T, args ...string) (cmd.Flags, error) {
	t.Helper()
	var cli struct {
		Cache cmd.Flags `embed:""`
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
	// Every engine is on, unless it's negated
	assert := assert.New(t)
	flags, err := parse(t)
	if assert.NoError(err) {
		engines, err := flags.Engines(command{ctx: context.Background()})
		if assert.NoError(err) {
			assert.Equal([]schema.Engine{schema.EngineLlamaCpp, schema.EngineLlamaTTS, schema.EngineWhisper, schema.EngineParakeet}, names(engines))
		}
	}

	flags, err = parse(t, "--no-llamatts", "--no-parakeet")
	if assert.NoError(err) {
		engines, err := flags.Engines(command{ctx: context.Background()})
		if assert.NoError(err) {
			assert.Equal([]schema.Engine{schema.EngineLlamaCpp, schema.EngineWhisper}, names(engines))
		}
	}
	_, err = parse(t, "--path", t.TempDir())
	assert.Error(err, "no directory flag")
}

func Test_WithCacheManager_001(t *testing.T) {
	// The cache runs while the function does, with the command's client
	// options, and is closed when it returns, with the function's error
	assert := assert.New(t)
	flags := cmd.Flags{Whisper: true}
	var runner servercmd.RunServer
	var manager *cache.Manager
	errFn := errors.New("done")
	err := flags.WithCacheManager(inDir(context.Background(), t.TempDir()), &runner, func(ctx server.Cmd, m *cache.Manager) error {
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

func Test_WithCacheManager_002(t *testing.T) {
	// A directory which isn't one isn't a cache
	var flags cmd.Flags
	called := false
	err := flags.WithCacheManager(inDir(context.Background(), t.TempDir()+"/missing"), nil, func(server.Cmd, *cache.Manager) error {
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

func Test_WithCacheManager_003(t *testing.T) {
	// The function's context is cancelled with the command's, and the
	// cache stops, without an error, when the function returns
	assert := assert.New(t)
	var flags cmd.Flags
	parent, cancel := context.WithCancel(context.Background())
	err := flags.WithCacheManager(inDir(parent, t.TempDir()), nil, func(ctx server.Cmd, m *cache.Manager) error {
		assert.Eventually(m.Running, testTimeout, testTick)
		cancel()
		<-ctx.Context().Done()
		return nil
	})
	assert.NoError(err)
}

func Test_WithCacheManager_004(t *testing.T) {
	// The cache is in the command's data folder, and
	// isn't made when there's no folder
	assert := assert.New(t)
	dir := t.TempDir()
	var flags cmd.Flags
	called := false
	err := flags.WithCacheManager(command{ctx: context.Background(), dataDir: func() (string, error) {
		called = true
		return dir, nil
	}}, nil, func(_ server.Cmd, m *cache.Manager) error {
		assert.Equal(dir, m.Path())
		return nil
	})
	assert.True(called)
	assert.NoError(err)

	errDir := errors.New("no folder")
	err = flags.WithCacheManager(command{ctx: context.Background(), dataDir: func() (string, error) {
		return "", errDir
	}}, nil, func(server.Cmd, *cache.Manager) error {
		t.Error("the function isn't called")
		return nil
	})
	assert.ErrorIs(err, errDir)
}
