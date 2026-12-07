//go:build !client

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

// command is a server.Cmd for the tests, with a context, a logger and a
// cache folder
type command struct {
	server.Cmd
	ctx      context.Context
	cacheDir func() (string, error)
	endpoint string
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
func (c command) IsTerm() int   { return 0 }
func (c command) IsDebug() bool { return false }
func (c command) ClientEndpoint() (string, []client.ClientOpt, error) {
	endpoint := c.endpoint
	if endpoint == "" {
		endpoint = "http://localhost/api"
	}
	return endpoint, []client.ClientOpt{client.OptTimeout(time.Second)}, nil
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
	// Every engine is on, unless it's negated, and the directory, which must
	// exist when it's set, is optional
	assert := assert.New(t)
	dir := t.TempDir()
	t.Setenv("LLAMA_CACHE", "")
	os.Unsetenv("LLAMA_CACHE")

	flags, err := parse(t, "--path", dir)
	if assert.NoError(err) {
		assert.Equal(dir, flags.Path)
		engines, err := flags.Engines(command{ctx: context.Background()})
		if assert.NoError(err) {
			assert.Equal([]schema.Engine{schema.EngineLlamaCpp, schema.EngineLlamaTTS, schema.EngineWhisper, schema.EngineParakeet}, names(engines))
		}
	}

	flags, err = parse(t, "--path", dir, "--no-llamatts", "--no-parakeet")
	if assert.NoError(err) {
		engines, err := flags.Engines(command{ctx: context.Background()})
		if assert.NoError(err) {
			assert.Equal([]schema.Engine{schema.EngineLlamaCpp, schema.EngineWhisper}, names(engines))
		}
	}

	flags, err = parse(t)
	if assert.NoError(err, "the directory is optional") {
		assert.Empty(flags.Path)
	}
	_, err = parse(t, "--path", dir+"/missing")
	assert.Error(err, "the directory must exist")

	t.Setenv("LLAMA_CACHE", dir)
	flags, err = parse(t)
	if assert.NoError(err) {
		assert.Equal(dir, flags.Path)
	}
}

func Test_WithCacheManager_001(t *testing.T) {
	// The cache runs while the function does, with the command's client
	// options, and is closed when it returns, with the function's error
	assert := assert.New(t)
	flags := cmd.Flags{Path: t.TempDir(), Whisper: true}
	var runner servercmd.RunServer
	var manager *cache.Manager
	errFn := errors.New("done")
	err := flags.WithCacheManager(command{ctx: context.Background()}, &runner, func(ctx server.Cmd, m *cache.Manager) error {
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
	flags := cmd.Flags{Path: t.TempDir() + "/missing"}
	called := false
	err := flags.WithCacheManager(command{ctx: context.Background()}, nil, func(server.Cmd, *cache.Manager) error {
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
	flags := cmd.Flags{Path: t.TempDir()}
	parent, cancel := context.WithCancel(context.Background())
	err := flags.WithCacheManager(command{ctx: parent}, nil, func(ctx server.Cmd, m *cache.Manager) error {
		assert.Eventually(m.Running, testTimeout, testTick)
		cancel()
		<-ctx.Context().Done()
		return nil
	})
	assert.NoError(err)
}

func Test_WithCacheManager_004(t *testing.T) {
	// Without a directory, the cache is in the command's cache folder, and
	// isn't made when there's no folder
	assert := assert.New(t)
	dir := t.TempDir()
	var flags cmd.Flags
	called := false
	err := flags.WithCacheManager(command{ctx: context.Background(), cacheDir: func() (string, error) {
		called = true
		return dir, nil
	}}, nil, func(_ server.Cmd, m *cache.Manager) error {
		assert.Equal(dir, m.Path())
		return nil
	})
	assert.True(called)
	assert.NoError(err)

	errDir := errors.New("no folder")
	err = flags.WithCacheManager(command{ctx: context.Background(), cacheDir: func() (string, error) {
		return "", errDir
	}}, nil, func(server.Cmd, *cache.Manager) error {
		t.Error("the function isn't called")
		return nil
	})
	assert.ErrorIs(err, errDir)
}
