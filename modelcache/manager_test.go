package modelcache_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	modelcache "github.com/mutablelogic/go-llama/modelcache"
	assert "github.com/stretchr/testify/assert"
)

func Test_Manager_001(t *testing.T) {
	// A directory which doesn't exist is made
	assert := assert.New(t)
	path := filepath.Join(t.TempDir(), "a", "b")
	manager, err := modelcache.New(context.Background(), path)
	if !assert.NoError(err) {
		t.FailNow()
	}
	defer manager.Close()
	assert.Equal(path, manager.Path())
	info, err := os.Stat(path)
	assert.NoError(err)
	assert.True(info.IsDir())
}

func Test_Manager_002(t *testing.T) {
	// A relative path is made absolute
	assert := assert.New(t)
	t.Chdir(t.TempDir())
	manager, err := modelcache.New(context.Background(), "models")
	if !assert.NoError(err) {
		t.FailNow()
	}
	defer manager.Close()
	assert.True(filepath.IsAbs(manager.Path()))
	assert.Equal("models", filepath.Base(manager.Path()))
}

func Test_Manager_003(t *testing.T) {
	// An empty path is the default directory in the user's cache directory
	assert := assert.New(t)
	t.Setenv("XDG_CACHE_HOME", t.TempDir()) // Linux
	t.Setenv("HOME", t.TempDir())           // macOS
	dir, err := os.UserCacheDir()
	if !assert.NoError(err) {
		t.FailNow()
	}
	manager, err := modelcache.New(context.Background(), "")
	if !assert.NoError(err) {
		t.FailNow()
	}
	defer manager.Close()
	assert.Equal(filepath.Join(dir, modelcache.DefaultDir), manager.Path())
}

func Test_Manager_004(t *testing.T) {
	// A file isn't a directory
	assert := assert.New(t)
	path := filepath.Join(t.TempDir(), "file")
	assert.NoError(os.WriteFile(path, nil, 0o644))
	_, err := modelcache.New(context.Background(), path)
	assert.ErrorIs(err, llama.ErrInvalidArgument)
}

func Test_Manager_005(t *testing.T) {
	// A nil tracer is no tracer
	assert := assert.New(t)
	manager, err := modelcache.New(context.Background(), t.TempDir(), modelcache.WithTracer(nil))
	if !assert.NoError(err) {
		t.FailNow()
	}
	assert.NoError(manager.Close())
}
