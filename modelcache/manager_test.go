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
	// A writable directory
	assert := assert.New(t)
	path := t.TempDir()
	manager, err := modelcache.New(context.Background(), path)
	if !assert.NoError(err) {
		t.FailNow()
	}
	defer manager.Close()
	assert.Equal(path, manager.Path())

	// Nothing is left behind by the check it's writable
	entries, err := os.ReadDir(path)
	assert.NoError(err)
	assert.Empty(entries)
}

func Test_Manager_002(t *testing.T) {
	// A relative path is made absolute
	assert := assert.New(t)
	t.Chdir(t.TempDir())
	assert.NoError(os.Mkdir("models", 0o755))
	manager, err := modelcache.New(context.Background(), "models")
	if !assert.NoError(err) {
		t.FailNow()
	}
	defer manager.Close()
	assert.True(filepath.IsAbs(manager.Path()))
	assert.Equal("models", filepath.Base(manager.Path()))
}

func Test_Manager_003(t *testing.T) {
	// No path, a path which doesn't exist, and a file are errors
	assert := assert.New(t)
	file := filepath.Join(t.TempDir(), "file")
	assert.NoError(os.WriteFile(file, nil, 0o644))
	for _, path := range []string{"", filepath.Join(t.TempDir(), "missing"), file} {
		_, err := modelcache.New(context.Background(), path)
		assert.ErrorIs(err, llama.ErrInvalidArgument, path)
	}
}

func Test_Manager_004(t *testing.T) {
	// A directory which isn't writable is an error
	assert := assert.New(t)
	if os.Geteuid() == 0 {
		t.Skip("root can write to any directory")
	}
	path := t.TempDir()
	assert.NoError(os.Chmod(path, 0o555))
	t.Cleanup(func() { os.Chmod(path, 0o755) })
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
