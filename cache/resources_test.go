package cache_test

import (
	"bytes"
	"context"
	"errors"
	"os"
	"testing"
	"time"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	test "github.com/mutablelogic/go-llama/cache/test"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

func Test_WithModel_001(t *testing.T) {
	// A model which isn't loaded is loaded, and kept loaded while it's in
	// use: it isn't idle, or unloaded
	assert := assert.New(t)
	e := &test.Engine{Kind: schema.EngineLlamaCpp}
	srv, manager := server(t), loadManager(t, e)
	model, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	require.NoError(t, err)

	err = manager.WithModel(context.Background(), model.Path, func(instance llama.Instance) error {
		assert.NotNil(instance)
		assert.Equal(1, e.Loads())
		paths, err := manager.UnloadIdle(time.Now().Add(time.Hour))
		assert.NoError(err)
		assert.Empty(paths, "in use, so not idle")
		_, err = manager.UnloadModel(context.Background(), model.Path)
		assert.ErrorIs(err, llama.ErrConflict, "in use")

		// Used by another task at the same time, it isn't loaded again
		return manager.WithModel(context.Background(), model.Path, func(llama.Instance) error { return nil })
	})
	require.NoError(t, err)
	assert.Equal(1, e.Loads())
	assert.Zero(e.Unloads())

	// Once it's released, it's idle from then, for the default keep-alive
	paths, err := manager.UnloadIdle(time.Now().Add(time.Minute))
	assert.NoError(err)
	assert.Empty(paths)
	paths, err = manager.UnloadIdle(time.Now().Add(time.Hour))
	assert.NoError(err)
	assert.Equal([]string{model.Path}, paths)
	assert.Equal(1, e.Unloads())
}

func Test_WithModel_002(t *testing.T) {
	// The function's error is returned, and a model which isn't in the
	// cache isn't used
	assert := assert.New(t)
	e := &test.Engine{Kind: schema.EngineLlamaCpp}
	srv, manager := server(t), loadManager(t, e)
	model, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	require.NoError(t, err)

	errFn := errors.New("failed")
	assert.ErrorIs(manager.WithModel(context.Background(), model.Path, func(llama.Instance) error { return errFn }), errFn)
	called := false
	err = manager.WithModel(context.Background(), "org/repo/missing", func(llama.Instance) error {
		called = true
		return nil
	})
	assert.ErrorIs(err, llama.ErrNotFound)
	assert.False(called)
}

func Test_WithModel_003(t *testing.T) {
	// A model which is in use as the manager closes is unloaded once it's
	// released, and no model is used once it's closed
	assert := assert.New(t)
	e := &test.Engine{Kind: schema.EngineLlamaCpp}
	srv, manager := server(t), loadManager(t, e)
	model, err := manager.DownloadModel(context.Background(), srv.URL+"/org/repo/stories-Q8_0.gguf", nil)
	require.NoError(t, err)

	err = manager.WithModel(context.Background(), model.Path, func(llama.Instance) error {
		assert.NoError(manager.Close())
		assert.Zero(e.Unloads(), "in use")
		return nil
	})
	require.NoError(t, err)
	assert.Equal(1, e.Unloads())
	err = manager.WithModel(context.Background(), model.Path, func(llama.Instance) error { return nil })
	assert.ErrorIs(err, llama.ErrConflict)
}

func Test_WithVoice_001(t *testing.T) {
	// A voice's clip is used, and isn't deleted while it's in use
	assert := assert.New(t)
	manager := test.NewManager(t)
	data, err := os.ReadFile(test.Testdata("jfk.wav"))
	require.NoError(t, err)
	_, err = manager.CreateVoice(context.Background(), "jfk", schema.VoiceMeta{Transcript: "ask not", Language: "en"}, bytes.NewReader(data))
	require.NoError(t, err)

	err = manager.WithVoice(context.Background(), "Jfk", func(clip llama.VoiceClip) error {
		assert.Equal("jfk", clip.Name)
		assert.Equal("ask not", clip.Transcript)
		assert.Equal("en", clip.Language)
		clipData, err := os.ReadFile(clip.Path)
		assert.NoError(err)
		assert.Equal(data, clipData)
		_, err = manager.DeleteVoice(context.Background(), "jfk")
		assert.ErrorIs(err, llama.ErrConflict, "in use")
		_, err = manager.DeleteVoice(context.Background(), "JFK")
		assert.ErrorIs(err, llama.ErrConflict, "in use, as names ignore case")
		return nil
	})
	require.NoError(t, err)
	_, err = manager.DeleteVoice(context.Background(), "jfk")
	assert.NoError(err, "released")

	called := false
	err = manager.WithVoice(context.Background(), "jfk", func(llama.VoiceClip) error {
		called = true
		return nil
	})
	assert.ErrorIs(err, llama.ErrNotFound)
	assert.False(called)
}
