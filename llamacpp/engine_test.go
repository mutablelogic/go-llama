package llamacpp_test

import (
	"context"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	llamacpp "github.com/mutablelogic/go-llama/llamacpp"
	assert "github.com/stretchr/testify/assert"
)

func Test_Engine_001(t *testing.T) {
	// The engine's name is the Engine of its models, and it doesn't load
	// a model without a model file
	assert := assert.New(t)
	engine := llamacpp.New()
	assert.Equal(schema.EngineLlamaCpp, engine.Name())
	_, err := engine.Load(context.Background(), &schema.Model{Path: "org/repo/x", Files: []schema.ModelFile{{Name: "ggml-silero.bin", Type: schema.FileVAD}}}, "../testdata")
	assert.ErrorIs(err, llama.ErrNotImplemented)
}

func Test_Engine_002(t *testing.T) {
	// A file which isn't there isn't loaded
	_, err := llamacpp.New().Load(context.Background(), &schema.Model{Path: "org/repo/x", Files: []schema.ModelFile{{Name: "missing.bin", Type: schema.FileModel}}}, t.TempDir())
	assert.Error(t, err)
}

func Test_Engine_003(t *testing.T) {
	// A model is loaded, and unloaded
	assert := assert.New(t)
	model := &schema.Model{Path: "org/repo/stories", Files: []schema.ModelFile{{Name: "stories260K.gguf", Type: schema.FileModel}}}
	instance, err := llamacpp.New().Load(context.Background(), model, "../testdata")
	if assert.NoError(err) {
		assert.NoError(instance.Close())
		assert.NoError(instance.Close())
	}
}
