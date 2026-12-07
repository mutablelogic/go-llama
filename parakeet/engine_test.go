package parakeet_test

import (
	"context"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	parakeet "github.com/mutablelogic/go-llama/parakeet"
	assert "github.com/stretchr/testify/assert"
)

func Test_Engine_001(t *testing.T) {
	// The engine's name is the Engine of its models, and it doesn't load
	// a model without a model file
	assert := assert.New(t)
	engine, err := parakeet.New()
	if err != nil {
		t.Fatal(err)
	}
	assert.Equal(schema.EngineParakeet, engine.Name())
	_, err = engine.Load(context.Background(), &schema.Model{Path: "org/repo/x", Files: []schema.ModelFile{{Name: "ggml-silero.bin", Type: schema.FileVAD}}}, "../testdata")
	assert.ErrorIs(err, llama.ErrNotImplemented)
}

func Test_Engine_002(t *testing.T) {
	// A file which isn't there isn't loaded
	engine, err := parakeet.New()
	if err != nil {
		t.Fatal(err)
	}
	_, err = engine.Load(context.Background(), &schema.Model{Path: "org/repo/x", Files: []schema.ModelFile{{Name: "missing.bin", Type: schema.FileModel}}}, t.TempDir())
	assert.Error(t, err)
}
