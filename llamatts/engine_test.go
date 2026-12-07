package llamatts_test

import (
	"context"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	llamatts "github.com/mutablelogic/go-llama/llamatts"
	assert "github.com/stretchr/testify/assert"
)

func Test_Engine_001(t *testing.T) {
	// The engine's name is the Engine of its models, and it doesn't load
	// a model without an mmproj
	assert := assert.New(t)
	engine, err := llamatts.New()
	if err != nil {
		t.Fatal(err)
	}
	assert.Equal(schema.EngineLlamaTTS, engine.Name())
	_, err = engine.Load(context.Background(), &schema.Model{Path: "org/repo/x", Files: []schema.ModelFile{{Name: "stories260K.gguf", Type: schema.FileModel}}}, "../testdata")
	assert.ErrorIs(err, llama.ErrNotImplemented)
}

func Test_Engine_002(t *testing.T) {
	// A file which isn't there isn't loaded
	engine, err := llamatts.New()
	if err != nil {
		t.Fatal(err)
	}
	_, err = engine.Load(context.Background(), &schema.Model{Path: "org/repo/x", Files: []schema.ModelFile{{Name: "missing.gguf", Type: schema.FileModel}, {Name: "mmproj-missing.gguf", Type: schema.FileMMProj}}}, t.TempDir())
	assert.Error(t, err)
}
