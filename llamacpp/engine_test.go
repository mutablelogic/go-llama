package llamacpp_test

import (
	"context"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	llamacpp "github.com/mutablelogic/go-llama/llamacpp"
	assert "github.com/stretchr/testify/assert"
	sdktrace "go.opentelemetry.io/otel/sdk/trace"
	tracetest "go.opentelemetry.io/otel/sdk/trace/tracetest"
)

func Test_Engine_001(t *testing.T) {
	// The engine's name is the Engine of its models, and it doesn't load
	// a model without a model file
	assert := assert.New(t)
	engine, err := llamacpp.New()
	if err != nil {
		t.Fatal(err)
	}
	assert.Equal(schema.EngineLlamaCpp, engine.Name())
	_, err = engine.Load(context.Background(), &schema.Model{Path: "org/repo/x", Files: []schema.ModelFile{{Name: "ggml-silero.bin", Type: schema.FileVAD}}}, "../testdata")
	assert.ErrorIs(err, llama.ErrNotImplemented)
}

func Test_Engine_002(t *testing.T) {
	// A file which isn't there isn't loaded
	engine, err := llamacpp.New()
	if err != nil {
		t.Fatal(err)
	}
	_, err = engine.Load(context.Background(), &schema.Model{Path: "org/repo/x", Files: []schema.ModelFile{{Name: "missing.bin", Type: schema.FileModel}}}, t.TempDir())
	assert.Error(t, err)
}

func Test_Engine_003(t *testing.T) {
	// A model is loaded, with a span, and unloaded
	assert := assert.New(t)
	model := &schema.Model{Path: "org/repo/stories", Files: []schema.ModelFile{{Name: "stories260K.gguf", Type: schema.FileModel}}}
	recorder := tracetest.NewSpanRecorder()
	provider := sdktrace.NewTracerProvider(sdktrace.WithSpanProcessor(recorder))
	engine, err := llamacpp.New(llamacpp.WithTracer(provider.Tracer("test")))
	if err != nil {
		t.Fatal(err)
	}
	instance, err := engine.Load(context.Background(), model, "../testdata")
	if assert.NoError(err) {
		assert.NoError(instance.Close())
		assert.NoError(instance.Close())
	}
	if spans := recorder.Ended(); assert.Len(spans, 1) {
		assert.Equal("llamacpp.Load", spans[0].Name())
	}
}
