package schema_test

import (
	"encoding/json"
	"testing"
	"time"

	// Packages
	schema "github.com/mutablelogic/go-llama/cache/schema"
	assert "github.com/stretchr/testify/assert"
)

func Test_Model_001(t *testing.T) {
	// The JSON of a model
	assert := assert.New(t)
	model := schema.Model{
		Path:      "org/repo/model.gguf",
		CreatedAt: time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC),
	}
	data, err := json.Marshal(model)
	assert.NoError(err)
	assert.JSONEq(`{"path":"org/repo/model.gguf","created_at":"2026-12-07T12:00:00Z"}`, string(data))
	assert.JSONEq(string(data), model.String())
}

func Test_Model_002(t *testing.T) {
	// A zero time is left out
	assert := assert.New(t)
	data, err := json.Marshal(schema.Model{Path: "model.gguf"})
	assert.NoError(err)
	assert.JSONEq(`{"path":"model.gguf"}`, string(data))
}
