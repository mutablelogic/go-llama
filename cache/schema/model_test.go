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
	// The JSON of a model with its files
	assert := assert.New(t)
	model := schema.Model{
		Path:    "ggml-org/Kokoro-82M-GGUF/Kokoro-82M-Q8_0",
		Repo:    "ggml-org/Kokoro-82M-GGUF",
		Family:  "Kokoro",
		Variant: "Q8_0",
		Files: []schema.ModelFile{
			{Name: "Kokoro-82M-Q8_0.gguf", Size: 100, Type: schema.FileModel},
			{Name: "mmproj-Kokoro-82M-Q8_0.gguf", Size: 200, Type: schema.FileMMProj},
		},
		CreatedAt: time.Date(2026, 12, 7, 12, 0, 0, 0, time.UTC),
	}
	data, err := json.Marshal(model)
	assert.NoError(err)
	assert.JSONEq(`{
		"path": "ggml-org/Kokoro-82M-GGUF/Kokoro-82M-Q8_0",
		"repo": "ggml-org/Kokoro-82M-GGUF",
		"family": "Kokoro",
		"variant": "Q8_0",
		"files": [
			{"name": "Kokoro-82M-Q8_0.gguf", "size": 100, "type": "model"},
			{"name": "mmproj-Kokoro-82M-Q8_0.gguf", "size": 200, "type": "mmproj"}
		],
		"created_at": "2026-12-07T12:00:00Z"
	}`, string(data))
	assert.JSONEq(string(data), model.String())
}

func Test_Model_002(t *testing.T) {
	// Empty fields are left out, except the path
	assert := assert.New(t)
	data, err := json.Marshal(schema.Model{Path: "model"})
	assert.NoError(err)
	assert.JSONEq(`{"path":"model"}`, string(data))
}
