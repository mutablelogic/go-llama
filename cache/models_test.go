package cache_test

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"
	"time"

	// Packages
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	docs "github.com/mutablelogic/go-llama/docs"
	assert "github.com/stretchr/testify/assert"
)

// commonModel is a model in docs/models.json
type commonModel struct {
	Name         string   `json:"name"`
	Family       string   `json:"family"`
	Group        string   `json:"group"`
	Capabilities []string `json:"capabilities"`
	Description  string   `json:"description"`
	Files        []struct {
		Type schema.FileType `json:"type"`
		URL  string          `json:"url"`
	} `json:"files"`
}

func commonModels(t *testing.T) []commonModel {
	t.Helper()
	var models []commonModel
	if err := json.Unmarshal(docs.Models, &models); err != nil {
		t.Fatal(err)
	}
	return models
}

func Test_Models_001(t *testing.T) {
	// Each common model has a unique name, a description, and files whose
	// URLs are models' URLs
	names := map[string]bool{}
	for _, model := range commonModels(t) {
		t.Run(model.Name, func(t *testing.T) {
			assert := assert.New(t)
			assert.NotEmpty(model.Name)
			assert.False(names[model.Name], "duplicate name")
			names[model.Name] = true
			assert.NotEmpty(model.Family)
			assert.NotEmpty(model.Group)
			assert.NotEmpty(model.Capabilities)
			assert.NotEmpty(model.Description)
			if assert.NotEmpty(model.Files) {
				assert.Contains([]schema.FileType{schema.FileModel, schema.FileVAD}, model.Files[0].Type, "the first file is the model")
			}
			for _, file := range model.Files {
				assert.Contains([]schema.FileType{schema.FileModel, schema.FileMMProj, schema.FileVoice, schema.FileVAD}, file.Type)
				_, err := cache.ParseSource(file.URL)
				assert.NoError(err, file.URL)
			}
		})
	}
}

func Test_Models_002(t *testing.T) {
	// Each common model's files exist
	if testing.Short() {
		t.Skip("skipping requests in short mode")
	}
	client := &http.Client{Timeout: 30 * time.Second}
	for _, model := range commonModels(t) {
		for _, file := range model.Files {
			t.Run(file.URL, func(t *testing.T) {
				req, err := http.NewRequestWithContext(context.Background(), http.MethodHead, file.URL, nil)
				if err != nil {
					t.Fatal(err)
				}
				resp, err := client.Do(req)
				if err != nil {
					t.Fatal(err)
				}
				resp.Body.Close()
				assert.Equal(t, http.StatusOK, resp.StatusCode)
			})
		}
	}
}
