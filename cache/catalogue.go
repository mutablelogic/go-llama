package cache

import (
	"encoding/json"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	docs "github.com/mutablelogic/go-llama/docs"
)

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// catalogue returns the common models in docs/models.json, keyed by their
// directory in the cache, which is where their first file goes
func catalogue() (map[string]*schema.Model, error) {
	models, err := commonModels()
	if err != nil {
		return nil, err
	}
	result := make(map[string]*schema.Model, len(models))
	for _, model := range models {
		result[model.Path] = model
	}
	return result, nil
}

// commonModels returns the common models in docs/models.json
func commonModels() ([]*schema.Model, error) {
	var models []*schema.Model
	if err := json.Unmarshal(docs.Models, &models); err != nil {
		return nil, err
	}
	for _, model := range models {
		if err := fromCatalogue(model); err != nil {
			return nil, err
		}
	}
	return models, nil
}

// fromCatalogue sets a common model's path, repository, variant, status and
// file names from its files' URLs
func fromCatalogue(model *schema.Model) error {
	model.Status = schema.ModelAvailable
	if len(model.Files) == 0 {
		return llama.ErrInvalidModel.Withf("%s: no files", model.Family)
	}
	for i := range model.Files {
		src, err := parseSource(model.Files[i].URL)
		if err != nil {
			return err
		}
		if i == 0 {
			model.Path, model.Repo, model.Variant = src.path(), src.repo, src.variant
		}
		model.Files[i].Name = src.file
	}
	return nil
}
