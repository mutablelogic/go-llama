package cache

import (
	"encoding/json"
	"strings"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	docs "github.com/mutablelogic/go-llama/docs"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// modelFile is a file of a model to download, and its type
type modelFile struct {
	src  *source
	kind schema.FileType
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// resolve returns the directory of the model to load, and its files, with
// its model first: those of the common model at the path, or with a file at
// the URL, which it returns too, or else the file at the URL, which is a
// model. Returns ErrNotFound when it's a path which isn't a common model's.
func resolve(name string) (string, []modelFile, *schema.Model, error) {
	common, err := commonModels()
	if err != nil {
		return "", nil, nil, err
	}

	// The path of a common model
	if !strings.Contains(name, "://") {
		for _, model := range common {
			if model.Path == name {
				return commonFiles(model)
			}
		}
		return "", nil, nil, llama.ErrNotFound.Withf("not a common model: %q", name)
	}

	// The URL of a common model's file, or of another file
	src, err := parseSource(name)
	if err != nil {
		return "", nil, nil, err
	}
	for _, model := range common {
		for _, file := range model.Files {
			if other, err := parseSource(file.URL); err == nil && other.url.String() == src.url.String() {
				return commonFiles(model)
			}
		}
	}
	return src.path(), []modelFile{{src: src, kind: schema.FileModel}}, nil, nil
}

// commonFiles returns the directory of a common model, its files, and the
// model
func commonFiles(model *schema.Model) (string, []modelFile, *schema.Model, error) {
	files := make([]modelFile, 0, len(model.Files))
	for _, file := range model.Files {
		src, err := parseSource(file.URL)
		if err != nil {
			return "", nil, nil, err
		}
		files = append(files, modelFile{src: src, kind: file.Type})
	}
	return model.Path, files, model, nil
}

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
// file names from its files' URLs. Each common model has an engine and at
// least one file.
func fromCatalogue(model *schema.Model) error {
	model.Status = schema.ModelAvailable
	if len(model.Files) == 0 {
		return llama.ErrInvalidModel.Withf("%s: no files", model.Family)
	} else if model.Engine == "" {
		return llama.ErrInvalidModel.Withf("%s: no engine", model.Family)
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
