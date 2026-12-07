package cache

import (
	"context"
	"encoding/json"
	"errors"
	"io/fs"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	// Packages
	otel "github.com/mutablelogic/go-client/pkg/otel"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	attribute "go.opentelemetry.io/otel/attribute"
)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// The file in a model's directory which describes it, which is hidden, so
// it isn't one of the model's files
const manifestFile = ".model.json"

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// LoadModel downloads the model's file at the URL into the cache, and
// returns the model. The URL is hf://org/repo[@branch]/path/file, a Hugging
// Face URL of a file, or any other http or https URL of a file. The model's
// directory is the repository, and its variant, such as a quantization, from
// the file's name. The progress function, when it isn't nil, is called as
// the file downloads. Returns ErrInvalidArgument when the URL isn't one of
// these.
func (m *Manager) LoadModel(ctx context.Context, url string, fn ProgressFn) (_ *schema.Model, err error) {
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "cache.LoadModel",
		attribute.String("arg.url", url),
	)
	defer func() { endSpan(err) }()

	// Where the file is from, and where it goes
	src, err := parseSource(url)
	if err != nil {
		return nil, err
	}
	dir := filepath.Join(m.path, filepath.FromSlash(src.path()))

	// Download the file
	size, err := m.download(ctx, src, dir, fn)
	if err != nil {
		return nil, err
	}

	// Write the model's manifest
	model := &schema.Model{
		Path:    src.path(),
		Repo:    src.repo,
		Variant: src.variant,
		Files: []schema.ModelFile{
			{Name: src.file, Size: size, Type: schema.FileModel, URL: url},
		},
		CreatedAt: time.Now().UTC().Truncate(time.Second),
	}
	if err := m.writeManifest(dir, model); err != nil {
		return nil, err
	}

	// Return success
	return model, nil
}

// ListModels returns the models in the cache, and the common models which
// aren't, sorted by path, which match the request's filters, from its offset
// and at most its limit of them. A cached model which is also a common model
// gets its family, description and capabilities from the common model.
func (m *Manager) ListModels(ctx context.Context, req schema.ModelListRequest) (_ *schema.ModelList, err error) {
	_, endSpan := otel.StartSpan(m.tracer, ctx, "cache.ListModels",
		attribute.String("arg.req", req.String()),
	)
	defer func() { endSpan(err) }()

	// The common models
	common, err := catalogue()
	if err != nil {
		return nil, err
	}

	// The cached models, merged with the common models
	cached, err := m.readManifests()
	if err != nil {
		return nil, err
	}
	models := make([]*schema.Model, 0, len(cached)+len(common))
	for _, model := range cached {
		model.Status = schema.ModelCached
		if c, exists := common[model.Path]; exists {
			if model.Description == "" {
				model.Description = c.Description
			}
			if model.Family == "" {
				model.Family = c.Family
			}
			if len(model.Capabilities) == 0 {
				model.Capabilities = c.Capabilities
			}
			delete(common, model.Path)
		}
		models = append(models, model)
	}

	// The common models which aren't cached
	for _, model := range common {
		models = append(models, model)
	}

	// Filter, and sort by path
	models = slices.DeleteFunc(models, func(model *schema.Model) bool {
		return !matchModel(model, req)
	})
	slices.SortFunc(models, func(a, b *schema.Model) int {
		return strings.Compare(a.Path, b.Path)
	})

	// Return the models from the offset, up to the limit
	response := &schema.ModelList{ModelListRequest: req, Count: uint64(len(models))}
	start := min(req.Offset, response.Count)
	end := response.Count
	if req.Limit != nil && *req.Limit < end-start {
		end = start + *req.Limit
	}
	response.Body = models[start:end]

	// Return success
	return response, nil
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// matchModel returns true when the model matches every filter of the request
func matchModel(model *schema.Model, req schema.ModelListRequest) bool {
	if req.Status != "" && model.Status != req.Status {
		return false
	}
	if req.Family != "" && !strings.EqualFold(model.Family, req.Family) {
		return false
	}
	if req.Capability != "" && !slices.Contains(model.Capabilities, req.Capability) {
		return false
	}
	if req.Repo != "" && model.Repo != req.Repo {
		return false
	}
	return true
}

// readManifests returns the models in the cache, from their manifests. The
// path of each is its directory, relative to the cache's directory.
// Unreadable manifests are skipped, as are hidden directories.
func (m *Manager) readManifests() ([]*schema.Model, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	var result []*schema.Model
	err := filepath.WalkDir(m.path, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			if errors.Is(err, fs.ErrPermission) {
				return fs.SkipDir
			}
			return err
		}
		if d.IsDir() {
			if path != m.path && strings.HasPrefix(d.Name(), ".") {
				return fs.SkipDir
			}
			return nil
		}
		if d.Name() != manifestFile {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return nil
		}
		var model schema.Model
		if err := json.Unmarshal(data, &model); err != nil {
			return nil
		}
		rel, err := filepath.Rel(m.path, filepath.Dir(path))
		if err != nil {
			return err
		}
		model.Path = filepath.ToSlash(rel)
		result = append(result, &model)
		return nil
	})
	return result, err
}

// writeManifest writes the model to its directory's manifest, replacing it
// once it's written, so it's never read part written
func (m *Manager) writeManifest(dir string, model *schema.Model) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	data, err := json.MarshalIndent(model, "", "  ")
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(dir, manifestFile+".*")
	if err != nil {
		return err
	}
	if _, err := f.Write(append(data, '\n')); err != nil {
		f.Close()
		os.Remove(f.Name())
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(f.Name())
		return err
	}
	if err := os.Rename(f.Name(), filepath.Join(dir, manifestFile)); err != nil {
		os.Remove(f.Name())
		return err
	}
	return nil
}
