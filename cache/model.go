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
	llama "github.com/mutablelogic/go-llama"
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
// the file downloads. When the model is already in the cache, from the same
// URL, it's returned, and while another call downloads it, this call waits
// for it. A download which fails is resumed by the next, when the server
// gives the file a strong ETag; Run removes those not resumed. A file is
// added to the model's other files, such as the parts of a split model, with
// its type from the common models, or as a model. Returns
// ErrInvalidArgument when the URL isn't one of these, or the model's file is
// in the cache from another URL.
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

	// Wait for any other download of the model
	unlock, err := m.locks.lock(ctx, src.path())
	if err != nil {
		return nil, err
	}
	defer unlock()

	// Return the model when the file is already in the cache, from the same
	// URL, or refuse to replace it with a file from another URL. The file's
	// type is the common model's, when it's one.
	existing, err := m.GetModel(ctx, src.path())
	if err != nil && !errors.Is(err, llama.ErrNotFound) {
		return nil, err
	}
	if existing != nil && existing.Status != schema.ModelAvailable {
		for _, file := range existing.Files {
			switch {
			case file.Name != src.file:
				continue
			case file.URL != "" && file.URL != src.url.String():
				return nil, llama.ErrInvalidArgument.Withf("%s: already in the cache, from %q", existing.Path, file.URL)
			default:
				return existing, nil
			}
		}
	}
	fileType := commonFileType(src)

	// Download the file
	size, err := m.download(ctx, src, dir, fn)
	if err != nil {
		return nil, err
	}

	// Add the file to the model's manifest, or write a new one
	m.mu.RLock()
	model, err := m.readManifest(dir)
	m.mu.RUnlock()
	if err != nil {
		model = &schema.Model{
			Repo:      src.repo,
			Variant:   src.variant,
			CreatedAt: time.Now().UTC().Truncate(time.Second),
		}
	}
	model.Path, model.Status = src.path(), ""
	model.Files = slices.DeleteFunc(model.Files, func(file schema.ModelFile) bool {
		return file.Name == src.file
	})
	model.Files = append(model.Files, schema.ModelFile{Name: src.file, Size: size, Type: fileType, URL: src.url.String()})
	if model.Family == "" && fileType == schema.FileModel {
		model.Family = ggufFamily(filepath.Join(dir, src.file))
	}
	if err := m.writeManifest(dir, model); err != nil {
		return nil, err
	}

	// Return the model, with what's known of it from the common models
	return m.GetModel(ctx, model.Path)
}

// GetModel returns the model at the path, which is its directory relative
// to the cache's directory: the model in the cache, or else the common model,
// which is available to download. Returns ErrNotFound when it's neither.
func (m *Manager) GetModel(ctx context.Context, path string) (_ *schema.Model, err error) {
	_, endSpan := otel.StartSpan(m.tracer, ctx, "cache.GetModel",
		attribute.String("arg.path", path),
	)
	defer func() { endSpan(err) }()

	// Check the path is a directory within the cache
	if !validPath(path) {
		return nil, llama.ErrInvalidArgument.Withf("invalid path: %q", path)
	}

	// The common models
	common, err := catalogue()
	if err != nil {
		return nil, err
	}

	// The model in the cache, or else the common model
	m.mu.RLock()
	model, err := m.readManifest(filepath.Join(m.path, filepath.FromSlash(path)))
	m.mu.RUnlock()
	switch {
	case err == nil:
		withCommon(model, common[model.Path])
		return model, nil
	case !errors.Is(err, fs.ErrNotExist):
		return nil, err
	case common[path] != nil:
		return common[path], nil
	default:
		return nil, llama.ErrNotFound.Withf("model: %q", path)
	}
}

// DeleteModel removes the model at the path from the cache, and returns it,
// as it was. It waits for any download of the model. The model's directory
// is removed when it's empty, but not other models in it. Returns
// ErrNotFound when the model isn't in the cache.
func (m *Manager) DeleteModel(ctx context.Context, path string) (_ *schema.Model, err error) {
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "cache.DeleteModel",
		attribute.String("arg.path", path),
	)
	defer func() { endSpan(err) }()

	// Wait for any download of the model, even its first, which has no
	// manifest until it's done
	if !validPath(path) {
		return nil, llama.ErrInvalidArgument.Withf("invalid path: %q", path)
	}
	unlock, err := m.locks.lock(ctx, path)
	if err != nil {
		return nil, err
	}
	defer unlock()

	// Get the model, as any download left it
	model, err := m.GetModel(ctx, path)
	if err != nil {
		return nil, err
	} else if model.Status == schema.ModelAvailable {
		return nil, llama.ErrNotFound.Withf("model not in the cache: %q", path)
	}

	// Remove the manifest first, so the model isn't listed as it's removed,
	// then its files, and any partial downloads of them
	dir := filepath.Join(m.path, filepath.FromSlash(model.Path))
	if err := m.removeFile(filepath.Join(dir, manifestFile)); err != nil {
		return nil, err
	}
	var result error
	for _, file := range model.Files {
		for _, name := range []string{file.Name, "." + file.Name + partSuffix, "." + file.Name + partSuffix + metaSuffix} {
			if err := os.Remove(filepath.Join(dir, name)); err != nil && !errors.Is(err, fs.ErrNotExist) {
				result = errors.Join(result, err)
			}
		}
	}
	if result != nil {
		return nil, result
	}
	m.removeEmpty(dir)

	// Return the model, as it was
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
		withCommon(model, common[model.Path])
		delete(common, model.Path)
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

// readManifest returns the model in the directory, from its manifest, as
// cached, with its path relative to the cache's directory
func (m *Manager) readManifest(dir string) (*schema.Model, error) {
	data, err := os.ReadFile(filepath.Join(dir, manifestFile))
	if err != nil {
		return nil, err
	}
	var model schema.Model
	if err := json.Unmarshal(data, &model); err != nil {
		return nil, llama.ErrInvalidModel.Withf("%s: %v", manifestFile, err)
	}
	rel, err := filepath.Rel(m.path, dir)
	if err != nil {
		return nil, err
	}
	model.Path = filepath.ToSlash(rel)
	model.Status = schema.ModelCached
	return &model, nil
}

// commonFileType returns the type of the source's file, from the common
// models, or that it's a model, when it isn't one of theirs
func commonFileType(src *source) schema.FileType {
	if common, err := catalogue(); err == nil {
		if model, exists := common[src.path()]; exists {
			for _, file := range model.Files {
				if file.Name == src.file {
					return file.Type
				}
			}
		}
	}
	return schema.FileModel
}

// withCommon sets a cached model's description and capabilities from the
// common model, when it's one and they aren't set, and its family, which is
// the common model's rather than the one in its file
func withCommon(model, common *schema.Model) {
	if common == nil {
		return
	}
	if model.Description == "" {
		model.Description = common.Description
	}
	if common.Family != "" {
		model.Family = common.Family
	}
	if len(model.Capabilities) == 0 {
		model.Capabilities = common.Capabilities
	}
}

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
			if path != m.path && (strings.HasPrefix(d.Name(), ".") || path == filepath.Join(m.path, voicesDir)) {
				return fs.SkipDir
			}
			return nil
		}
		if d.Name() != manifestFile {
			return nil
		}
		if model, err := m.readManifest(filepath.Dir(path)); err == nil {
			result = append(result, model)
		}
		return nil
	})
	return result, err
}

// writeManifest writes the model to its directory's manifest
func (m *Manager) writeManifest(dir string, model *schema.Model) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	return writeJSON(filepath.Join(dir, manifestFile), model)
}

// removeFile removes a file, such as a manifest, holding the manager's lock
func (m *Manager) removeFile(path string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	return os.Remove(path)
}

// removeEmpty removes the directory, and its parents, while they're empty,
// up to the cache's directory
func (m *Manager) removeEmpty(dir string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for dir != m.path && strings.HasPrefix(dir, m.path+string(filepath.Separator)) {
		if os.Remove(dir) != nil {
			return
		}
		dir = filepath.Dir(dir)
	}
}

// readJSON reads a JSON file into v
func readJSON(path string, v any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, v)
}

// writeJSON writes v to a JSON file, replacing it once it's written, so it's
// never read part written
func writeJSON(path string, v any) error {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return writeFile(path, append(data, '\n'))
}

// writeFile writes the data to a file, replacing it once it's written, so
// it's never read part written
func writeFile(path string, data []byte) error {
	f, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".*")
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		os.Remove(f.Name())
		return err
	}
	if err := f.Close(); err != nil {
		os.Remove(f.Name())
		return err
	}
	if err := os.Rename(f.Name(), path); err != nil {
		os.Remove(f.Name())
		return err
	}
	return nil
}
