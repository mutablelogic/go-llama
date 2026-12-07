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

// DownloadModel downloads a model into the cache, and returns it. The name is
// the URL of a file: hf://org/repo[@branch]/path/file, a Hugging Face URL of
// a file, or any other http or https URL of a file; or the path of a common
// model. A common model, or the URL of any of its files, such as its mmproj,
// loads all its files into its directory. Another URL loads its file, which
// is a model, into the directory of the repository, and the file's name
// without its extension, adding it to the model's other files, such as the
// parts of a split model.
//
// The progress function, when it isn't nil, is called as each file
// downloads. The files already in the cache aren't downloaded again, and
// while another call downloads the model, this call waits for it. A download
// which fails is resumed by the next, when the server gives the file a
// strong ETag; Run removes those not resumed. Returns ErrInvalidArgument
// when the name isn't one of these, or a file is in the cache from another
// URL, and ErrNotFound when it's a path which isn't a common model's.
func (m *Manager) DownloadModel(ctx context.Context, name string, fn ProgressFn) (_ *schema.Model, err error) {
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "cache.DownloadModel",
		attribute.String("arg.name", name),
	)
	defer func() { endSpan(err) }()

	// The model's directory, and its files
	path, files, common, err := resolve(name)
	if err != nil {
		return nil, err
	}
	dir := filepath.Join(m.path, filepath.FromSlash(path))

	// Wait for any other download of the model
	unlock, err := m.locks.lock(ctx, path)
	if err != nil {
		return nil, err
	}
	defer unlock()

	// The model's manifest, or a new one when there's none, but not when
	// it can't be read, as its files would be replaced
	m.mu.RLock()
	model, err := m.readManifest(dir)
	m.mu.RUnlock()
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	} else if err != nil {
		model = &schema.Model{
			Repo:      files[0].src.repo,
			Variant:   files[0].src.variant,
			CreatedAt: time.Now().UTC().Truncate(time.Second),
		}
	}
	engine := model.Engine
	if common != nil {
		model.Engine = common.Engine
	}
	model.Path, model.Status = path, ""

	// Download the files which aren't in the cache, refusing to replace one
	// from another URL, and add each to the manifest once it's downloaded
	for _, file := range files {
		if i := slices.IndexFunc(model.Files, func(f schema.ModelFile) bool { return f.Name == file.src.file }); i >= 0 {
			if url := model.Files[i].URL; url != "" && url != file.src.url.String() {
				return nil, llama.ErrInvalidArgument.Withf("%s: %s is already in the cache, from %q", path, file.src.file, url)
			}
			continue
		}
		size, err := m.download(ctx, file.src, dir, fn)
		if err != nil {
			return nil, err
		}
		model.Files = append(model.Files, schema.ModelFile{Name: file.src.file, Size: size, Type: file.kind, URL: file.src.url.String()})
		if file.kind == schema.FileModel {
			family, isGGUF := ggufFamily(filepath.Join(dir, file.src.file))
			if model.Family == "" {
				model.Family = family
			}
			if model.Engine == "" {
				model.Engine = detectEngine(isGGUF)
			}
		}
		if err := m.writeManifest(dir, model); err != nil {
			return nil, err
		}
		engine = model.Engine
	}

	// A model cached without an engine gets one from its model file, and a
	// common model's engine replaces the one in the manifest
	if model.Engine == "" {
		if file := model.File(schema.FileModel); file != nil {
			_, isGGUF := ggufFamily(filepath.Join(dir, file.Name))
			model.Engine = detectEngine(isGGUF)
		}
	}
	if model.Engine != engine {
		if err := m.writeManifest(dir, model); err != nil {
			return nil, err
		}
	}

	// Return the model, with what's known of it from the common models
	return m.GetModel(ctx, path)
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
		m.withLoaded(model)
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
// ErrNotFound when the model isn't in the cache, and ErrConflict when it's
// loaded.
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
	} else if model.Status == schema.ModelLoaded {
		return nil, llama.ErrConflict.Withf("model is loaded: %q", path)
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

	// The filters, which must be valid
	switch req.Status {
	case "", schema.ModelAvailable, schema.ModelCached, schema.ModelLoaded:
	default:
		return nil, llama.ErrInvalidArgument.Withf("invalid status: %q", req.Status)
	}
	switch req.Engine {
	case "", schema.EngineLlamaCpp, schema.EngineLlamaTTS, schema.EngineWhisper, schema.EngineParakeet:
	default:
		return nil, llama.ErrInvalidArgument.Withf("invalid engine: %q", req.Engine)
	}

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
		m.withLoaded(model)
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

// withCommon sets a cached model's description and capabilities from the
// common model, when it's one and they aren't set, and its family and
// engine, which are the common model's rather than those from its file
func withCommon(model, common *schema.Model) {
	if common == nil {
		return
	}
	if common.Engine != "" {
		model.Engine = common.Engine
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
	if req.Engine != "" && model.Engine != req.Engine {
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
			if path != m.path && (strings.HasPrefix(d.Name(), ".") || (filepath.Dir(path) == m.path && strings.EqualFold(d.Name(), voicesDir))) {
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
