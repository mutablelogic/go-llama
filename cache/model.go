package cache

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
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
			{Name: src.file, Size: size, Type: schema.FileModel},
		},
		CreatedAt: time.Now().UTC().Truncate(time.Second),
	}
	if err := m.writeManifest(dir, model); err != nil {
		return nil, err
	}

	// Return success
	return model, nil
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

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
