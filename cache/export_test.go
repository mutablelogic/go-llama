package cache

import (
	"context"
	"time"
)

// Source is what parseSource returns, for the tests
type Source struct {
	URL, Repo, Variant, File, Path string
}

// ParseSource parses a model's URL, for the tests
func ParseSource(url string) (*Source, error) {
	src, err := parseSource(url)
	if err != nil {
		return nil, err
	}
	return &Source{URL: src.url.String(), Repo: src.repo, Variant: src.variant, File: src.file, Path: src.path()}, nil
}

// CommonModels returns the common models, for the tests
var CommonModels = commonModels

// Prune prunes the cache as of now, for the tests
func (m *Manager) Prune(now time.Time) error {
	return m.prune(context.Background(), now)
}

// Lock locks a model's path, as a download does, for the tests
func (m *Manager) Lock(path string) func() {
	unlock, err := m.locks.lock(context.Background(), path)
	if err != nil {
		panic(err)
	}
	return unlock
}
