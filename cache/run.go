package cache

import (
	"context"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	// Packages
	llama "github.com/mutablelogic/go-llama"
)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

const (
	// PruneInterval is how often Run prunes the cache
	PruneInterval = time.Hour

	// UnloadInterval is how often Run unloads the models which have been
	// idle for longer than their keep-alive
	UnloadInterval = 10 * time.Second

	// PartialRetention is how long a partial download is kept, to resume
	PartialRetention = 7 * 24 * time.Hour

	// tempRetention is how long a temporary file is kept, which is one a
	// write left, such as when the process stopped
	tempRetention = time.Hour
)

var (
	// rePartial matches a partial download, and where it's from
	rePartial = regexp.MustCompile(`^\..+` + regexp.QuoteMeta(partSuffix) + `(` + regexp.QuoteMeta(metaSuffix) + `)?$`)

	// reTemp matches a temporary file, which os.CreateTemp names with
	// digits after the pattern
	reTemp = regexp.MustCompile(`^\..+\.\d+$`)
)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Run prunes the cache when it starts, and every PruneInterval, and unloads
// the models which have been idle for longer than their keep-alive every
// UnloadInterval, until the context is cancelled, when it returns nil.
// Errors, and the models unloaded, are logged with the logger, or aren't
// when it's nil. Returns ErrConflict when it's running already.
func (m *Manager) Run(ctx context.Context, logger *slog.Logger) error {
	if logger == nil {
		logger = slog.New(slog.DiscardHandler)
	}
	if !m.running.CompareAndSwap(false, true) {
		return llama.ErrConflict.With("cache is running already")
	}
	defer m.running.Store(false)
	prune := time.NewTicker(PruneInterval)
	defer prune.Stop()
	unload := time.NewTicker(UnloadInterval)
	defer unload.Stop()
	for {
		if err := m.prune(ctx, time.Now()); err != nil {
			logger.ErrorContext(ctx, "pruning the cache", "error", err.Error())
		}
	idle:
		for {
			select {
			case <-ctx.Done():
				return nil
			case <-prune.C:
				break idle
			case now := <-unload.C:
				paths, err := m.unloadIdle(now)
				for _, path := range paths {
					logger.InfoContext(ctx, "unloaded idle model", "path", path)
				}
				if err != nil {
					logger.ErrorContext(ctx, "unloading idle models", "error", err.Error())
				}
			}
		}
	}
}

// Running returns true while the cache runs, once Run, which is started in
// a goroutine, has started, and until it stops
func (m *Manager) Running() bool {
	return m.running.Load()
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// prune removes, as of now, the partial downloads older than
// PartialRetention, the temporary files older than tempRetention, and the
// empty directories, except those of models which are downloading
func (m *Manager) prune(ctx context.Context, now time.Time) error {
	var dirs []string
	err := filepath.WalkDir(m.path, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		name := d.Name()
		if d.IsDir() {
			if path == m.path {
				return nil
			}
			if strings.HasPrefix(name, ".") {
				return fs.SkipDir
			}
			dirs = append(dirs, path)
			return nil
		}

		// Only the files the cache writes: partial downloads, and temporary
		// files, not in the cache's directory
		var retention time.Duration
		switch {
		case filepath.Dir(path) == m.path:
			return nil
		case rePartial.MatchString(name):
			retention = PartialRetention
		case reTemp.MatchString(name):
			retention = tempRetention
		default:
			return nil
		}
		info, err := d.Info()
		if err != nil || now.Sub(info.ModTime()) < retention {
			return nil
		}

		// Not while the model is downloading
		rel, err := filepath.Rel(m.path, filepath.Dir(path))
		if err != nil {
			return err
		}
		if unlock, ok := m.locks.tryLock(filepath.ToSlash(rel)); ok {
			os.Remove(path)
			unlock()
		}
		return nil
	})
	if err != nil {
		return err
	}

	// Remove the empty directories, deepest first, but not of models which
	// are downloading, holding the manager's lock, so a download doesn't
	// make one as it's removed
	slices.Reverse(dirs)
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, dir := range dirs {
		rel, err := filepath.Rel(m.path, dir)
		if err != nil {
			return err
		}
		if unlock, ok := m.locks.tryLock(filepath.ToSlash(rel)); ok {
			os.Remove(dir)
			unlock()
		}
	}
	return nil
}
