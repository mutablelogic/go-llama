package inference

import (
	"context"
	"log/slog"
)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Run runs the tasks, at most the concurrency of them at once, until the
// context is done, logging each which finishes with the logger, or not when
// it's nil. The cache runs on its own: see cache.Manager.Run.
func (m *Manager) Run(ctx context.Context, logger *slog.Logger) error {
	return m.tasks.Run(ctx, logger)
}
