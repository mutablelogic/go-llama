package task

import (
	"context"
	"log/slog"
	"sync"
	"time"

	// Packages
	otel "github.com/mutablelogic/go-client/pkg/otel"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/task/schema"
	attribute "go.opentelemetry.io/otel/attribute"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Run runs the queued tasks, and those which are queued later, at most the
// concurrency of them at once, until the context is done. Then the queued
// tasks are cancelled, and the running ones, which it waits for, and no more
// are queued. Each task which finishes is logged with the logger, or isn't
// when it's nil. It runs once, and returns ErrConflict when it's run again.
func (m *Manager) Run(ctx context.Context, logger *slog.Logger) error {
	if logger == nil {
		logger = slog.New(slog.DiscardHandler)
	}
	m.mu.Lock()
	if m.state != stateNew {
		m.mu.Unlock()
		return llama.ErrConflict.With("the task manager has already run")
	}
	m.state, m.runCtx = stateRunning, ctx
	m.mu.Unlock()

	// The pool
	var workers sync.WaitGroup
	for range m.concurrency {
		workers.Go(func() { m.worker(logger) })
	}
	<-ctx.Done()

	// Cancel the queued tasks, and the running ones, whose contexts are
	// already cancelled, as they're the run's, and wait for them to finish
	m.mu.Lock()
	m.state = stateClosed
	for _, e := range m.queue {
		m.finish(e, schema.StateCancelled, nil)
	}
	m.queue = nil
	for _, e := range m.tasks {
		if e.status.State == schema.StateRunning {
			e.cancelled = true
		}
	}
	m.cond.Broadcast()
	m.mu.Unlock()
	workers.Wait()
	return nil
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// worker runs the queued tasks, one at a time, until the manager closes
func (m *Manager) worker(logger *slog.Logger) {
	for {
		m.mu.Lock()
		for len(m.queue) == 0 && m.state == stateRunning {
			m.cond.Wait()
		}
		// Once the run's context is done, the queued tasks are cancelled,
		// rather than started
		if m.state != stateRunning || m.runCtx.Err() != nil {
			m.mu.Unlock()
			return
		}
		// The slot is cleared, so the queue's array doesn't keep the task
		// once it's removed
		e := m.queue[0]
		m.queue[0] = nil
		m.queue = m.queue[1:]
		ctx, cancel := context.WithCancel(m.runCtx)
		e.cancel = cancel
		e.status.State = schema.StateRunning
		e.status.StartedAt = time.Now().UTC()
		m.mu.Unlock()

		m.run(ctx, e, logger)
		cancel()
	}
}

// run runs the task, in a span whose parent is the one which added it, and
// sets how it finished, which is logged
func (m *Manager) run(ctx context.Context, e *entry, logger *slog.Logger) {
	if e.span.IsValid() {
		ctx = trace.ContextWithSpanContext(ctx, e.span)
	}
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "task.Run",
		attribute.String("task.id", e.status.ID.String()),
		attribute.String("task.kind", e.status.Kind),
	)
	err := m.runTask(ctx, e)
	endSpan(err)

	// A task which returns once the manager is stopping, which cancels its
	// context, is cancelled, whether or not it returns an error
	m.mu.Lock()
	switch {
	case e.cancelled, m.runCtx.Err() != nil:
		m.finish(e, schema.StateCancelled, err)
	case err != nil:
		m.finish(e, schema.StateError, err)
	default:
		m.finish(e, schema.StateDone, nil)
	}
	status := e.snapshot()
	m.mu.Unlock()

	// Log how it finished
	attrs := []any{"id", status.ID, "kind", status.Kind, "duration", status.FinishedAt.Sub(status.StartedAt)}
	switch status.State {
	case schema.StateError:
		logger.ErrorContext(ctx, "task failed", append(attrs, "error", status.Error)...)
	case schema.StateCancelled:
		logger.InfoContext(ctx, "task cancelled", attrs...)
	default:
		logger.InfoContext(ctx, "task done", attrs...)
	}
}

// runTask runs the task, returning an error when it panics
func (m *Manager) runTask(ctx context.Context, e *entry) (err error) {
	defer func() {
		if r := recover(); r != nil {
			err = llama.ErrInternal.Withf("task panicked: %v", r)
		}
	}()
	return e.task.Run(llama.TaskContext{
		Context: ctx,
		Progress: func(current, total uint64) {
			m.update(e, func(status *schema.Task) {
				status.Progress = &schema.Progress{Current: current, Total: total}
			})
		},
		Result: func(result any) {
			m.update(e, func(status *schema.Task) {
				status.Result = result
			})
		},
	})
}
