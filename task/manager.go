package task

import (
	"context"
	"slices"
	"sync"
	"time"

	// Packages
	uuid "github.com/google/uuid"
	otel "github.com/mutablelogic/go-client/pkg/otel"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/task/schema"
	attribute "go.opentelemetry.io/otel/attribute"
	trace "go.opentelemetry.io/otel/trace"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Manager queues tasks, and runs them in a pool, which runs at most a
// number of them at once, in the order they're added, while Run runs. It's
// safe to use concurrently.
type Manager struct {
	opt

	// mu guards everything below, and the entries, and events are sent
	// while it's held, so each task's events arrive in order
	mu      sync.Mutex
	cond    *sync.Cond // signalled when a task is queued, or the manager closes
	state   state
	runCtx  context.Context
	stopped chan struct{} // closed once Run returns
	tasks   map[uuid.UUID]*entry
	order   []uuid.UUID // the tasks, in the order they were added
	queue   []*entry    // the queued tasks, in the order they were added
	subs    map[*subscriber]struct{}
}

// entry is a task, and what the manager knows of it
type entry struct {
	task      Task
	status    schema.Task
	span      trace.SpanContext  // of the span which added the task
	cancel    context.CancelFunc // cancels the task, while it runs
	cancelled bool               // the task was cancelled while it ran
	done      chan struct{}      // closed once the task finishes
}

// subscriber is a function which is called with each event
type subscriber struct {
	fn func(schema.Event)
}

type state int

const (
	stateNew state = iota
	stateRunning
	stateClosed
)

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// New returns a manager with the options, which queues tasks, and runs them
// once Run does
func New(opts ...Opt) (*Manager, error) {
	m := &Manager{
		stopped: make(chan struct{}),
		tasks:   make(map[uuid.UUID]*entry),
		subs:    make(map[*subscriber]struct{}),
	}
	if err := m.apply(opts); err != nil {
		return nil, err
	}
	m.cond = sync.NewCond(&m.mu)
	return m, nil
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Add queues the task, which runs once the pool has room, and returns it.
// Returns ErrConflict when the manager has stopped running.
func (m *Manager) Add(ctx context.Context, task Task) (_ *schema.Task, err error) {
	if task == nil {
		return nil, llama.ErrInvalidArgument.With("no task")
	}
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "task.Add", attribute.String("arg.kind", task.Kind()))
	defer func() { endSpan(err) }()

	m.mu.Lock()
	defer m.mu.Unlock()
	if m.state == stateClosed {
		return nil, llama.ErrConflict.With("the task manager has stopped")
	}
	e := &entry{
		task: task,
		status: schema.Task{
			ID:       uuid.New(),
			Kind:     task.Kind(),
			State:    schema.StateQueued,
			QueuedAt: time.Now().UTC(),
		},
		span: trace.SpanContextFromContext(ctx),
		done: make(chan struct{}),
	}
	m.tasks[e.status.ID] = e
	m.order = append(m.order, e.status.ID)
	m.queue = append(m.queue, e)
	m.emit(schema.EventQueued, e)
	m.cond.Signal()
	return e.snapshot(), nil
}

// Get returns the task, or ErrNotFound
func (m *Manager) Get(id uuid.UUID) (*schema.Task, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, err := m.entry(id)
	if err != nil {
		return nil, err
	}
	return e.snapshot(), nil
}

// List returns the tasks which match the request, in the order they were
// added
func (m *Manager) List(req schema.TaskListRequest) (*schema.TaskList, error) {
	if req.State != "" && !req.State.Valid() {
		return nil, llama.ErrInvalidArgument.Withf("invalid state %q", req.State)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	result := &schema.TaskList{TaskListRequest: req, Body: []*schema.Task{}}
	for _, id := range m.order {
		e := m.tasks[id]
		if (req.State != "" && e.status.State != req.State) || (req.Kind != "" && e.status.Kind != req.Kind) {
			continue
		}
		result.Count++
		if result.Count <= req.Offset || (req.Limit != nil && uint64(len(result.Body)) >= *req.Limit) {
			continue
		}
		result.Body = append(result.Body, e.snapshot())
	}
	return result, nil
}

// Cancel cancels the task: a queued task is cancelled at once, and a
// running task once it returns, as its context is cancelled. A finished
// task isn't changed. Returns the task, or ErrNotFound.
func (m *Manager) Cancel(id uuid.UUID) (*schema.Task, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, err := m.entry(id)
	if err != nil {
		return nil, err
	}
	switch e.status.State {
	case schema.StateQueued:
		m.queue = slices.DeleteFunc(m.queue, func(other *entry) bool { return other == e })
		m.finish(e, schema.StateCancelled, nil)
	case schema.StateRunning:
		e.cancelled = true
		e.cancel()
	}
	return e.snapshot(), nil
}

// Wait waits for the task to finish, or the context to be done, and returns
// the task, or ErrNotFound
func (m *Manager) Wait(ctx context.Context, id uuid.UUID) (*schema.Task, error) {
	m.mu.Lock()
	e, err := m.entry(id)
	m.mu.Unlock()
	if err != nil {
		return nil, err
	}
	select {
	case <-e.done:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return e.snapshot(), nil
}

// Remove removes the task, which has finished, and returns it. Returns
// ErrNotFound, or ErrConflict when it hasn't finished.
func (m *Manager) Remove(id uuid.UUID) (*schema.Task, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	e, err := m.entry(id)
	if err != nil {
		return nil, err
	} else if !e.status.State.Finished() {
		return nil, llama.ErrConflict.Withf("task %v is %v", id, e.status.State)
	}
	delete(m.tasks, id)
	m.order = slices.DeleteFunc(m.order, func(other uuid.UUID) bool { return other == id })
	m.emit(schema.EventRemoved, e)
	return e.snapshot(), nil
}

// Subscribe calls the function with each event, until the context is done,
// or the manager stops running. The function is called while the manager
// is locked, so it mustn't block, or call the manager.
func (m *Manager) Subscribe(ctx context.Context, fn func(schema.Event)) error {
	sub := &subscriber{fn: fn}
	m.mu.Lock()
	m.subs[sub] = struct{}{}
	m.mu.Unlock()
	defer func() {
		m.mu.Lock()
		delete(m.subs, sub)
		m.mu.Unlock()
	}()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-m.stopped:
		return nil
	}
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// update changes the task, while it runs, and sends the event
func (m *Manager) update(e *entry, name schema.EventName, fn func(*schema.Task)) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if e.status.State != schema.StateRunning {
		return
	}
	fn(&e.status)
	m.emit(name, e)
}

// finish sets how the task finished, which the caller holds the lock for
func (m *Manager) finish(e *entry, state schema.State, err error) {
	e.status.State = state
	e.status.FinishedAt = time.Now().UTC()
	if err != nil {
		e.status.Error = err.Error()
	}
	close(e.done)
	m.emit(schema.EventFinished, e)
}

// emit sends the event to each subscriber, which the caller holds the lock
// for
func (m *Manager) emit(name schema.EventName, e *entry) {
	if len(m.subs) == 0 {
		return
	}
	event := schema.Event{Name: name, Task: *e.snapshot()}
	for sub := range m.subs {
		sub.fn(event)
	}
}

// entry returns the task, or ErrNotFound, which the caller holds the lock
// for
func (m *Manager) entry(id uuid.UUID) (*entry, error) {
	if e, exists := m.tasks[id]; exists {
		return e, nil
	}
	return nil, llama.ErrNotFound.Withf("task %v", id)
}

// snapshot returns a copy of the task, which the caller holds the lock for
func (e *entry) snapshot() *schema.Task {
	status := e.status
	if status.Progress != nil {
		progress := *status.Progress
		status.Progress = &progress
	}
	return &status
}
