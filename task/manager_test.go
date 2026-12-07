package task_test

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	task "github.com/mutablelogic/go-llama/task"
	schema "github.com/mutablelogic/go-llama/task/schema"
	types "github.com/mutablelogic/go-server/pkg/types"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

const (
	timeout = 5 * time.Second
	tick    = 5 * time.Millisecond
)

// testTask is a task which runs the function
type testTask struct {
	kind string
	run  func(task.Context) error
}

func (t testTask) Kind() string               { return t.kind }
func (t testTask) Run(ctx task.Context) error { return t.run(ctx) }

// blocking returns a task which runs until the channel is closed, or it's
// cancelled
func blocking(release <-chan struct{}) testTask {
	return testTask{kind: "block", run: func(ctx task.Context) error {
		select {
		case <-release:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	}}
}

// run runs the manager until the test ends, and returns a function which
// stops it, and returns what Run returned
func run(t *testing.T, m *task.Manager) func() error {
	t.Helper()
	ctx, cancel := context.WithCancel(context.Background())
	result := make(chan error, 1)
	go func() { result <- m.Run(ctx, nil) }()
	var once sync.Once
	var err error
	stop := func() error {
		once.Do(func() {
			cancel()
			err = <-result
		})
		return err
	}
	t.Cleanup(func() { stop() })
	return stop
}

// newManager returns a running manager with the options
func newManager(t *testing.T, opts ...task.Opt) (*task.Manager, func() error) {
	t.Helper()
	m, err := task.New(opts...)
	require.NoError(t, err)
	return m, run(t, m)
}

// states returns the states of the tasks
func states(t *testing.T, m *task.Manager, tasks ...*schema.Task) []schema.State {
	t.Helper()
	var result []schema.State
	for _, task := range tasks {
		got, err := m.Get(task.ID)
		require.NoError(t, err)
		result = append(result, got.State)
	}
	return result
}

func Test_New_001(t *testing.T) {
	// The concurrency is at least one
	_, err := task.New(task.WithConcurrency(0))
	assert.ErrorIs(t, err, llama.ErrInvalidArgument)
}

func Test_Manager_001(t *testing.T) {
	// At most the concurrency of tasks run at once, in the order they're
	// added, and the rest wait in the queue
	assert := assert.New(t)
	m, _ := newManager(t, task.WithConcurrency(2))
	release := make(chan struct{})
	var tasks []*schema.Task
	for range 4 {
		added, err := m.Add(context.Background(), blocking(release))
		require.NoError(t, err)
		assert.Equal(schema.StateQueued, added.State)
		tasks = append(tasks, added)
	}
	assert.Eventually(func() bool {
		got := states(t, m, tasks...)
		return got[0] == schema.StateRunning && got[1] == schema.StateRunning
	}, timeout, tick)
	time.Sleep(20 * tick)
	assert.Equal([]schema.State{schema.StateRunning, schema.StateRunning, schema.StateQueued, schema.StateQueued}, states(t, m, tasks...))

	close(release)
	for _, added := range tasks {
		done, err := m.Wait(context.Background(), added.ID)
		require.NoError(t, err)
		assert.Equal(schema.StateDone, done.State)
		assert.False(done.StartedAt.IsZero())
		assert.False(done.FinishedAt.Before(done.StartedAt))
	}
}

func Test_Manager_002(t *testing.T) {
	// A task's progress and result are kept, and an error, or a panic, is
	// its error
	assert := assert.New(t)
	m, _ := newManager(t)

	added, err := m.Add(context.Background(), testTask{kind: "count", run: func(ctx task.Context) error {
		ctx.Progress(1, 2)
		ctx.Result("one")
		ctx.Progress(2, 2)
		ctx.Result("two")
		return nil
	}})
	require.NoError(t, err)
	done, err := m.Wait(context.Background(), added.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateDone, done.State)
	assert.Equal("count", done.Kind)
	assert.Equal(&schema.Progress{Current: 2, Total: 2}, done.Progress)
	assert.Equal("two", done.Result)
	assert.Empty(done.Error)

	added, err = m.Add(context.Background(), testTask{kind: "fail", run: func(task.Context) error {
		return errors.New("failed")
	}})
	require.NoError(t, err)
	done, err = m.Wait(context.Background(), added.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateError, done.State)
	assert.Equal("failed", done.Error)

	added, err = m.Add(context.Background(), testTask{kind: "panic", run: func(task.Context) error {
		panic("oops")
	}})
	require.NoError(t, err)
	done, err = m.Wait(context.Background(), added.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateError, done.State)
	assert.Contains(done.Error, "oops")
}

func Test_Manager_003(t *testing.T) {
	// A queued task is cancelled at once, without running, and a running
	// task once it returns
	assert := assert.New(t)
	m, _ := newManager(t)
	running, err := m.Add(context.Background(), blocking(nil))
	require.NoError(t, err)
	ran := false
	queued, err := m.Add(context.Background(), testTask{kind: "queued", run: func(task.Context) error {
		ran = true
		return nil
	}})
	require.NoError(t, err)
	assert.Eventually(func() bool { return states(t, m, running)[0] == schema.StateRunning }, timeout, tick)

	cancelled, err := m.Cancel(queued.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateCancelled, cancelled.State)

	_, err = m.Cancel(running.ID)
	require.NoError(t, err)
	done, err := m.Wait(context.Background(), running.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateCancelled, done.State)
	assert.Equal(context.Canceled.Error(), done.Error)

	// A finished task isn't changed
	again, err := m.Cancel(running.ID)
	require.NoError(t, err)
	assert.Equal(done, again)
	assert.False(ran)
	_, err = m.Cancel(schema.Task{}.ID)
	assert.ErrorIs(err, llama.ErrNotFound)
}

func Test_Manager_004(t *testing.T) {
	// When the manager stops, its queued and running tasks are cancelled,
	// and no more are queued, and it doesn't run again
	assert := assert.New(t)
	m, stop := newManager(t)
	running, err := m.Add(context.Background(), blocking(nil))
	require.NoError(t, err)
	queued, err := m.Add(context.Background(), blocking(nil))
	require.NoError(t, err)
	assert.Eventually(func() bool { return states(t, m, running)[0] == schema.StateRunning }, timeout, tick)

	require.NoError(t, stop())
	assert.Equal([]schema.State{schema.StateCancelled, schema.StateCancelled}, states(t, m, running, queued))
	_, err = m.Add(context.Background(), blocking(nil))
	assert.ErrorIs(err, llama.ErrConflict)
	assert.ErrorIs(m.Run(context.Background(), nil), llama.ErrConflict)
}

func Test_Manager_005(t *testing.T) {
	// Tasks are queued before the manager runs, and run once it does
	assert := assert.New(t)
	m, err := task.New()
	require.NoError(t, err)
	added, err := m.Add(context.Background(), blocking(closed()))
	require.NoError(t, err)
	time.Sleep(10 * tick)
	assert.Equal([]schema.State{schema.StateQueued}, states(t, m, added))
	run(t, m)
	done, err := m.Wait(context.Background(), added.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateDone, done.State)
}

func Test_Manager_006(t *testing.T) {
	// The tasks are listed in the order they were added, filtered by state
	// and kind, and paged; a finished task is removed
	assert := assert.New(t)
	m, _ := newManager(t)
	var tasks []*schema.Task
	for _, kind := range []string{"a", "b", "a"} {
		added, err := m.Add(context.Background(), testTask{kind: kind, run: func(task.Context) error { return nil }})
		require.NoError(t, err)
		tasks = append(tasks, added)
	}
	for _, added := range tasks {
		_, err := m.Wait(context.Background(), added.ID)
		require.NoError(t, err)
	}

	list, err := m.List(schema.TaskListRequest{})
	require.NoError(t, err)
	assert.Equal(uint64(3), list.Count)
	if assert.Len(list.Body, 3) {
		assert.Equal(tasks[1].ID, list.Body[1].ID)
	}
	list, err = m.List(schema.TaskListRequest{Kind: "a", Offset: 1, Limit: types.Ptr(uint64(5))})
	require.NoError(t, err)
	assert.Equal(uint64(2), list.Count)
	if assert.Len(list.Body, 1) {
		assert.Equal(tasks[2].ID, list.Body[0].ID)
	}
	list, err = m.List(schema.TaskListRequest{State: schema.StateRunning})
	require.NoError(t, err)
	assert.Zero(list.Count)
	_, err = m.List(schema.TaskListRequest{State: "lost"})
	assert.ErrorIs(err, llama.ErrInvalidArgument)

	removed, err := m.Remove(tasks[0].ID)
	require.NoError(t, err)
	assert.Equal(tasks[0].ID, removed.ID)
	_, err = m.Get(tasks[0].ID)
	assert.ErrorIs(err, llama.ErrNotFound)

	// A task which hasn't finished isn't removed
	running, err := m.Add(context.Background(), blocking(nil))
	require.NoError(t, err)
	_, err = m.Remove(running.ID)
	assert.ErrorIs(err, llama.ErrConflict)
}

func Test_Manager_007(t *testing.T) {
	// A task's events arrive in order, until the subscription ends
	assert := assert.New(t)
	m, stop := newManager(t)
	var mu sync.Mutex
	var events []schema.EventName
	subscribed := make(chan error, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go func() {
		subscribed <- m.Subscribe(ctx, func(event schema.Event) {
			mu.Lock()
			defer mu.Unlock()
			events = append(events, event.Name)
		})
	}()
	time.Sleep(10 * tick)

	added, err := m.Add(context.Background(), testTask{kind: "events", run: func(ctx task.Context) error {
		ctx.Progress(1, 1)
		ctx.Result(true)
		return nil
	}})
	require.NoError(t, err)
	_, err = m.Wait(context.Background(), added.ID)
	require.NoError(t, err)
	_, err = m.Remove(added.ID)
	require.NoError(t, err)

	mu.Lock()
	assert.Equal([]schema.EventName{schema.EventQueued, schema.EventStarted, schema.EventProgress, schema.EventResult, schema.EventFinished, schema.EventRemoved}, events)
	mu.Unlock()

	// The subscription ends when the manager stops
	require.NoError(t, stop())
	select {
	case err := <-subscribed:
		assert.NoError(err)
	case <-time.After(timeout):
		t.Fatal("the subscription didn't end")
	}
}

// closed returns a closed channel
func closed() chan struct{} {
	ch := make(chan struct{})
	close(ch)
	return ch
}
