package httphandler_test

import (
	"context"
	"net/http"
	"testing"
	"time"
	"uuid"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	test "github.com/mutablelogic/go-llama/cache/test"
	task "github.com/mutablelogic/go-llama/task"
	httphandler "github.com/mutablelogic/go-llama/task/httphandler"
	schema "github.com/mutablelogic/go-llama/task/schema"
	httprouter "github.com/mutablelogic/go-server/pkg/httprouter"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

// testTask is a task which runs the function
type testTask struct {
	kind string
	run  func(llama.TaskContext) error
}

func (t testTask) Kind() string                    { return t.kind }
func (t testTask) Run(ctx llama.TaskContext) error { return t.run(ctx) }
func (testTask) Delete() error                     { return nil }

// newServer returns a running manager, and a server of its API, whose
// exchanges are checked against its OpenAPI specification
func newServer(t *testing.T) (*task.Manager, *test.Server) {
	t.Helper()
	manager, err := task.New()
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	stopped := make(chan struct{})
	go func() {
		defer close(stopped)
		manager.Run(ctx, nil)
	}()
	t.Cleanup(func() {
		cancel()
		<-stopped
	})
	server := test.NewServerFunc(t, func(router *httprouter.Router) error {
		return httphandler.RegisterHandlers(manager, router)
	})
	return manager, server
}

func Test_Task_001(t *testing.T) {
	// A task which is done is listed, got, and deleted
	assert := assert.New(t)
	manager, server := newServer(t)
	added, err := manager.Add(context.Background(), testTask{kind: "answer", run: func(ctx llama.TaskContext) error {
		ctx.Result(map[string]any{"answer": 42})
		return nil
	}})
	require.NoError(t, err)
	_, err = manager.Wait(context.Background(), added.ID)
	require.NoError(t, err)

	var list schema.TaskList
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "task", nil, &list))
	if assert.Len(list.Body, 1) {
		assert.Equal(added.ID, list.Body[0].ID)
	}
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "task?state=done&kind=answer&limit=1", nil, &list))
	assert.Equal(uint64(1), list.Count)
	list = schema.TaskList{}
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "task?state=running", nil, &list))
	assert.Zero(list.Count)
	status, _ := server.Do(t, http.MethodGet, "task?state=lost", nil)
	assert.Equal(http.StatusBadRequest, status)

	var got schema.Task
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "task/"+added.ID.String(), nil, &got))
	assert.Equal(schema.StateDone, got.State)
	assert.Equal(map[string]any{"answer": float64(42)}, got.Result)

	var deleted schema.Task
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodDelete, "task/"+added.ID.String(), nil, &deleted))
	assert.Equal(added.ID, deleted.ID)
	status, _ = server.Do(t, http.MethodGet, "task/"+added.ID.String(), nil)
	assert.Equal(http.StatusNotFound, status)
}

func Test_Task_002(t *testing.T) {
	// A running task isn't deleted, but is cancelled, and then deleted
	assert := assert.New(t)
	manager, server := newServer(t)
	added, err := manager.Add(context.Background(), testTask{kind: "wait", run: func(ctx llama.TaskContext) error {
		<-ctx.Done()
		return ctx.Err()
	}})
	require.NoError(t, err)
	assert.Eventually(func() bool {
		got, err := manager.Get(added.ID)
		return err == nil && got.State == schema.StateRunning
	}, 5*time.Second, 5*time.Millisecond)
	path := "task/" + added.ID.String()

	status, _ := server.Do(t, http.MethodDelete, path, nil)
	assert.Equal(http.StatusConflict, status)

	var cancelled schema.Task
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodPost, path+"/cancel", nil, &cancelled))
	assert.Equal(added.ID, cancelled.ID)
	done, err := manager.Wait(context.Background(), added.ID)
	require.NoError(t, err)
	assert.Equal(schema.StateCancelled, done.State)

	// Cancelling a finished task doesn't change it
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodPost, path+"/cancel", nil, &cancelled))
	assert.Equal(schema.StateCancelled, cancelled.State)
	status, _ = server.Do(t, http.MethodDelete, path, nil)
	assert.Equal(http.StatusOK, status)
}

func Test_Task_003(t *testing.T) {
	// An identifier which isn't one is a bad request, and an unknown task
	// isn't found
	assert := assert.New(t)
	_, server := newServer(t)
	for _, method := range []string{http.MethodGet, http.MethodDelete} {
		status, _ := server.Do(t, method, "task/not-a-uuid", nil)
		assert.Equal(http.StatusBadRequest, status, method)
		status, _ = server.Do(t, method, "task/"+uuid.New().String(), nil)
		assert.Equal(http.StatusNotFound, status, method)
	}
	status, _ := server.Do(t, http.MethodPost, "task/not-a-uuid/cancel", nil)
	assert.Equal(http.StatusBadRequest, status)
	status, _ = server.Do(t, http.MethodPost, "task/"+uuid.New().String()+"/cancel", nil)
	assert.Equal(http.StatusNotFound, status)
}

func Test_Task_004(t *testing.T) {
	// A page of the tasks of a kind is listed, in the order they were added,
	// with the count of all those of the kind
	assert := assert.New(t)
	manager, server := newServer(t)
	add := func(kind string) uuid.UUID {
		added, err := manager.Add(context.Background(), testTask{kind: kind, run: func(llama.TaskContext) error { return nil }})
		require.NoError(t, err)
		_, err = manager.Wait(context.Background(), added.ID)
		require.NoError(t, err)
		return added.ID
	}
	var ids []uuid.UUID
	for i := range 4 {
		ids = append(ids, add("page"))
		if i == 1 {
			add("other")
		}
	}
	list := func(query string) []uuid.UUID {
		var list schema.TaskList
		require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "task?kind=page&"+query, nil, &list))
		assert.Equal(uint64(4), list.Count, query)
		var got []uuid.UUID
		for _, task := range list.Body {
			got = append(got, task.ID)
		}
		return got
	}
	assert.Equal(ids, list(""))
	assert.Equal(ids[1:3], list("offset=1&limit=2"))
	assert.Equal(ids[3:], list("offset=3&limit=2"))
	assert.Equal(ids[:1], list("limit=1"))
	assert.Empty(list("offset=4"))
}
