package task_test

import (
	"context"
	"errors"
	"testing"
	"time"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	task "github.com/mutablelogic/go-llama/task"
	schema "github.com/mutablelogic/go-llama/task/schema"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

// resources are a model and voice for the tests
type resources struct{}

func (resources) WithModel(_ context.Context, path string, fn func(llama.Instance) error) error {
	return fn(nil)
}

func (resources) WithVoice(_ context.Context, name string, fn func(llama.VoiceClip) error) error {
	return fn(llama.VoiceClip{Name: name, Path: name + ".wav"})
}

func Test_Do_001(t *testing.T) {
	// A task is done, and returned, with its result, and is then removed
	assert := assert.New(t)
	m, _ := newManager(t)
	done, err := m.Do(context.Background(), testTask{kind: "do", run: func(ctx llama.TaskContext) error {
		ctx.Result(42)
		return nil
	}})
	require.NoError(t, err)
	assert.Equal(schema.StateDone, done.State)
	assert.Equal(42, done.Result)
	_, err = m.Get(done.ID)
	assert.ErrorIs(err, llama.ErrNotFound)
}

func Test_Do_002(t *testing.T) {
	// A task's error is returned, as it is
	assert := assert.New(t)
	m, _ := newManager(t)
	errTask := llama.ErrInvalidArgument.With("bad")
	done, err := m.Do(context.Background(), testTask{kind: "do", run: func(llama.TaskContext) error {
		return errTask
	}})
	assert.ErrorIs(err, llama.ErrInvalidArgument)
	if assert.NotNil(done) {
		assert.Equal(schema.StateError, done.State)
	}
}

func Test_Do_003(t *testing.T) {
	// When the caller's context is done, the task is cancelled, and then
	// removed
	assert := assert.New(t)
	m, _ := newManager(t)
	started := make(chan struct{})
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		<-started
		cancel()
	}()
	done, err := m.Do(ctx, testTask{kind: "do", run: func(ctx llama.TaskContext) error {
		close(started)
		<-ctx.Done()
		return ctx.Err()
	}})
	assert.ErrorIs(err, context.Canceled)
	assert.Nil(done)
	assert.Eventually(func() bool {
		list, err := m.List(schema.TaskListRequest{})
		return err == nil && list.Count == 0
	}, timeout, tick)
}

func Test_Do_004(t *testing.T) {
	// A task which another cancels returns context.Canceled
	assert := assert.New(t)
	m, _ := newManager(t)
	result := make(chan error, 1)
	go func() {
		_, err := m.Do(context.Background(), blocking(nil))
		result <- err
	}()
	var id schema.Task
	assert.Eventually(func() bool {
		list, err := m.List(schema.TaskListRequest{State: schema.StateRunning})
		if err == nil && len(list.Body) == 1 {
			id = *list.Body[0]
			return true
		}
		return false
	}, timeout, tick)
	_, err := m.Cancel(id.ID)
	require.NoError(t, err)
	select {
	case err := <-result:
		assert.True(errors.Is(err, context.Canceled), err)
	case <-time.After(timeout):
		t.Fatal("Do didn't return")
	}
}

func Test_Resources_001(t *testing.T) {
	// A task uses the manager's resources, and none without them
	assert := assert.New(t)
	m, _ := newManager(t, task.WithResources(resources{}))
	done, err := m.Do(context.Background(), testTask{kind: "voice", run: func(ctx llama.TaskContext) error {
		return ctx.WithModel("org/repo/model", func(llama.Instance) error {
			return ctx.WithVoice("david", func(clip llama.VoiceClip) error {
				ctx.Result(clip.Path)
				return nil
			})
		})
	}})
	require.NoError(t, err)
	assert.Equal("david.wav", done.Result)

	m, _ = newManager(t)
	_, err = m.Do(context.Background(), testTask{kind: "model", run: func(ctx llama.TaskContext) error {
		return ctx.WithModel("org/repo/model", func(llama.Instance) error { return nil })
	}})
	assert.ErrorIs(err, llama.ErrNotImplemented)
}
