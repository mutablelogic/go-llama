package task_test

import (
	"context"
	"errors"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

func Test_Delete_001(t *testing.T) {
	// A task's Delete is called once, as it's removed, and a task whose
	// Delete fails isn't removed, until it succeeds
	assert := assert.New(t)
	m, _ := newManager(t)
	var deletes int
	errDelete := errors.New("busy")
	failWith := errDelete
	added, err := m.Add(context.Background(), testTask{kind: "delete", run: func(llama.TaskContext) error { return nil }, delete: func() error {
		deletes++
		return failWith
	}})
	require.NoError(t, err)
	_, err = m.Wait(context.Background(), added.ID)
	require.NoError(t, err)

	_, err = m.Remove(added.ID)
	assert.ErrorIs(err, errDelete)
	_, err = m.Get(added.ID)
	assert.NoError(err, "kept")

	failWith = nil
	_, err = m.Remove(added.ID)
	assert.NoError(err)
	assert.Equal(2, deletes)
	_, err = m.Get(added.ID)
	assert.ErrorIs(err, llama.ErrNotFound)
	_, err = m.Remove(added.ID)
	assert.ErrorIs(err, llama.ErrNotFound)
	assert.Equal(2, deletes)
}

func Test_Delete_002(t *testing.T) {
	// Do deletes its task, and returns Delete's error, with the task's
	assert := assert.New(t)
	m, _ := newManager(t)
	var deleted bool
	_, err := m.Do(context.Background(), testTask{kind: "do", run: func(llama.TaskContext) error { return nil }, delete: func() error {
		deleted = true
		return nil
	}})
	assert.NoError(err)
	assert.True(deleted)

	// Delete's error is returned, even when it's ErrNotFound
	errNotFound := llama.ErrNotFound.With("file")
	done, err := m.Do(context.Background(), testTask{kind: "do", run: func(llama.TaskContext) error { return nil }, delete: func() error { return errNotFound }})
	assert.ErrorIs(err, llama.ErrNotFound)
	if assert.NotNil(done) {
		_, err = m.Get(done.ID)
		assert.NoError(err, "kept")
	}

	errRun, errDelete := errors.New("run"), errors.New("delete")
	done, err = m.Do(context.Background(), testTask{kind: "do", run: func(llama.TaskContext) error { return errRun }, delete: func() error { return errDelete }})
	assert.ErrorIs(err, errRun)
	assert.ErrorIs(err, errDelete)
	if assert.NotNil(done) {
		_, err = m.Get(done.ID)
		assert.NoError(err, "kept")
	}
}
