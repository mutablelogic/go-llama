package task_test

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"runtime"
	"sync"
	"testing"
	"weak"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	task "github.com/mutablelogic/go-llama/task"
	schema "github.com/mutablelogic/go-llama/task/schema"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

// syncBuffer is a buffer which is safe to write concurrently
type syncBuffer struct {
	sync.Mutex
	bytes.Buffer
}

func (b *syncBuffer) Write(data []byte) (int, error) {
	b.Lock()
	defer b.Unlock()
	return b.Buffer.Write(data)
}

func (b *syncBuffer) String() string {
	b.Lock()
	defer b.Unlock()
	return b.Buffer.String()
}

func Test_Run_001(t *testing.T) {
	// Each task which finishes is logged, with its error when it failed
	assert := assert.New(t)
	var buf syncBuffer
	m, err := task.New()
	require.NoError(t, err)
	ctx, cancel := context.WithCancel(context.Background())
	stopped := make(chan error, 1)
	go func() { stopped <- m.Run(ctx, slog.New(slog.NewJSONHandler(&buf, nil))) }()

	for _, fn := range []func(llama.TaskContext) error{
		func(llama.TaskContext) error { return nil },
		func(llama.TaskContext) error { return errors.New("failed") },
	} {
		added, err := m.Add(context.Background(), testTask{kind: "log", run: fn})
		require.NoError(t, err)
		_, err = m.Wait(context.Background(), added.ID)
		require.NoError(t, err)
	}
	cancel()
	require.NoError(t, <-stopped)
	assert.Contains(buf.String(), `"msg":"task done"`)
	assert.Contains(buf.String(), `"msg":"task failed"`)
	assert.Contains(buf.String(), `"error":"failed"`)
}

func Test_Run_002(t *testing.T) {
	// A task which returns nil once the manager stops, which cancels it, is
	// cancelled, rather than done
	for range 20 {
		m, stop := newManager(t)
		added, err := m.Add(context.Background(), testTask{kind: "ignore", run: func(ctx llama.TaskContext) error {
			<-ctx.Done()
			return nil
		}})
		require.NoError(t, err)
		require.Eventually(t, func() bool { return states(t, m, added)[0] == schema.StateRunning }, timeout, tick)
		require.NoError(t, stop())
		assert.Equal(t, []schema.State{schema.StateCancelled}, states(t, m, added))
	}
}

func Test_Run_003(t *testing.T) {
	// A task which has run, and is removed, isn't kept by the manager
	m, _ := newManager(t)
	big := &testTask{kind: "big", run: func(llama.TaskContext) error { return nil }}
	ref := weak.Make(big)
	added, err := m.Add(context.Background(), big)
	require.NoError(t, err)
	big = nil
	_, err = m.Wait(context.Background(), added.ID)
	require.NoError(t, err)
	_, err = m.Remove(added.ID)
	require.NoError(t, err)
	assert.Eventually(t, func() bool {
		runtime.GC()
		return ref.Value() == nil
	}, timeout, tick)
}
