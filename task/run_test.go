package task_test

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"sync"
	"testing"

	// Packages
	task "github.com/mutablelogic/go-llama/task"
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

	for _, fn := range []func(task.Context) error{
		func(task.Context) error { return nil },
		func(task.Context) error { return errors.New("failed") },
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
