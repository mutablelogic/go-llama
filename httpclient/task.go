package httpclient

import (
	"context"
	"uuid"

	// Packages
	client "github.com/mutablelogic/go-client"
	schema "github.com/mutablelogic/go-llama/task/schema"
)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// ListTasks returns the tasks, in the order they were queued, which match
// the request
func (c *Client) ListTasks(ctx context.Context, req schema.TaskListRequest) (*schema.TaskList, error) {
	var response schema.TaskList
	if err := c.DoWithContext(ctx, client.MethodGet, &response, client.OptPath("task"), client.OptQuery(req.Query())); err != nil {
		return nil, err
	}
	return &response, nil
}

// GetTask returns the task
func (c *Client) GetTask(ctx context.Context, id uuid.UUID) (*schema.Task, error) {
	return c.taskDo(ctx, client.MethodGet, id)
}

// CancelTask cancels the task, which is queued or running, and returns it.
// A finished task isn't changed.
func (c *Client) CancelTask(ctx context.Context, id uuid.UUID) (*schema.Task, error) {
	return c.taskDo(ctx, client.MethodPost, id, "cancel")
}

// DeleteTask deletes the task, which has finished, with what it made, such
// as its audio, and returns it as it was
func (c *Client) DeleteTask(ctx context.Context, id uuid.UUID) (*schema.Task, error) {
	return c.taskDo(ctx, client.MethodDelete, id)
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// taskDo makes a request of the task, or of the path under it, and returns
// the task
func (c *Client) taskDo(ctx context.Context, payload client.Payload, id uuid.UUID, path ...any) (*schema.Task, error) {
	var response schema.Task
	if err := c.DoWithContext(ctx, payload, &response, client.OptPath(append([]any{"task", id.String()}, path...)...)); err != nil {
		return nil, err
	}
	return &response, nil
}
