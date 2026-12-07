package httpclient

import (
	"context"
	"io"
	"uuid"

	// Packages
	client "github.com/mutablelogic/go-client"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/task/schema"
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Speak queues a task which speaks the request's text, and returns it.
// Once the task is done, Audio gets what it spoke.
func (c *Client) Speak(ctx context.Context, req llama.SpeakRequest) (*schema.Task, error) {
	body, err := client.NewJSONRequest(req)
	if err != nil {
		return nil, err
	}
	var response schema.Task
	if err := c.DoWithContext(ctx, body, &response, client.OptPath("speak")); err != nil {
		return nil, err
	}
	return &response, nil
}

// Audio writes the audio of the task, which spoke, and is done, to the
// writer, as a WAV file
func (c *Client) Audio(ctx context.Context, id uuid.UUID, w io.Writer) error {
	if w == nil {
		return llama.ErrInvalidArgument.With("no writer")
	}
	return c.DoWithContext(ctx, client.MethodGet, w, client.OptPath("speak", id.String()), client.OptReqHeader(types.ContentAcceptHeader, "audio/wav"))
}
