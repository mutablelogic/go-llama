package httpclient

import (
	"context"
	"errors"
	"fmt"
	"strings"

	// Packages
	client "github.com/mutablelogic/go-client"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// ListModels returns the models, sorted by path, which match the request:
// those in the cache, and the common models which aren't
func (c *Client) ListModels(ctx context.Context, req schema.ModelListRequest) (*schema.ModelList, error) {
	var response schema.ModelList
	if err := c.DoWithContext(ctx, client.MethodGet, &response, client.OptPath("model"), client.OptQuery(req.Query())); err != nil {
		return nil, err
	}
	return &response, nil
}

// GetModel returns the model with the path, such as
// ggerganov/whisper.cpp/ggml-tiny-q5_1, which is one segment of the URL's
// path, so each "/" in it is escaped
func (c *Client) GetModel(ctx context.Context, path string) (*schema.Model, error) {
	return c.modelDo(ctx, client.MethodGet, path)
}

// DownloadModel downloads the model in the request into the cache, and
// loads it when the request says to, and returns it. It isn't timed out, as
// models can be large, but is cancelled with the context. When the progress
// function isn't nil, it's called with each file's progress.
func (c *Client) DownloadModel(ctx context.Context, req schema.ModelDownloadRequest, fn ProgressFn) (*schema.Model, error) {
	req.Name = strings.TrimSpace(req.Name)
	if req.Name == "" {
		return nil, llama.ErrInvalidArgument.With("model name is required")
	}
	body, err := client.NewJSONRequest(req)
	if err != nil {
		return nil, err
	} else if fn != nil {
		return c.downloadModelStream(ctx, body, fn)
	}
	var response schema.Model
	if err := c.DoWithContext(ctx, body, &response, client.OptPath("model"), client.OptNoTimeout()); err != nil {
		return nil, err
	}
	return &response, nil
}

// DeleteModel deletes the model's files from the cache, and returns it as
// it was. A loaded model isn't deleted.
func (c *Client) DeleteModel(ctx context.Context, path string) (*schema.Model, error) {
	return c.modelDo(ctx, client.MethodDelete, path)
}

// UnloadModel unloads the model from memory, keeping it in the cache, and
// returns it
func (c *Client) UnloadModel(ctx context.Context, path string) (*schema.Model, error) {
	return c.modelDo(ctx, client.MethodPost, path, "unload")
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// modelDo makes a request of the model with the path, which is one segment
// of the URL's path, and the rest of the path, and returns the model
func (c *Client) modelDo(ctx context.Context, method client.Payload, path string, rest ...string) (*schema.Model, error) {
	if strings.TrimSpace(path) == "" {
		return nil, llama.ErrInvalidArgument.With("model path is required")
	}
	segments := []any{"model", path}
	for _, segment := range rest {
		segments = append(segments, segment)
	}
	var response schema.Model
	if err := c.DoWithContext(ctx, method, &response, client.OptPath(segments...)); err != nil {
		return nil, err
	}
	return &response, nil
}

// downloadModelStream downloads a model, accepting server-sent events, and
// calls the progress function with each progress event. Returns the model of
// the result event, or the error of an error event.
func (c *Client) downloadModelStream(ctx context.Context, body client.Payload, fn ProgressFn) (*schema.Model, error) {
	var result *schema.Model
	var resultErr error
	callback := func(event client.TextStreamEvent) error {
		switch event.Event {
		case schema.EventProgress:
			var data schema.ProgressEvent
			if err := event.Json(&data); err != nil {
				return fmt.Errorf("malformed progress event: %w", err)
			}
			return fn(data)
		case schema.EventError:
			var data schema.ErrorEvent
			if err := event.Json(&data); err != nil {
				return fmt.Errorf("malformed error event: %w", err)
			}
			resultErr = errors.New(data.Error)
		case schema.EventResult:
			var data schema.Model
			if err := event.Json(&data); err != nil {
				return fmt.Errorf("malformed result event: %w", err)
			}
			result = &data
		}
		return nil
	}
	if err := c.DoWithContext(ctx, body, nil,
		client.OptPath("model"),
		client.OptReqHeader("Accept", types.ContentTypeTextStream),
		client.OptTextStreamCallback(callback),
		client.OptNoTimeout(),
	); err != nil {
		return nil, err
	}
	switch {
	case resultErr != nil:
		return nil, resultErr
	case result == nil:
		return nil, errors.New("the stream ended without a result")
	default:
		return result, nil
	}
}
