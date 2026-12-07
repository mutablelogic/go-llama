package httpclient

import (
	"context"
	"io"
	"net/http"
	"strings"

	// Packages
	client "github.com/mutablelogic/go-client"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// ListVoices returns the voices, sorted by name, which match the request
func (c *Client) ListVoices(ctx context.Context, req schema.VoiceListRequest) (*schema.VoiceList, error) {
	var response schema.VoiceList
	if err := c.DoWithContext(ctx, client.MethodGet, &response, client.OptPath("voice"), client.OptQuery(req.Query())); err != nil {
		return nil, err
	}
	return &response, nil
}

// GetVoice returns the voice with the name
func (c *Client) GetVoice(ctx context.Context, name string) (*schema.Voice, error) {
	return c.voiceDo(ctx, client.MethodGet, name)
}

// CreateVoice creates a voice with the name, what's known of it, and its
// clip, a WAV, MP3 or FLAC file of 3 to 30 seconds, which is read from the
// reader, and returns it
func (c *Client) CreateVoice(ctx context.Context, name string, meta schema.VoiceMeta, r io.Reader) (*schema.Voice, error) {
	if strings.TrimSpace(name) == "" {
		return nil, llama.ErrInvalidArgument.With("voice name is required")
	}
	body, err := client.NewStreamingMultipartRequest(schema.VoiceForm{
		VoiceMeta: meta,
		Name:      name,
		File:      types.File{Path: "clip", Body: io.NopCloser(r)},
	}, types.ContentTypeJSON)
	if err != nil {
		return nil, err
	}
	var response schema.Voice
	if err := c.DoWithContext(ctx, body, &response, client.OptPath("voice")); err != nil {
		return nil, err
	}
	return &response, nil
}

// UpdateVoice replaces what's known of the voice, and returns it
func (c *Client) UpdateVoice(ctx context.Context, name string, meta schema.VoiceMeta) (*schema.Voice, error) {
	body, err := client.NewJSONRequestEx(http.MethodPatch, meta, types.ContentTypeJSON)
	if err != nil {
		return nil, err
	}
	return c.voiceDo(ctx, body, name)
}

// DeleteVoice deletes the voice, and returns it as it was
func (c *Client) DeleteVoice(ctx context.Context, name string) (*schema.Voice, error) {
	return c.voiceDo(ctx, client.MethodDelete, name)
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// voiceDo makes a request of the voice with the name, and returns the voice
func (c *Client) voiceDo(ctx context.Context, payload client.Payload, name string) (*schema.Voice, error) {
	if strings.TrimSpace(name) == "" {
		return nil, llama.ErrInvalidArgument.With("voice name is required")
	}
	var response schema.Voice
	if err := c.DoWithContext(ctx, payload, &response, client.OptPath("voice", name)); err != nil {
		return nil, err
	}
	return &response, nil
}
