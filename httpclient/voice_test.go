package httpclient_test

import (
	"context"
	"net/http"
	"os"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	test "github.com/mutablelogic/go-llama/cache/test"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

func Test_Voice_001(t *testing.T) {
	// A voice is created, got, listed, updated and deleted
	assert := assert.New(t)
	ctx := context.Background()
	client, _ := newClient(t)

	clip, err := os.Open(test.Testdata("jfk.wav"))
	require.NoError(t, err)
	defer clip.Close()
	voice, err := client.CreateVoice(ctx, "jfk", schema.VoiceMeta{Language: "en", Transcript: "ask not"}, clip)
	require.NoError(t, err)
	assert.Equal("jfk", voice.Name)
	assert.Equal("en", voice.Language)
	assert.Equal("ask not", voice.Transcript)
	assert.Equal("wav", voice.Format)

	got, err := client.GetVoice(ctx, "jfk")
	require.NoError(t, err)
	assert.Equal(voice, got)

	list, err := client.ListVoices(ctx, schema.VoiceListRequest{Language: "en"})
	require.NoError(t, err)
	assert.Equal(uint64(1), list.Count)
	list, err = client.ListVoices(ctx, schema.VoiceListRequest{Language: "fr"})
	require.NoError(t, err)
	assert.Zero(list.Count)

	voice, err = client.UpdateVoice(ctx, "jfk", schema.VoiceMeta{Description: "a president"})
	require.NoError(t, err)
	assert.Equal("a president", voice.Description)
	assert.Empty(voice.Language, "replaced")

	_, err = client.DeleteVoice(ctx, "jfk")
	require.NoError(t, err)
	_, err = client.GetVoice(ctx, "jfk")
	assert.Equal(http.StatusNotFound, status(err))
	_, err = client.CreateVoice(ctx, "", schema.VoiceMeta{}, clip)
	assert.ErrorIs(err, llama.ErrInvalidArgument)
}
