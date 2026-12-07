//go:build !client

package cmd_test

import (
	"context"
	"testing"

	// Packages
	cache "github.com/mutablelogic/go-llama/cache"
	cmd "github.com/mutablelogic/go-llama/cache/cmd"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	test "github.com/mutablelogic/go-llama/cache/test"
	types "github.com/mutablelogic/go-server/pkg/types"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

// newCommand returns a command whose client calls a server of a manager,
// whose exchanges are checked against its OpenAPI specification
func newCommand(t *testing.T) (command, *cache.Manager) {
	t.Helper()
	manager := test.NewManager(t)
	server := test.NewServer(t, manager)
	return command{ctx: context.Background(), endpoint: server.URL + test.Prefix}, manager
}

func Test_Size_001(t *testing.T) {
	assert := assert.New(t)
	assert.Equal("", cmd.Size(0))
	assert.Equal("512 B", cmd.Size(512))
	assert.Equal("1.0 KiB", cmd.Size(1024))
	assert.Equal("30.7 MiB", cmd.Size(32_190_000))
	assert.Equal("1.5 GiB", cmd.Size(1536<<20))
}

func Test_ModelList_001(t *testing.T) {
	// The filters are the request's, and a bad one is the server's error
	ctx, _ := newCommand(t)
	list := cmd.ModelListCmd{Engine: "whisper", OffsetLimit: schema.OffsetLimit{Limit: types.Ptr(uint64(1))}}
	assert.NoError(t, list.Run(ctx))
	list = cmd.ModelListCmd{Status: "lost"}
	assert.Error(t, list.Run(ctx))
}

func Test_Voice_001(t *testing.T) {
	// A voice is created, and an update changes only what's given
	assert := assert.New(t)
	ctx, manager := newCommand(t)
	create := cmd.VoiceCreateCmd{Name: "jfk", File: test.Testdata("jfk.wav"), VoiceMeta: schema.VoiceMeta{Language: "en", Transcript: "ask not"}}
	require.NoError(t, create.Run(ctx))

	update := cmd.VoiceUpdateCmd{Name: "jfk", Description: types.Ptr("a president")}
	require.NoError(t, update.Run(ctx))
	voice, err := manager.GetVoice(context.Background(), "jfk")
	require.NoError(t, err)
	assert.Equal(schema.VoiceMeta{Description: "a president", Language: "en", Transcript: "ask not"}, voice.VoiceMeta)

	update = cmd.VoiceUpdateCmd{Name: "jfk", Language: types.Ptr("")}
	require.NoError(t, update.Run(ctx))
	voice, err = manager.GetVoice(context.Background(), "jfk")
	require.NoError(t, err)
	assert.Equal(schema.VoiceMeta{Description: "a president", Transcript: "ask not"}, voice.VoiceMeta, "removed")

	remove := cmd.VoiceDeleteCmd{Name: "jfk"}
	require.NoError(t, remove.Run(ctx))
	assert.Error(remove.Run(ctx))
}
