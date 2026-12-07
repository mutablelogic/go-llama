package schema_test

import (
	"testing"

	// Packages
	schema "github.com/mutablelogic/go-llama/task/schema"
	types "github.com/mutablelogic/go-server/pkg/types"
	assert "github.com/stretchr/testify/assert"
)

func Test_State_001(t *testing.T) {
	assert := assert.New(t)
	for _, state := range []schema.State{schema.StateQueued, schema.StateRunning} {
		assert.True(state.Valid())
		assert.False(state.Finished())
	}
	for _, state := range []schema.State{schema.StateDone, schema.StateError, schema.StateCancelled} {
		assert.True(state.Valid())
		assert.True(state.Finished())
	}
	assert.False(schema.State("lost").Valid())
}

func Test_Query_001(t *testing.T) {
	// The filters which are set, and the offset and limit, are the query
	assert := assert.New(t)
	assert.Empty(schema.TaskListRequest{}.Query())
	assert.Equal("kind=transcribe&limit=0&offset=2&state=running", schema.TaskListRequest{
		Offset: 2, Limit: types.Ptr(uint64(0)), State: schema.StateRunning, Kind: "transcribe",
	}.Query().Encode())
}
