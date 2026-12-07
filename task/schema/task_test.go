package schema_test

import (
	"encoding/json"
	"testing"
	"uuid"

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

func Test_Task_001(t *testing.T) {
	// A task's identifier is a string in its JSON
	assert := assert.New(t)
	task := schema.Task{ID: uuid.New(), Kind: "transcribe", State: schema.StateQueued}
	data, err := json.Marshal(task)
	if assert.NoError(err) {
		assert.Contains(string(data), `"id":"`+task.ID.String()+`"`)
		var other schema.Task
		assert.NoError(json.Unmarshal(data, &other))
		assert.Equal(task.ID, other.ID)
	}
}
