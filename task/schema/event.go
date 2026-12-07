package schema

import (
	// Packages
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// EventName is what changed about a task
type EventName string

// Event is a change to a task, with the task as it was then
type Event struct {
	Name EventName `json:"name" help:"What changed about the task" enum:"queued,started,progress,result,finished,removed"`
	Task Task      `json:"task" help:"The task, as it was then"`
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

const (
	EventQueued   EventName = "queued"   // The task was queued
	EventStarted  EventName = "started"  // The task started running
	EventProgress EventName = "progress" // The task said how far it's got
	EventResult   EventName = "result"   // The task set its result
	EventFinished EventName = "finished" // The task finished: done, failed or cancelled
	EventRemoved  EventName = "removed"  // The task was removed
)

///////////////////////////////////////////////////////////////////////////////
// STRINGIFY

func (e Event) String() string {
	return types.Stringify(e)
}
