// Package schema has the types of the task manager's tasks, and its API
package schema

import (
	"net/url"
	"strconv"
	"time"

	// Packages
	uuid "github.com/google/uuid"
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// State is where a task is in its life: queued, running, or finished as
// done, failed with an error, or cancelled
type State string

// Progress is how far a running task has got, in units of the task's own,
// such as bytes or seconds of audio
type Progress struct {
	Current uint64 `json:"current" help:"How far the task has got"`
	Total   uint64 `json:"total,omitempty" help:"How far the task goes, when it's known"`
}

// Task is a task, as the task manager has it
type Task struct {
	ID         uuid.UUID `json:"id" readonly:"" help:"Identifier of the task"`
	Kind       string    `json:"kind" readonly:"" help:"What the task does, such as transcribe" example:"transcribe"`
	State      State     `json:"state" readonly:"" help:"Where the task is in its life" enum:"queued,running,done,error,cancelled"`
	Progress   *Progress `json:"progress,omitempty" readonly:"" help:"How far the task has got, once it's said"`
	Result     any       `json:"result,omitempty" readonly:"" help:"What the task returned, once it's done"`
	Error      string    `json:"error,omitempty" readonly:"" help:"Why the task failed"`
	QueuedAt   time.Time `json:"queued_at" readonly:"" help:"When the task was queued"`
	StartedAt  time.Time `json:"started_at,omitzero" readonly:"" help:"When the task started running"`
	FinishedAt time.Time `json:"finished_at,omitzero" readonly:"" help:"When the task finished"`
}

// TaskListRequest is a request to list the tasks, in the order they were
// queued, which returns only the tasks which match every filter given
type TaskListRequest struct {
	Offset uint64  `json:"offset,omitempty" help:"Tasks to skip" example:"0" optional:""`
	Limit  *uint64 `json:"limit,omitempty" help:"Most tasks to return" example:"10" optional:""`
	State  State   `json:"state,omitempty" help:"Returns only the tasks in this state" enum:"queued,running,done,error,cancelled" example:"running" optional:""`
	Kind   string  `json:"kind,omitempty" help:"Returns only the tasks of this kind" example:"transcribe" optional:""`
}

// TaskList is a list of tasks, and how many tasks match the request's
// filters
type TaskList struct {
	TaskListRequest
	Count uint64  `json:"count" help:"How many tasks match the filters" example:"3"`
	Body  []*Task `json:"body,omitempty" help:"The tasks"`
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

const (
	StateQueued    State = "queued"    // Waiting for the pool to run it
	StateRunning   State = "running"   // Running
	StateDone      State = "done"      // Finished, with its result
	StateError     State = "error"     // Finished, with an error
	StateCancelled State = "cancelled" // Cancelled, while it was queued or running
)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Finished returns true when the task is done, failed or cancelled
func (s State) Finished() bool {
	return s == StateDone || s == StateError || s == StateCancelled
}

// Valid returns true when the state is one of the states
func (s State) Valid() bool {
	switch s {
	case StateQueued, StateRunning, StateDone, StateError, StateCancelled:
		return true
	default:
		return false
	}
}

// Query returns the request as a URL's query, without the filters which
// aren't set
func (r TaskListRequest) Query() url.Values {
	values := url.Values{}
	if r.Offset > 0 {
		values.Set("offset", strconv.FormatUint(r.Offset, 10))
	}
	if r.Limit != nil {
		values.Set("limit", strconv.FormatUint(*r.Limit, 10))
	}
	if r.State != "" {
		values.Set("state", string(r.State))
	}
	if r.Kind != "" {
		values.Set("kind", r.Kind)
	}
	return values
}

///////////////////////////////////////////////////////////////////////////////
// STRINGIFY

func (t Task) String() string {
	return types.Stringify(t)
}

func (r TaskListRequest) String() string {
	return types.Stringify(r)
}

func (l TaskList) String() string {
	return types.Stringify(l)
}
