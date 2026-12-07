package cmd

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"time"
	"uuid"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cachecmd "github.com/mutablelogic/go-llama/cache/cmd"
	httpclient "github.com/mutablelogic/go-llama/httpclient"
	schema "github.com/mutablelogic/go-llama/task/schema"
	server "github.com/mutablelogic/go-server"
	tui "github.com/mutablelogic/go-server/pkg/tui"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

type TaskCommands struct {
	TaskList   TaskListCmd   `cmd:"" name:"tasks" help:"List the tasks, in the order they were queued." group:"TASKS"`
	TaskGet    TaskGetCmd    `cmd:"" name:"task" help:"Get a task." group:"TASKS"`
	TaskCancel TaskCancelCmd `cmd:"" name:"task-cancel" help:"Cancel a task which is queued or running." group:"TASKS"`
	TaskDelete TaskDeleteCmd `cmd:"" name:"task-delete" help:"Delete a task which has finished, with what it made." group:"TASKS"`
}

type TaskListCmd struct {
	Offset uint64  `name:"offset" help:"Tasks to skip."`
	Limit  *uint64 `name:"limit" help:"Most tasks to return."`
	State  string  `name:"state" enum:",queued,running,done,error,cancelled" default:"" help:"Only the tasks in this state: queued, running, done, error or cancelled."`
	Kind   string  `name:"kind" help:"Only the tasks of this kind, such as speak."`
}

type TaskGetCmd struct {
	ID string `arg:"" name:"id" help:"Identifier of the task."`
}

type TaskCancelCmd struct {
	ID string `arg:"" name:"id" help:"Identifier of the task."`
}

type TaskDeleteCmd struct {
	ID string `arg:"" name:"id" help:"Identifier of the task."`
}

// taskRow is a task, as a row of a table
type taskRow struct {
	*schema.Task
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// pollInterval is how often a task is got, while it's waited for
const pollInterval = 200 * time.Millisecond

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Run lists the tasks as a table, with a summary
func (cmd *TaskListCmd) Run(ctx server.Cmd) error {
	width := ctx.IsTerm()
	debug := ctx.IsDebug()
	req := schema.TaskListRequest{Offset: cmd.Offset, Limit: cmd.Limit, State: schema.State(cmd.State), Kind: cmd.Kind}
	return cachecmd.WithClient(ctx, "inference.TaskListCmd", func(ctx context.Context, client *httpclient.Client) error {
		tasks, err := client.ListTasks(ctx, req)
		if err != nil {
			return err
		}
		if debug {
			fmt.Println(tasks)
			return nil
		}
		rows := make([]taskRow, 0, len(tasks.Body))
		for _, task := range tasks.Body {
			rows = append(rows, taskRow{task})
		}
		if _, err := tui.TableFor[taskRow](tui.SetWidth(width)).Write(os.Stdout, rows...); err != nil {
			return err
		}
		_, err = tui.TableSummary("tasks", uint(tasks.Count), uint(len(rows)), cmd.Offset, cmd.Limit).Write(os.Stdout)
		return err
	})
}

// Run prints the task
func (cmd *TaskGetCmd) Run(ctx server.Cmd) error {
	return taskDo(ctx, "inference.TaskGetCmd", cmd.ID, (*httpclient.Client).GetTask, "")
}

// Run cancels the task
func (cmd *TaskCancelCmd) Run(ctx server.Cmd) error {
	return taskDo(ctx, "inference.TaskCancelCmd", cmd.ID, (*httpclient.Client).CancelTask, "Cancelled task")
}

// Run deletes the task
func (cmd *TaskDeleteCmd) Run(ctx server.Cmd) error {
	return taskDo(ctx, "inference.TaskDeleteCmd", cmd.ID, (*httpclient.Client).DeleteTask, "Deleted task")
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// taskDo calls the function with the task's identifier, and prints the
// task, or the message and its identifier, when there's one and it isn't
// debugging
func taskDo(ctx server.Cmd, span, value string, fn func(*httpclient.Client, context.Context, uuid.UUID) (*schema.Task, error), message string) error {
	debug := ctx.IsDebug()
	id, err := uuid.Parse(value)
	if err != nil {
		return llama.ErrInvalidArgument.Withf("invalid task identifier: %q", value)
	}
	return cachecmd.WithClient(ctx, span, func(ctx context.Context, client *httpclient.Client) error {
		task, err := fn(client, ctx, id)
		if err != nil {
			return err
		} else if message == "" || debug {
			fmt.Println(task)
		} else {
			fmt.Println(message, task.ID)
		}
		return nil
	})
}

// wait gets the task until it's finished, or the context is done, and
// returns it, or an error when it failed, or was cancelled
func wait(ctx context.Context, client *httpclient.Client, id uuid.UUID) (*schema.Task, error) {
	ticker := time.NewTicker(pollInterval)
	defer ticker.Stop()
	for {
		task, err := client.GetTask(ctx, id)
		if err != nil {
			return nil, err
		}
		switch task.State {
		case schema.StateDone:
			return task, nil
		case schema.StateError:
			return task, llama.ErrInternal.Withf("task %v failed: %s", id, task.Error)
		case schema.StateCancelled:
			return task, llama.ErrConflict.Withf("task %v was cancelled", id)
		}
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-ticker.C:
		}
	}
}

///////////////////////////////////////////////////////////////////////////////
// TABLE

func (taskRow) Header() []string {
	return []string{"ID", "Kind", "State", "Progress", "Queued", "Took", "Error"}
}

func (taskRow) Width(int) int {
	return 0
}

func (t taskRow) Cell(col int) tui.CellText {
	switch col {
	case 0:
		return t.ID.String()
	case 1:
		return t.Kind
	case 2:
		return string(t.State)
	case 3:
		if t.Progress == nil {
			return ""
		} else if t.Progress.Total == 0 {
			return strconv.FormatUint(t.Progress.Current, 10)
		}
		return fmt.Sprintf("%d/%d", t.Progress.Current, t.Progress.Total)
	case 4:
		return t.QueuedAt.Local().Format(time.DateTime)
	case 5:
		if t.StartedAt.IsZero() || t.FinishedAt.IsZero() {
			return ""
		}
		return t.FinishedAt.Sub(t.StartedAt).Round(time.Millisecond).String()
	case 6:
		return t.Error
	default:
		return ""
	}
}
