# Task API

The task manager's tasks.

## Tasks

Tasks which the task manager runs, such as speaking text, in the order they were queued. A task is queued, then running, then done, failed with an error, or cancelled. At most a number of tasks run at once, and the rest wait in the queue.

### GET /task

Lists the tasks, in the order they were queued. Filter by `state` (`queued`, `running`, `done`, `error` or `cancelled`) or `kind`, and page with `offset` and `limit`. `count` is how many match.

### GET /task/{id}

Returns the task: its state, its progress and result, once it has them, and when it was queued, started and finished.

### POST /task/{id}/cancel

Cancels the task: a queued task is cancelled at once, and a running task once it stops. A finished task isn't changed. Returns the task.

### DELETE /task/{id}

Deletes the task, which has finished, and returns it. A task which is queued or running isn't deleted: cancel it first.
