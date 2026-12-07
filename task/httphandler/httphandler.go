// Package httphandler has the task manager's HTTP API: its tasks, which it
// lists, gets, cancels and deletes
package httphandler

import (
	_ "embed"
	"net/http"
	"uuid"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	task "github.com/mutablelogic/go-llama/task"
	schema "github.com/mutablelogic/go-llama/task/schema"
	httprequest "github.com/mutablelogic/go-server/pkg/httprequest"
	httpresponse "github.com/mutablelogic/go-server/pkg/httpresponse"
	httprouter "github.com/mutablelogic/go-server/pkg/httprouter"
	jsonschema "github.com/mutablelogic/go-server/pkg/jsonschema"
	openapi "github.com/mutablelogic/go-server/pkg/openapi"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// taskID is the path parameter of a task
type taskID struct {
	ID string `json:"id" format:"uuid" help:"Identifier of the task" example:"0193b5e1-7c3a-7b8e-9a4f-2d6c8e1f0a5b"`
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

//go:embed README.md
var readme []byte

// Tag is the tag of the API's operations
const Tag = "Tasks"

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// RegisterHandlers registers the task manager's API with the router
func RegisterHandlers(manager *task.Manager, router *httprouter.Router) error {
	documentation := openapi.ParseMarkdown(readme)
	router.Spec().AddTag(Tag, documentation.Section(2, "Tasks").Body)
	if err := router.Register("task", nil, func(path httprequest.PathItem) {
		path.Tag(Tag)

		// GET
		path.Get(func(w http.ResponseWriter, r *http.Request) {
			var req schema.TaskListRequest
			if err := httprequest.Query(r.URL.Query(), &req); err != nil {
				httpresponse.Error(w, httpresponse.ErrBadRequest.Withf("%w", err))
			} else if tasks, err := manager.List(req); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err))
			} else {
				httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), tasks)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("List Tasks")
			op.Description(documentation.Section(3, "GET /task").Body)
			op.Query(jsonschema.MustFor[schema.TaskListRequest]())
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.TaskList](), "Tasks")
			op.ErrorResponse(http.StatusBadRequest, "Invalid request")
		})
	}); err != nil {
		return err
	}
	if err := router.Register("task/{id}", jsonschema.MustFor[taskID](), func(path httprequest.PathItem) {
		path.Tag(Tag)

		// GET
		path.Get(func(w http.ResponseWriter, r *http.Request) {
			respond(w, r, manager.Get)
		}, func(op httprequest.PathOperation) {
			op.Summary("Get Task")
			op.Description(documentation.Section(3, "GET /task/{id}").Body)
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.Task](), "Task")
			op.ErrorResponse(http.StatusBadRequest, "Invalid identifier")
			op.ErrorResponse(http.StatusNotFound, "Task not found")
		})

		// DELETE
		path.Delete(func(w http.ResponseWriter, r *http.Request) {
			respond(w, r, manager.Remove)
		}, func(op httprequest.PathOperation) {
			op.Summary("Delete Task")
			op.Description(documentation.Section(3, "DELETE /task/{id}").Body)
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.Task](), "Deleted task, as it was")
			op.ErrorResponse(http.StatusBadRequest, "Invalid identifier")
			op.ErrorResponse(http.StatusNotFound, "Task not found")
			op.ErrorResponse(http.StatusConflict, "Task hasn't finished")
		})
	}); err != nil {
		return err
	}
	return router.Register("task/{id}/cancel", jsonschema.MustFor[taskID](), func(path httprequest.PathItem) {
		path.Tag(Tag)

		// POST
		path.Post(func(w http.ResponseWriter, r *http.Request) {
			respond(w, r, manager.Cancel)
		}, func(op httprequest.PathOperation) {
			op.Summary("Cancel Task")
			op.Description(documentation.Section(3, "POST /task/{id}/cancel").Body)
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.Task](), "Task")
			op.ErrorResponse(http.StatusBadRequest, "Invalid identifier")
			op.ErrorResponse(http.StatusNotFound, "Task not found")
		})
	})
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// respond calls the function with the request's task, and responds with
// what it returns
func respond(w http.ResponseWriter, r *http.Request, fn func(uuid.UUID) (*schema.Task, error)) {
	value := r.PathValue("id")
	if id, err := uuid.Parse(value); err != nil {
		httpresponse.Error(w, httpresponse.ErrBadRequest.Withf("invalid task identifier: %q", value))
	} else if task, err := fn(id); err != nil {
		httpresponse.Error(w, llama.HTTPErr(err), value)
	} else {
		httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), task)
	}
}
