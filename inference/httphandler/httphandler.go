// Package httphandler has the inference manager's HTTP API: requests of its
// models, such as speaking text, and its tasks
package httphandler

import (
	_ "embed"
	"net/http"
	"uuid"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	inference "github.com/mutablelogic/go-llama/inference"
	taskhandler "github.com/mutablelogic/go-llama/task/httphandler"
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

// Tag is the tag of the API's speech operations
const Tag = "Speech"

// contentTypeWAV is the content type of audio
const contentTypeWAV = "audio/wav"

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// RegisterHandlers registers the manager's API with the router, and its
// task manager's
func RegisterHandlers(manager *inference.Manager, router *httprouter.Router) error {
	if err := taskhandler.RegisterHandlers(manager.Tasks(), router); err != nil {
		return err
	}
	documentation := openapi.ParseMarkdown(readme)
	router.Spec().AddTag(Tag, documentation.Section(2, "Speech").Body)
	if err := router.Register("speak", nil, func(path httprequest.PathItem) {
		path.Tag(Tag)

		// POST
		path.Post(func(w http.ResponseWriter, r *http.Request) {
			var req llama.SpeakRequest
			if err := httprequest.Read(r, &req); err != nil {
				httpresponse.Error(w, httpresponse.ErrBadRequest.Withf("%w", err))
			} else if task, err := manager.SpeakFileTask(req); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err))
			} else if added, err := manager.Tasks().Add(r.Context(), task); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err))
			} else {
				httpresponse.JSON(w, http.StatusAccepted, httprequest.Indent(r), added)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("Speak")
			op.Description(documentation.Section(3, "POST /speak").Body)
			op.RequestBody(jsonschema.MustFor[llama.SpeakRequest]())
			op.JSONResponse(http.StatusAccepted, jsonschema.MustFor[schema.Task](), "Queued task")
			op.ErrorResponse(http.StatusBadRequest, "Invalid request")
			op.ErrorResponse(http.StatusConflict, "The task manager has stopped")
		})
	}); err != nil {
		return err
	}
	return router.Register("speak/{id}", jsonschema.MustFor[taskID](), func(path httprequest.PathItem) {
		path.Tag(Tag)

		// GET
		path.Get(func(w http.ResponseWriter, r *http.Request) {
			value := r.PathValue("id")
			if id, err := uuid.Parse(value); err != nil {
				httpresponse.Error(w, httpresponse.ErrBadRequest.Withf("invalid task identifier: %q", value))
			} else if audio, err := manager.Audio(id); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err), value)
			} else {
				w.Header().Set("Content-Type", contentTypeWAV)
				http.ServeFile(w, r, audio)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("Get Speech")
			op.Description(documentation.Section(3, "GET /speak/{id}").Body)
			op.Response(http.StatusOK, contentTypeWAV, "Audio")
			op.ErrorResponse(http.StatusBadRequest, "Invalid identifier")
			op.ErrorResponse(http.StatusNotFound, "Task not found, or has no audio")
			op.ErrorResponse(http.StatusConflict, "Task hasn't finished")
		})
	})
}
