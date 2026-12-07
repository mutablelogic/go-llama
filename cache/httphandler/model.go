package httphandler

import (
	"errors"
	"net/http"
	"strings"
	"time"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	httprequest "github.com/mutablelogic/go-server/pkg/httprequest"
	httpresponse "github.com/mutablelogic/go-server/pkg/httpresponse"
	httprouter "github.com/mutablelogic/go-server/pkg/httprouter"
	jsonschema "github.com/mutablelogic/go-server/pkg/jsonschema"
	openapi "github.com/mutablelogic/go-server/pkg/openapi"
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// modelPath is the path parameter of a model, which is one segment of the
// path, so each "/" in it is escaped, as %2F
type modelPath struct {
	Path string `json:"path" help:"Path of the model, in the cache, with each / escaped as %2F" example:"ggerganov%2Fwhisper.cpp%2Fggml-tiny-q5_1"`
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

func modelHandlers(manager *cache.Manager, router *httprouter.Router, documentation *openapi.MarkdownDoc) error {
	router.Spec().AddTag("Models", documentation.Section(2, "Models").Body)
	return errors.Join(
		modelListHandlers(manager, router, documentation),
		modelGetHandlers(manager, router, documentation),
		modelUnloadHandlers(manager, router, documentation),
	)
}

func modelListHandlers(manager *cache.Manager, router *httprouter.Router, documentation *openapi.MarkdownDoc) error {
	return router.Register("model", nil, func(path httprequest.PathItem) {
		path.Tag("Models")

		// GET
		path.Get(func(w http.ResponseWriter, r *http.Request) {
			var req schema.ModelListRequest
			if err := httprequest.Query(r.URL.Query(), &req); err != nil {
				httpresponse.Error(w, httpresponse.ErrBadRequest.With(err.Error()))
			} else if list, err := manager.ListModels(r.Context(), req); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err), req.String())
			} else {
				httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), list)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("List Models")
			op.Description(documentation.Section(3, "GET /model").Body)
			op.Query(jsonschema.MustFor[schema.ModelListRequest]())
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.ModelList](), "Models in the cache, and common models")
			op.ErrorResponse(http.StatusBadRequest, "Invalid request")
		})

		// POST, which downloads a model, and loads it, streaming the
		// download's progress as server-sent events, when they're accepted
		path.Post(func(w http.ResponseWriter, r *http.Request) {
			var req schema.ModelDownloadRequest
			if err := httprequest.Read(r, &req); err != nil {
				httpresponse.Error(w, httpresponse.ErrBadRequest.Withf("%w", err))
				return
			}
			stream, err := acceptsStream(r)
			if err != nil {
				httpresponse.Error(w, httpresponse.ErrBadRequest.With(err.Error()))
			} else if stream {
				downloadModelStream(manager, w, r, req)
			} else if json, err := types.AcceptsContentType(r, types.ContentTypeJSON); err != nil {
				httpresponse.Error(w, httpresponse.ErrBadRequest.With(err.Error()))
			} else if !json {
				httpresponse.Error(w, httpresponse.Err(http.StatusNotAcceptable).With("cannot respond with JSON or a stream of events"))
			} else if model, err := downloadModel(r, manager, req, nil); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err), req.String())
			} else {
				httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), model)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("Download Model")
			op.Description(documentation.Section(3, "POST /model").Body)
			op.RequestBody(jsonschema.MustFor[schema.ModelDownloadRequest]())
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.Model](), "Downloaded model, or a stream of server-sent events when the Accept header names text/event-stream")
			op.TextStreamResponse(http.StatusOK)
			op.ErrorResponse(http.StatusBadRequest, "Invalid request, name or keep-alive, or a file in the cache from another URL")
			op.ErrorResponse(http.StatusNotFound, "Not a common model, or the file isn't on its server")
			op.ErrorResponse(http.StatusNotAcceptable, "The response can't be any of the accepted types")
			op.ErrorResponse(http.StatusNotImplemented, "No engine loads the model")
		})
	})
}

func modelGetHandlers(manager *cache.Manager, router *httprouter.Router, documentation *openapi.MarkdownDoc) error {
	return router.Register("model/{path}", jsonschema.MustFor[modelPath](), func(path httprequest.PathItem) {
		path.Tag("Models")

		// GET
		path.Get(func(w http.ResponseWriter, r *http.Request) {
			name := r.PathValue("path")
			if model, err := manager.GetModel(r.Context(), name); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err), name)
			} else {
				httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), model)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("Get Model")
			op.Description(documentation.Section(3, "GET /model/{path}").Body)
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.Model](), "Model")
			op.ErrorResponse(http.StatusBadRequest, "Invalid path")
			op.ErrorResponse(http.StatusNotFound, "Model not found")
		})

		// DELETE
		path.Delete(func(w http.ResponseWriter, r *http.Request) {
			name := r.PathValue("path")
			if model, err := manager.DeleteModel(r.Context(), name); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err), name)
			} else {
				httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), model)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("Delete Model")
			op.Description(documentation.Section(3, "DELETE /model/{path}").Body)
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.Model](), "Deleted model, as it was")
			op.ErrorResponse(http.StatusBadRequest, "Invalid path")
			op.ErrorResponse(http.StatusNotFound, "Model not in the cache")
			op.ErrorResponse(http.StatusConflict, "Model is loaded")
		})
	})
}

func modelUnloadHandlers(manager *cache.Manager, router *httprouter.Router, documentation *openapi.MarkdownDoc) error {
	return router.Register("model/{path}/unload", jsonschema.MustFor[modelPath](), func(path httprequest.PathItem) {
		path.Tag("Models")

		// POST
		path.Post(func(w http.ResponseWriter, r *http.Request) {
			name := r.PathValue("path")
			if model, err := manager.UnloadModel(r.Context(), name); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err), name)
			} else {
				httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), model)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("Unload Model")
			op.Description(documentation.Section(3, "POST /model/{path}/unload").Body)
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.Model](), "Unloaded model")
			op.ErrorResponse(http.StatusBadRequest, "Invalid path")
			op.ErrorResponse(http.StatusNotFound, "Model not loaded")
			op.ErrorResponse(http.StatusConflict, "Model is in use by a task")
		})
	})
}

// acceptsStream returns true when the request names text/event-stream in
// its Accept headers, and accepts it, rather than accepting it as a
// wildcard, such as */*, which JSON is the response to
func acceptsStream(r *http.Request) (bool, error) {
	named := false
	for _, header := range r.Header.Values(types.ContentAcceptHeader) {
		if strings.Contains(strings.ToLower(header), types.ContentTypeTextStream) {
			named = true
		}
	}
	if !named {
		return false, nil
	}
	return types.AcceptsContentType(r, types.ContentTypeTextStream)
}

// downloadModel downloads the model in the request, and loads it when the
// request says to, calling the progress function, when it isn't nil, as
// it downloads
func downloadModel(r *http.Request, manager *cache.Manager, req schema.ModelDownloadRequest, fn cache.ProgressFn) (*schema.Model, error) {
	name := strings.TrimSpace(req.Name)
	if name == "" {
		return nil, llama.ErrInvalidArgument.With("model name is required")
	}
	if !req.Load {
		if req.KeepAlive != "" {
			return nil, llama.ErrInvalidArgument.With("keep-alive is only for a model which is loaded")
		}
		return manager.DownloadModel(r.Context(), name, fn)
	}
	var keepAlive time.Duration
	if req.KeepAlive != "" {
		var err error
		if keepAlive, err = time.ParseDuration(req.KeepAlive); err != nil {
			return nil, llama.ErrInvalidArgument.Withf("keep-alive: %v", err)
		}
	}
	return manager.LoadModel(r.Context(), name, keepAlive, fn)
}

// downloadModelStream downloads the model, streaming progress events as
// each file downloads, and then a result event with the model, or an error
// event
func downloadModelStream(manager *cache.Manager, w http.ResponseWriter, r *http.Request, req schema.ModelDownloadRequest) {
	stream := httpresponse.NewTextStream(w)
	if stream == nil {
		httpresponse.Error(w, httpresponse.ErrInternalError.With("streaming isn't supported"))
		return
	}
	defer stream.Close()

	model, err := downloadModel(r, manager, req, func(file string, received, total int64) error {
		event := schema.ProgressEvent{File: file, Received: received, Total: total}
		if total > 0 {
			event.Percent = 100 * float64(received) / float64(total)
		}
		stream.Write(schema.EventProgress, event)
		return nil
	})
	if err != nil {
		stream.Write(schema.EventError, schema.ErrorEvent{Error: llama.HTTPErr(err).Error()})
	} else {
		stream.Write(schema.EventResult, model)
	}
}
