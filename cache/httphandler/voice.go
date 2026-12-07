package httphandler

import (
	"bytes"
	"errors"
	"io"
	"net/http"
	"net/url"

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

// voiceName is the path parameter of a voice
type voiceName struct {
	Name string `json:"name" help:"Name of the voice" example:"david"`
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

func voiceHandlers(manager *cache.Manager, router *httprouter.Router, documentation *openapi.MarkdownDoc) error {
	router.Spec().AddTag("Voices", documentation.Section(2, "Voices").Body)
	return errors.Join(
		voiceListHandlers(manager, router, documentation),
		voiceGetHandlers(manager, router, documentation),
	)
}

func voiceListHandlers(manager *cache.Manager, router *httprouter.Router, documentation *openapi.MarkdownDoc) error {
	return router.Register("voice", nil, func(path httprequest.PathItem) {
		path.Tag("Voices")

		// GET
		path.Get(func(w http.ResponseWriter, r *http.Request) {
			var req schema.VoiceListRequest
			if err := httprequest.Query(r.URL.Query(), &req); err != nil {
				httpresponse.Error(w, httpresponse.ErrBadRequest.With(err.Error()))
			} else if list, err := manager.ListVoices(r.Context(), req); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err), req.String())
			} else {
				httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), list)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("List Voices")
			op.Description(documentation.Section(3, "GET /voice").Body)
			op.Query(jsonschema.MustFor[schema.VoiceListRequest]())
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.VoiceList](), "Voices")
			op.ErrorResponse(http.StatusBadRequest, "Invalid request")
		})

		// POST, a form with the clip
		path.Post(func(w http.ResponseWriter, r *http.Request) {
			if voice, err := createVoice(r, manager); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err))
			} else {
				httpresponse.JSON(w, http.StatusCreated, httprequest.Indent(r), voice)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("Create Voice")
			op.Description(documentation.Section(3, "POST /voice").Body)
			op.RequestBody(jsonschema.MustFor[schema.VoiceForm](), types.ContentTypeFormData)
			op.JSONResponse(http.StatusCreated, jsonschema.MustFor[schema.Voice](), "Created voice")
			op.ErrorResponse(http.StatusBadRequest, "Invalid form, name, or clip, which is too short, too long or too large, or isn't WAV, MP3 or FLAC")
			op.ErrorResponse(http.StatusConflict, "There's a voice with the name")
		})
	})
}

func voiceGetHandlers(manager *cache.Manager, router *httprouter.Router, documentation *openapi.MarkdownDoc) error {
	return router.Register("voice/{name}", jsonschema.MustFor[voiceName](), func(path httprequest.PathItem) {
		path.Tag("Voices")

		// GET
		path.Get(func(w http.ResponseWriter, r *http.Request) {
			name := r.PathValue("name")
			if voice, err := manager.GetVoice(r.Context(), name); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err), name)
			} else {
				httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), voice)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("Get Voice")
			op.Description(documentation.Section(3, "GET /voice/{name}").Body)
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.Voice](), "Voice")
			op.ErrorResponse(http.StatusBadRequest, "Invalid name")
			op.ErrorResponse(http.StatusNotFound, "Voice not found")
		})

		// PATCH, which replaces what's known of the voice
		path.Patch(func(w http.ResponseWriter, r *http.Request) {
			name := r.PathValue("name")
			var meta schema.VoiceMeta
			if err := httprequest.Read(r, &meta); err != nil {
				httpresponse.Error(w, httpresponse.ErrBadRequest.Withf("%w", err))
			} else if voice, err := manager.UpdateVoice(r.Context(), name, meta); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err), name)
			} else {
				httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), voice)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("Update Voice")
			op.Description(documentation.Section(3, "PATCH /voice/{name}").Body)
			op.RequestBody(jsonschema.MustFor[schema.VoiceMeta]())
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.Voice](), "Updated voice")
			op.ErrorResponse(http.StatusBadRequest, "Invalid name or request")
			op.ErrorResponse(http.StatusNotFound, "Voice not found")
		})

		// DELETE
		path.Delete(func(w http.ResponseWriter, r *http.Request) {
			name := r.PathValue("name")
			if voice, err := manager.DeleteVoice(r.Context(), name); err != nil {
				httpresponse.Error(w, llama.HTTPErr(err), name)
			} else {
				httpresponse.JSON(w, http.StatusOK, httprequest.Indent(r), voice)
			}
		}, func(op httprequest.PathOperation) {
			op.Summary("Delete Voice")
			op.Description(documentation.Section(3, "DELETE /voice/{name}").Body)
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[schema.Voice](), "Deleted voice, as it was")
			op.ErrorResponse(http.StatusBadRequest, "Invalid name")
			op.ErrorResponse(http.StatusNotFound, "Voice not found")
			op.ErrorResponse(http.StatusConflict, "Voice is in use by a task")
		})
	})
}

// createVoice reads the form, whose clip is the file named "file", and
// creates the voice. The clip is read into memory, up to the most a clip
// can be, as the form's other fields can follow it.
func createVoice(r *http.Request, manager *cache.Manager) (*schema.Voice, error) {
	if contentType, _ := types.ParseContentType(r.Header.Get(types.ContentTypeHeader)); contentType != types.ContentTypeFormData {
		return nil, llama.ErrInvalidArgument.Withf("a voice is uploaded as %s", types.ContentTypeFormData)
	}
	var clip []byte
	var found bool
	values, err := httprequest.Binary(r, func(field string, _ url.Values, file types.File) error {
		if field != "file" {
			return llama.ErrInvalidArgument.Withf("unexpected file in field %q", field)
		} else if found {
			return llama.ErrInvalidArgument.With("more than one file")
		}
		found = true
		data, err := io.ReadAll(io.LimitReader(file.Body, cache.MaxVoiceSize+1))
		if err != nil {
			return llama.ErrInvalidArgument.Withf("reading %q: %v", file.Path, err)
		} else if len(data) > cache.MaxVoiceSize {
			return llama.ErrInvalidArgument.Withf("clip is larger than %d bytes", cache.MaxVoiceSize)
		}
		clip = data
		return nil
	})
	if err != nil {
		if _, ok := errors.AsType[llama.Err](err); ok {
			return nil, err
		}
		return nil, llama.ErrInvalidArgument.Withf("%v", err)
	} else if !found {
		return nil, llama.ErrInvalidArgument.With("no clip in the form's file")
	}
	var form schema.VoiceForm
	if err := httprequest.Query(values, &form); err != nil {
		return nil, llama.ErrInvalidArgument.Withf("%v", err)
	}
	return manager.CreateVoice(r.Context(), form.Name, form.VoiceMeta, bytes.NewReader(clip))
}
