package test_test

import (
	"errors"
	"net/http"
	"testing"

	// Packages
	cache "github.com/mutablelogic/go-llama/cache"
	test "github.com/mutablelogic/go-llama/cache/test"
	httprequest "github.com/mutablelogic/go-server/pkg/httprequest"
	httpresponse "github.com/mutablelogic/go-server/pkg/httpresponse"
	httprouter "github.com/mutablelogic/go-server/pkg/httprouter"
	jsonschema "github.com/mutablelogic/go-server/pkg/jsonschema"
	assert "github.com/stretchr/testify/assert"
)

type item struct {
	Name string `json:"name"`
}

// register registers GET /item, which returns an item, or when it's asked
// for one, an item whose name is a number, or a teapot, which isn't
// documented
func register(router *httprouter.Router) error {
	return router.Register("item", nil, func(path httprequest.PathItem) {
		path.Get(func(w http.ResponseWriter, r *http.Request) {
			if r.URL.Query().Has("number") {
				httpresponse.JSON(w, http.StatusOK, 0, map[string]int{"name": 1})
				return
			} else if r.URL.Query().Has("teapot") {
				httpresponse.Error(w, httpresponse.Err(http.StatusTeapot))
				return
			}
			httpresponse.JSON(w, http.StatusOK, 0, item{Name: "x"})
		}, func(op httprequest.PathOperation) {
			op.Summary("Get an item")
			op.JSONResponse(http.StatusOK, jsonschema.MustFor[item](), "The item")
		})
	})
}

func Test_Server_001(t *testing.T) {
	// A response as documented conforms, and one whose status isn't
	// documented doesn't
	assert := assert.New(t)
	server := test.NewServerFunc(t, register)

	var got item
	assert.Equal(http.StatusOK, server.JSON(t, http.MethodGet, "item", nil, &got))
	assert.Equal("x", got.Name)
	assert.Empty(server.Verify())

	status, _ := server.Do(t, http.MethodGet, "item?teapot", nil)
	assert.Equal(http.StatusTeapot, status)
	if errs := server.Verify(); assert.Len(errs, 1) {
		assert.ErrorContains(errs[0], "status 418 is not documented")
	}

	// A response body which isn't its schema doesn't conform
	server.Reset()
	status, _ = server.Do(t, http.MethodGet, "item?number", nil)
	assert.Equal(http.StatusOK, status)
	if errs := server.Verify(); assert.Len(errs, 1) {
		assert.ErrorContains(errs[0], "response body")
	}

	// Reset, so the test doesn't fail when it ends
	server.Reset()
	assert.Empty(server.Exchanges())
}

// registerResponses registers the paths whose handlers write their
// responses in ways the recorder must follow: changing a header once it's
// sent, writing a second status, writing before a status, streaming, and a
// POST whose body is optional
func registerResponses(router *httprouter.Router) error {
	return errors.Join(
		router.Register("header", nil, func(path httprequest.PathItem) {
			path.Get(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/plain")
				w.WriteHeader(http.StatusOK)
				w.Header().Set("Content-Type", "application/json")
				w.Write([]byte(`{"name":"x"}`))
			}, func(op httprequest.PathOperation) {
				op.JSONResponse(http.StatusOK, jsonschema.MustFor[item](), "The item")
			})
		}),
		router.Register("twice", nil, func(path httprequest.PathItem) {
			path.Get(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusCreated)
				w.WriteHeader(http.StatusInternalServerError)
				w.Write([]byte(`{"name":"x"}`))
			}, func(op httprequest.PathOperation) {
				op.JSONResponse(http.StatusCreated, jsonschema.MustFor[item](), "The item")
			})
		}),
		router.Register("early", nil, func(path httprequest.PathItem) {
			path.Get(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.Write([]byte(`{"name":"x"}`))
				w.WriteHeader(http.StatusInternalServerError)
			}, func(op httprequest.PathOperation) {
				op.JSONResponse(http.StatusOK, jsonschema.MustFor[item](), "The item")
			})
		}),
		router.Register("stream", nil, func(path httprequest.PathItem) {
			path.Get(func(w http.ResponseWriter, r *http.Request) {
				if _, ok := w.(http.Flusher); !ok {
					httpresponse.Error(w, httpresponse.ErrInternalError.With("can't flush"))
					return
				}
				httpresponse.JSON(w, http.StatusOK, 0, item{Name: "x"})
			}, func(op httprequest.PathOperation) {
				op.JSONResponse(http.StatusOK, jsonschema.MustFor[item](), "The item")
			})
		}),
		router.Register("optional", nil, func(path httprequest.PathItem) {
			path.Post(func(w http.ResponseWriter, r *http.Request) {
				httpresponse.JSON(w, http.StatusOK, 0, item{Name: "x"})
			}, func(op httprequest.PathOperation) {
				op.RequestBody(jsonschema.MustFor[item]())
				op.JSONResponse(http.StatusOK, jsonschema.MustFor[item](), "The item")
			})
		}),
	)
}

func Test_Server_002(t *testing.T) {
	// The status and headers recorded are those sent, the writer flushes,
	// and an optional request body can be left out
	assert := assert.New(t)
	server := test.NewServerFunc(t, registerResponses)

	// The header sent is text/plain, which isn't documented
	status, _ := server.Do(t, http.MethodGet, "header", nil)
	assert.Equal(http.StatusOK, status)
	if errs := server.Verify(); assert.Len(errs, 1) {
		assert.ErrorContains(errs[0], "text/plain")
	}
	server.Reset()

	// The first status is sent, and a write before a status sends 200
	for path, want := range map[string]int{"twice": http.StatusCreated, "early": http.StatusOK} {
		status, _ := server.Do(t, http.MethodGet, path, nil)
		assert.Equal(want, status, path)
		if exchanges := server.Exchanges(); assert.NotEmpty(exchanges) {
			assert.Equal(want, exchanges[len(exchanges)-1].Status, path)
		}
	}

	// The writer flushes, and a POST without its optional body conforms
	status, _ = server.Do(t, http.MethodGet, "stream", nil)
	assert.Equal(http.StatusOK, status)
	status, _ = server.Do(t, http.MethodPost, "optional", nil)
	assert.Equal(http.StatusOK, status)
	assert.Empty(server.Verify())
}

func Test_Manager_001(t *testing.T) {
	// A manager downloads from the file server, and loads with the engine
	assert := assert.New(t)
	engine := &test.Engine{Kind: "llamacpp"}
	srv := test.NewFileServer(t, test.Model)
	manager := test.NewManager(t, test.WithServer(t, srv), withEngine(engine))
	model, err := manager.LoadModel(t.Context(), "https://huggingface.co/org/repo/resolve/main/stories-Q8_0.gguf", 0, nil)
	if assert.NoError(err) {
		assert.Equal("org/repo/stories-Q8_0", model.Path)
	}
	assert.Equal(1, engine.Loads())
}

func withEngine(engine *test.Engine) cache.Opt {
	return cache.WithEngine(engine)
}
