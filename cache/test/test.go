// Package test has a cache manager, a fake engine, a server of model files,
// and a HTTP server whose exchanges are checked against its OpenAPI
// specification, for tests
package test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"sync/atomic"
	"testing"

	// Packages
	client "github.com/mutablelogic/go-client"
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Engine is a fake engine, which counts its loads and unloads, and fails to
// load when Err is set, and to unload when CloseErr is set. It loads a model
// whose model file is in its directory. When Wait isn't nil, a load sends
// on Loading, when it isn't nil, then waits for Wait to be closed. When
// Speak isn't nil, its models are speakers, which speak with it.
type Engine struct {
	Kind     schema.Engine
	Err      error
	CloseErr error
	Loading  chan struct{}
	Wait     chan struct{}
	Speak    SpeakFn

	loads, unloads atomic.Int32
}

// SpeakFn speaks, as a speaker does
type SpeakFn func(ctx context.Context, req llama.SpeakRequest, clip *llama.VoiceClip, fn llama.AudioFn) (llama.SpeakResult, error)

type instance struct {
	engine *Engine
}

// speaker is a model of an engine which speaks
type speaker struct {
	*instance
}

var _ llama.Engine = (*Engine)(nil)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// Model is the path of a small llama.cpp model, in the repository's testdata
var Model = Testdata("stories260K.gguf")

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// NewManager returns a manager of a new directory, with the options, which
// is closed when the test ends, or fails the test
func NewManager(t *testing.T, opts ...cache.Opt) *cache.Manager {
	t.Helper()
	manager, err := cache.New(context.Background(), t.TempDir(), opts...)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := manager.Close(); err != nil {
			t.Error(err)
		}
	})
	return manager
}

// NewFileServer returns a server of the file at path, whatever the
// request's path, which is closed when the test ends
func NewFileServer(t *testing.T, path string) *httptest.Server {
	t.Helper()
	return NewHandlerServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.ServeFile(w, r, path)
	}))
}

// NewHandlerServer returns a server of the handler, which is closed when
// the test ends
func NewHandlerServer(t *testing.T, handler http.Handler) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	return srv
}

// WithServer returns an option of the manager which sends its downloads to
// the server, whatever their URL's host, such as Hugging Face's
func WithServer(t *testing.T, srv *httptest.Server) cache.Opt {
	t.Helper()
	target, err := url.Parse(srv.URL)
	if err != nil {
		t.Fatal(err)
	}
	return cache.WithClientOpts(client.OptTransport(func(http.RoundTripper) http.RoundTripper {
		return roundTripper(func(r *http.Request) (*http.Response, error) {
			r = r.Clone(r.Context())
			r.URL.Scheme, r.URL.Host = target.Scheme, target.Host
			return http.DefaultTransport.RoundTrip(r)
		})
	}))
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Testdata returns the absolute path of a file in the repository's testdata
func Testdata(name string) string {
	_, file, _, _ := runtime.Caller(0)
	return filepath.Join(filepath.Dir(file), "..", "..", "testdata", name)
}

// Name returns the engine's name
func (e *Engine) Name() schema.Engine {
	return e.Kind
}

// Load loads the model, when its model file is in the directory
func (e *Engine) Load(_ context.Context, model *schema.Model, dir string) (llama.Instance, error) {
	if e.Wait != nil {
		if e.Loading != nil {
			e.Loading <- struct{}{}
		}
		<-e.Wait
	}
	if e.Err != nil {
		return nil, e.Err
	}
	file := model.File(schema.FileModel)
	if file == nil {
		return nil, llama.ErrNotImplemented.Withf("%s: no model file", model.Path)
	}
	if _, err := os.Stat(filepath.Join(dir, file.Name)); err != nil {
		return nil, err
	}
	e.loads.Add(1)
	if e.Speak != nil {
		return speaker{&instance{engine: e}}, nil
	}
	return &instance{engine: e}, nil
}

// Loads returns how many models the engine has loaded
func (e *Engine) Loads() int {
	return int(e.loads.Load())
}

// Unloads returns how many models the engine has unloaded
func (e *Engine) Unloads() int {
	return int(e.unloads.Load())
}

// Speak speaks with the engine's function
func (s speaker) Speak(ctx context.Context, req llama.SpeakRequest, clip *llama.VoiceClip, fn llama.AudioFn) (llama.SpeakResult, error) {
	return s.engine.Speak(ctx, req, clip, fn)
}

// Silence speaks the number of samples of silence, at the sample rate, in
// one channel, to the audio function, when it isn't nil, as a Speak function
func Silence(samples, sampleRate int) SpeakFn {
	return func(_ context.Context, _ llama.SpeakRequest, _ *llama.VoiceClip, fn llama.AudioFn) (llama.SpeakResult, error) {
		if fn != nil {
			if err := fn(make([]float32, samples), sampleRate, 1); err != nil {
				return llama.SpeakResult{}, err
			}
		}
		return llama.SpeakResult{SampleRate: sampleRate, Channels: 1, Samples: uint64(samples), Duration: float64(samples) / float64(sampleRate)}, nil
	}
}

// SpeakAfter calls the function with the clip to clone, or nil, before it
// speaks, unless the function returns an error, as a Speak function, such
// as to wait while a task speaks
func SpeakAfter(before func(*llama.VoiceClip) error, speak SpeakFn) SpeakFn {
	return func(ctx context.Context, req llama.SpeakRequest, clip *llama.VoiceClip, fn llama.AudioFn) (llama.SpeakResult, error) {
		if err := before(clip); err != nil {
			return llama.SpeakResult{}, err
		}
		return speak(ctx, req, clip, fn)
	}
}

func (i *instance) Close() error {
	i.engine.unloads.Add(1)
	return i.engine.CloseErr
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// roundTripper is a function which is an http.RoundTripper
type roundTripper func(*http.Request) (*http.Response, error)

func (fn roundTripper) RoundTrip(r *http.Request) (*http.Response, error) {
	return fn(r)
}
