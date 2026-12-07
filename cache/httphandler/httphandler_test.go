package httphandler_test

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"mime/multipart"
	"net/http"
	"net/url"
	"os"
	"strings"
	"testing"

	// Packages
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	test "github.com/mutablelogic/go-llama/cache/test"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

const modelURL = "https://example.com/org/repo/stories-Q8_0.gguf"

// newServer returns a server of a manager which downloads the test model
// from any URL, and loads models with a fake engine for llama.cpp
func newServer(t *testing.T) (*test.Server, *test.Engine) {
	t.Helper()
	engine := &test.Engine{Kind: schema.EngineLlamaCpp}
	manager := test.NewManager(t, test.WithServer(t, test.NewFileServer(t, test.Model)), cache.WithEngine(engine))
	return test.NewServer(t, manager), engine
}

// modelPath returns the path of a model's API, with its path escaped
func modelPath(path string, rest ...string) string {
	return strings.Join(append([]string{"model", url.PathEscape(path)}, rest...), "/")
}

func Test_Model_001(t *testing.T) {
	// A model is downloaded, got, listed, loaded, unloaded and deleted
	assert := assert.New(t)
	server, engine := newServer(t)

	// Downloaded
	var model schema.Model
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodPost, "model", schema.ModelDownloadRequest{Name: modelURL}, &model))
	assert.Equal(schema.ModelCached, model.Status)
	assert.Equal(schema.EngineLlamaCpp, model.Engine)

	// Got, by its escaped path
	var got schema.Model
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, modelPath(model.Path), nil, &got))
	assert.Equal(model, got)

	// Listed, with the common models
	var list schema.ModelList
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "model?status=cached", nil, &list))
	if assert.Len(list.Body, 1) {
		assert.Equal(model.Path, list.Body[0].Path)
	}
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "model?engine=whisper&limit=2", nil, &list))
	assert.Len(list.Body, 2)
	assert.Greater(list.Count, uint64(2))

	// Loaded, with a keep-alive, so it expires
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodPost, "model", schema.ModelDownloadRequest{Name: modelURL, Load: true, KeepAlive: "5m"}, &model))
	assert.Equal(schema.ModelLoaded, model.Status)
	assert.NotZero(model.ExpiresAt)
	assert.Equal(1, engine.Loads())

	// A loaded model isn't deleted
	status, _ := server.Do(t, http.MethodDelete, modelPath(model.Path), nil)
	assert.Equal(http.StatusConflict, status)

	// Unloaded, then deleted
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodPost, modelPath(model.Path, "unload"), nil, &model))
	assert.Equal(schema.ModelCached, model.Status)
	status, _ = server.Do(t, http.MethodPost, modelPath(model.Path, "unload"), nil)
	assert.Equal(http.StatusNotFound, status)
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodDelete, modelPath(model.Path), nil, &model))
	status, _ = server.Do(t, http.MethodGet, modelPath(model.Path), nil)
	assert.Equal(http.StatusNotFound, status)
}

func Test_Model_002(t *testing.T) {
	// Requests which aren't valid
	server, _ := newServer(t)
	for _, test := range []struct {
		method, path string
		body         any
		status       int
	}{
		{http.MethodPost, "model", schema.ModelDownloadRequest{}, http.StatusBadRequest},
		{http.MethodPost, "model", schema.ModelDownloadRequest{Name: modelURL, Load: true, KeepAlive: "soon"}, http.StatusBadRequest},
		{http.MethodPost, "model", schema.ModelDownloadRequest{Name: modelURL, KeepAlive: "5m"}, http.StatusBadRequest},
		{http.MethodPost, "model", schema.ModelDownloadRequest{Name: "org/repo/missing"}, http.StatusNotFound},
		{http.MethodPost, "model", schema.ModelDownloadRequest{Name: "ggerganov/whisper.cpp/ggml-tiny-q5_1", Load: true}, http.StatusNotImplemented},
		{http.MethodGet, "model?status=lost", nil, http.StatusBadRequest},
		{http.MethodGet, "model?engine=onnx", nil, http.StatusBadRequest},
		{http.MethodGet, modelPath("org/repo/missing"), nil, http.StatusNotFound},
		{http.MethodGet, modelPath("../x"), nil, http.StatusBadRequest},
		{http.MethodDelete, modelPath("org/repo/missing"), nil, http.StatusNotFound},
	} {
		status, body := server.Do(t, test.method, test.path, test.body)
		assert.Equal(t, test.status, status, "%s %s: %s", test.method, test.path, body)
	}
}

func Test_Model_003(t *testing.T) {
	// A download's progress streams as events, then its result
	assert := assert.New(t)
	server, _ := newServer(t)
	data, err := json.Marshal(schema.ModelDownloadRequest{Name: modelURL})
	require.NoError(t, err)
	req, err := http.NewRequest(http.MethodPost, server.URL+test.Prefix+"/model", bytes.NewReader(data))
	require.NoError(t, err)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	resp, err := server.Client().Do(req)
	require.NoError(t, err)
	defer resp.Body.Close()
	assert.Equal(http.StatusOK, resp.StatusCode)

	var events []string
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		if event, ok := strings.CutPrefix(scanner.Text(), "event: "); ok {
			events = append(events, event)
		}
	}
	if assert.NotEmpty(events) {
		assert.Equal(schema.EventProgress, events[0])
		assert.Equal(schema.EventResult, events[len(events)-1])
	}
}

// voiceForm returns a form with the fields, and the file as its clip, when
// it isn't empty, and its content type
func voiceForm(t *testing.T, fields map[string]string, file string) ([]byte, string) {
	t.Helper()
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	for key, value := range fields {
		require.NoError(t, form.WriteField(key, value))
	}
	if file != "" {
		w, err := form.CreateFormFile("file", "clip.wav")
		require.NoError(t, err)
		f, err := os.Open(file)
		require.NoError(t, err)
		defer f.Close()
		_, err = io.Copy(w, f)
		require.NoError(t, err)
	}
	require.NoError(t, form.Close())
	return body.Bytes(), form.FormDataContentType()
}

func Test_Voice_001(t *testing.T) {
	// A voice is created, got, listed, updated and deleted
	assert := assert.New(t)
	server, _ := newServer(t)
	body, contentType := voiceForm(t, map[string]string{"name": "jfk", "language": "en", "transcript": "ask not"}, test.Testdata("jfk.wav"))

	// Created
	status, response := server.DoWithContentType(t, http.MethodPost, "voice", contentType, body)
	require.Equal(t, http.StatusCreated, status, string(response))
	var voice schema.Voice
	require.NoError(t, json.Unmarshal(response, &voice))
	assert.Equal("jfk", voice.Name)
	assert.Equal("en", voice.Language)
	assert.Equal("wav", voice.Format)
	assert.InDelta(11, voice.Duration, 0.5)

	// Not again
	status, _ = server.DoWithContentType(t, http.MethodPost, "voice", contentType, body)
	assert.Equal(http.StatusConflict, status)

	// Got and listed
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "voice/jfk", nil, &voice))
	assert.Equal("ask not", voice.Transcript)
	var list schema.VoiceList
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "voice?language=EN", nil, &list))
	assert.Len(list.Body, 1)
	var none schema.VoiceList
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodGet, "voice?language=de", nil, &none))
	assert.Empty(none.Body)

	// Updated, which replaces what's known of it
	var updated schema.Voice
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodPatch, "voice/jfk", schema.VoiceMeta{Description: "a president"}, &updated))
	assert.Equal("a president", updated.Description)
	assert.Empty(updated.Transcript)

	// Deleted
	require.Equal(t, http.StatusOK, server.JSON(t, http.MethodDelete, "voice/jfk", nil, &voice))
	status, _ = server.Do(t, http.MethodGet, "voice/jfk", nil)
	assert.Equal(http.StatusNotFound, status)
}

func Test_Voice_002(t *testing.T) {
	// Requests which aren't valid
	server, _ := newServer(t)
	noFile, noFileType := voiceForm(t, map[string]string{"name": "jfk"}, "")
	badName, badNameType := voiceForm(t, map[string]string{"name": "not a name"}, test.Testdata("jfk.wav"))
	notAudio, notAudioType := voiceForm(t, map[string]string{"name": "model"}, test.Model)
	for _, test := range []struct {
		body        []byte
		contentType string
	}{
		{noFile, noFileType},
		{badName, badNameType},
		{notAudio, notAudioType},
		{[]byte(`{"name":"jfk"}`), "application/json"},
	} {
		status, response := server.DoWithContentType(t, http.MethodPost, "voice", test.contentType, test.body)
		assert.Equal(t, http.StatusBadRequest, status, string(response))
	}
	for _, method := range []string{http.MethodGet, http.MethodPatch, http.MethodDelete} {
		status, _ := server.Do(t, method, "voice/missing", schema.VoiceMeta{})
		assert.Equal(t, http.StatusNotFound, status, method)
	}
}

func Test_Model_004(t *testing.T) {
	// The response is negotiated by the Accept headers: a stream when it's
	// named and accepted, else JSON when it's accepted, else not acceptable
	server, _ := newServer(t)
	data, err := json.Marshal(schema.ModelDownloadRequest{Name: modelURL})
	require.NoError(t, err)
	for accept, want := range map[string]string{
		"":                                     "application/json",
		"*/*":                                  "application/json",
		"text/event-stream, application/json":  "text/event-stream",
		"text/event-stream;q=0":                "",
		"text/event-stream;q=0, application/*": "application/json",
		"image/png":                            "",
	} {
		req, err := http.NewRequest(http.MethodPost, server.URL+test.Prefix+"/model", bytes.NewReader(data))
		require.NoError(t, err)
		req.Header.Set("Content-Type", "application/json")
		if accept != "" {
			req.Header.Set("Accept", accept)
		}
		resp, err := server.Client().Do(req)
		require.NoError(t, err)
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		if want == "" {
			assert.Equal(t, http.StatusNotAcceptable, resp.StatusCode, accept)
		} else if assert.Equal(t, http.StatusOK, resp.StatusCode, accept) {
			assert.True(t, strings.HasPrefix(resp.Header.Get("Content-Type"), want), "%s: %s", accept, resp.Header.Get("Content-Type"))
		}
	}
}

func Test_Voice_003(t *testing.T) {
	// A clip larger than the most a clip can be is refused as it's read,
	// without reading the rest of the form, which here has a second file
	server, _ := newServer(t)
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	require.NoError(t, form.WriteField("name", "big"))
	w, err := form.CreateFormFile("file", "big.wav")
	require.NoError(t, err)
	_, err = w.Write(make([]byte, cache.MaxVoiceSize+1))
	require.NoError(t, err)
	_, err = form.CreateFormFile("file", "second.wav")
	require.NoError(t, err)
	require.NoError(t, form.Close())
	status, response := server.DoWithContentType(t, http.MethodPost, "voice", form.FormDataContentType(), body.Bytes())
	assert.Equal(t, http.StatusBadRequest, status)
	assert.Contains(t, string(response), "larger than")
}
