package llama_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	httpresponse "github.com/mutablelogic/go-server/pkg/httpresponse"
	assert "github.com/stretchr/testify/assert"
)

func Test_Err_001(t *testing.T) {
	// With and Withf wrap the code, and Withf wraps a %w error too
	assert := assert.New(t)
	err := llama.ErrNotFound.With("model ", "x")
	assert.ErrorIs(err, llama.ErrNotFound)
	assert.Equal("not found: model x", err.Error())

	err = llama.ErrInvalidArgument.Withf("reading %q: %w", "x", io.ErrUnexpectedEOF)
	assert.ErrorIs(err, llama.ErrInvalidArgument)
	assert.ErrorIs(err, io.ErrUnexpectedEOF)
	assert.Equal(`invalid argument: reading "x": unexpected EOF`, err.Error())
}

func Test_HTTPErr_001(t *testing.T) {
	// Errors are translated to their HTTP status, with the status's text
	// and the detail, and still match the original error
	for _, test := range []struct {
		err     error
		status  int
		message string
	}{
		{llama.ErrNotFound, http.StatusNotFound, "Not Found"},
		{llama.ErrNotFound.With("model x"), http.StatusNotFound, "Not Found: not found: model x"},
		{llama.ErrKeyNotFound.With("general.name"), http.StatusNotFound, "Not Found: metadata key not found: general.name"},
		{llama.ErrInvalidArgument.With("not an identifier"), http.StatusBadRequest, "Bad Request: invalid argument: not an identifier"},
		{llama.ErrNotEmbeddingModel, http.StatusBadRequest, "Bad Request: model does not support embeddings"},
		{llama.ErrConflict.With("voice exists"), http.StatusConflict, "Conflict: conflict: voice exists"},
		{llama.ErrNotImplemented.With("partial memory removal"), http.StatusNotImplemented, "Not Implemented: not implemented: partial memory removal"},
		{llama.ErrModelNotLoaded, http.StatusServiceUnavailable, "Service Unavailable: model not loaded"},
		{llama.ErrNoKVSlot, http.StatusServiceUnavailable, "Service Unavailable: no KV cache slot available"},
		{llama.ErrInternal.With("whisper_full failed"), http.StatusInternalServerError, "Internal Server Error: internal error: whisper_full failed"},
		{llama.ErrInvalidModel, http.StatusInternalServerError, "Internal Server Error: invalid model"},
		{fmt.Errorf("loading: %w", llama.ErrNotFound), http.StatusNotFound, "Not Found: loading: not found"},
		{httpresponse.ErrForbidden.With("no"), http.StatusForbidden, "no"},
		{httpresponse.ErrResponse{Code: http.StatusBadGateway, Reason: "upstream"}, http.StatusBadGateway, ""},
		{&httpresponse.ErrResponse{Code: http.StatusBadGateway, Reason: "upstream"}, http.StatusBadGateway, ""},
		{fs.ErrNotExist, http.StatusNotFound, ""},
		{fs.ErrExist, http.StatusConflict, ""},
		{fs.ErrPermission, http.StatusForbidden, ""},
		{io.ErrUnexpectedEOF, http.StatusBadRequest, ""},
		{context.DeadlineExceeded, http.StatusGatewayTimeout, ""},
		{errors.New("other"), http.StatusInternalServerError, ""},
	} {
		t.Run(test.err.Error(), func(t *testing.T) {
			assert := assert.New(t)
			err := llama.HTTPErr(test.err)
			status, ok := llama.HTTPStatus(err)
			if assert.True(ok) {
				assert.Equal(test.status, status)
			}
			assert.ErrorIs(err, test.err)
			if test.message != "" {
				assert.Contains(err.Error(), test.message)
			}
		})
	}
	assert.NoError(t, llama.HTTPErr(nil))
}

func Test_HTTPErr_002(t *testing.T) {
	// An Err wrapping a HTTP status, such as a failed download's, has the
	// Err's status
	err := llama.ErrOpenFailed.Withf("download: %w", httpresponse.ErrNotFound)
	status, ok := llama.HTTPStatus(llama.HTTPErr(err))
	if assert.True(t, ok) {
		assert.Equal(t, http.StatusInternalServerError, status)
	}
}
