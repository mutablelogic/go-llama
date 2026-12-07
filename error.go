package llama

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"strings"

	// Packages
	httpresponse "github.com/mutablelogic/go-server/pkg/httpresponse"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// Err is an error of the bindings, and the cache, which each returns, or
// wraps with more detail, so errors.Is matches it
type Err int

///////////////////////////////////////////////////////////////////////////////
// ERROR CODES

const (
	ErrSuccess Err = iota
	ErrInvalidContext
	ErrInvalidModel
	ErrInvalidArgument
	ErrIndexOutOfRange
	ErrKeyNotFound
	ErrTypeMismatch
	ErrInvalidToken
	ErrInvalidBatch
	ErrBatchFull
	ErrNoKVSlot
	ErrOpenFailed
	ErrNotFound
	ErrModelNotLoaded
	ErrNotEmbeddingModel
	ErrConflict
	ErrNotImplemented
	ErrInternal
)

///////////////////////////////////////////////////////////////////////////////
// STRINGIFY

func (e Err) String() string {
	switch e {
	case ErrSuccess:
		return "success"
	case ErrInvalidContext:
		return "invalid context"
	case ErrInvalidModel:
		return "invalid model"
	case ErrInvalidArgument:
		return "invalid argument"
	case ErrIndexOutOfRange:
		return "index out of range"
	case ErrKeyNotFound:
		return "metadata key not found"
	case ErrTypeMismatch:
		return "metadata type mismatch"
	case ErrInvalidToken:
		return "invalid token"
	case ErrInvalidBatch:
		return "invalid batch"
	case ErrBatchFull:
		return "batch is full"
	case ErrNoKVSlot:
		return "no KV cache slot available"
	case ErrOpenFailed:
		return "failed to open file"
	case ErrNotFound:
		return "not found"
	case ErrModelNotLoaded:
		return "model not loaded"
	case ErrNotEmbeddingModel:
		return "model does not support embeddings"
	case ErrConflict:
		return "conflict"
	case ErrNotImplemented:
		return "not implemented"
	case ErrInternal:
		return "internal error"
	default:
		return fmt.Sprintf("error(%d)", int(e))
	}
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

func (e Err) Error() string {
	return e.String()
}

// With returns an error wrapping the error code, with a message
func (e Err) With(args ...any) error {
	return fmt.Errorf("%w: %s", e, fmt.Sprint(args...))
}

// Withf returns an error wrapping the error code, with a formatted message.
// As with fmt.Errorf, the format may use %w to wrap errors, so that they can
// still be matched with errors.Is and errors.As.
func (e Err) Withf(format string, args ...any) error {
	return fmt.Errorf("%w: %w", e, fmt.Errorf(format, args...))
}

// HTTP returns the HTTP status of the error code: a request which isn't
// valid is a bad request, a model which isn't loaded, or which is busy, is
// unavailable, and an error in the bindings is an internal error
func (e Err) HTTP() httpresponse.Err {
	switch e {
	case ErrNotFound, ErrKeyNotFound:
		return httpresponse.ErrNotFound
	case ErrInvalidArgument, ErrIndexOutOfRange, ErrTypeMismatch, ErrInvalidToken, ErrNotEmbeddingModel:
		return httpresponse.ErrBadRequest
	case ErrConflict:
		return httpresponse.ErrConflict
	case ErrNotImplemented:
		return httpresponse.ErrNotImplemented
	case ErrModelNotLoaded, ErrBatchFull, ErrNoKVSlot:
		return httpresponse.ErrServiceUnavailable
	default:
		return httpresponse.ErrInternalError
	}
}

// HTTPStatus returns the HTTP status code of an error, which wraps one, as
// httpresponse.Err, or is a server's response, as httpresponse.ErrResponse,
// such as a failed download's. Returns false when it hasn't one.
func HTTPStatus(err error) (int, bool) {
	if code, ok := errors.AsType[httpresponse.Err](err); ok {
		return int(code), true
	} else if response, ok := errors.AsType[httpresponse.ErrResponse](err); ok && response.Code != 0 {
		return response.Code, true
	}
	return 0, false
}

// HTTPErr translates an error into an error wrapping a HTTP status code,
// which httpresponse.Error uses for the response. The message is prefixed
// with the status text, and errors.Is and errors.As still match the original
// error. An Err's own text isn't in the message, when it starts it, and the
// status says the same, so the message is "Not Found: model ...", rather
// than "Not Found: not found: model ...".
//
// An Err is translated with its HTTP method, even when it wraps a HTTP
// status code, such as a failed download's; fs errors (fs.ErrNotExist and so
// on) to the corresponding status code; and a deadline to a gateway timeout.
// Other errors which already wrap a HTTP status code are returned unchanged,
// a server's response is its status, and any other error is an internal
// error. Returns nil when err is nil.
func HTTPErr(err error) error {
	if err == nil {
		return nil
	}

	// An error of the bindings, which is the error's status, rather than an
	// error it wraps
	if e, ok := errors.AsType[Err](err); ok {
		return newHTTPError(e, err)
	}

	// Already a HTTP error, or the response of a server, which has its
	// status
	if _, ok := errors.AsType[httpresponse.Err](err); ok {
		return err
	} else if status, ok := HTTPStatus(err); ok {
		return httpresponse.Err(status).Withf("%w", err)
	}

	// A request whose body ends before it should, such as an upload which
	// is interrupted, is a bad request, and one which takes too long is a
	// timeout
	switch {
	case errors.Is(err, io.ErrUnexpectedEOF):
		return httpresponse.ErrBadRequest.Withf("%w", err)
	case errors.Is(err, context.DeadlineExceeded):
		return httpresponse.Err(http.StatusGatewayTimeout).Withf("%w", err)
	}

	// A filesystem error
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return httpresponse.ErrNotFound.Withf("%w", err)
	case errors.Is(err, fs.ErrExist):
		return httpresponse.ErrConflict.Withf("%w", err)
	case errors.Is(err, fs.ErrPermission):
		return httpresponse.ErrForbidden.Withf("%w", err)
	case errors.Is(err, fs.ErrInvalid):
		return httpresponse.ErrBadRequest.Withf("%w", err)
	case errors.Is(err, fs.ErrClosed):
		return httpresponse.ErrServiceUnavailable.Withf("%w", err)
	}

	// Any other error
	return httpresponse.ErrInternalError.Withf("%w", err)
}

///////////////////////////////////////////////////////////////////////////////
// HTTP ERROR

// httpError is an error with a HTTP status, which wraps both the status and
// the error, so errors.Is and errors.As match either, and whose message is
// the status's text, and its detail
type httpError struct {
	status httpresponse.Err
	err    error
	detail string
}

// newHTTPError returns the error, which is the Err, with its status, and its
// message, without the Err's text, when it starts the message, and the
// status says the same, such as "not found" for "Not Found"
func newHTTPError(e Err, err error) error {
	detail := err.Error()
	switch e {
	case ErrNotFound, ErrConflict, ErrNotImplemented, ErrInternal:
		if detail == e.Error() {
			detail = ""
		} else if rest, ok := strings.CutPrefix(detail, e.Error()+": "); ok {
			detail = rest
		}
	}
	return &httpError{status: e.HTTP(), err: err, detail: detail}
}

// Error returns the status's text, and the detail, when there is some, such
// as "Not Found: model ..."
func (e *httpError) Error() string {
	if e.detail == "" {
		return e.status.Error()
	}
	return e.status.Error() + ": " + e.detail
}

// Unwrap returns the status, and the error
func (e *httpError) Unwrap() []error {
	return []error{e.status, e.err}
}
