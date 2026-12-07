package llamacpp

/*
#include "error.h"
*/
import "C"
import (
	llama "github.com/mutablelogic/go-llama"
)

///////////////////////////////////////////////////////////////////////////////
// ERRORS

var (
	ErrInvalidModel    = llama.ErrInvalidModel
	ErrInvalidContext  = llama.ErrInvalidContext
	ErrInvalidArgument = llama.ErrInvalidArgument
	ErrNoKVSlot        = llama.ErrNoKVSlot
	ErrBatchFull       = llama.ErrBatchFull
	ErrInvalidBatch    = llama.ErrInvalidBatch
	ErrKeyNotFound     = llama.ErrKeyNotFound
	ErrIndexOutOfRange = llama.ErrIndexOutOfRange
	ErrInvalidToken    = llama.ErrInvalidToken
	ErrNotImplemented  = llama.ErrNotImplemented
	ErrInternal        = llama.ErrInternal
)

///////////////////////////////////////////////////////////////////////////////
// HELPERS

// getLastError returns the C code's last error, which is an internal error
func getLastError() error {
	return lastError(ErrInternal)
}

// lastError returns the C code's last error, with the error code, and
// clears it
func lastError(code llama.Err) error {
	cErr := C.llama_go_last_error()
	if cErr == nil {
		return code
	}
	err := code.With(C.GoString(cErr))
	C.llama_go_clear_error()
	return err
}
