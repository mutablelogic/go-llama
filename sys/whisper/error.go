package whisper

import (
	// Packages
	llama "github.com/mutablelogic/go-llama"
)

///////////////////////////////////////////////////////////////////////////////
// ERRORS

// The errors are llama.Err, so errors.Is matches either, and llama.HTTPErr
// translates them
var (
	ErrTranscriptionFailed = llama.ErrInternal.With("whisper_full failed")
	ErrBadParameter        = llama.ErrInvalidArgument
)
