package schema

import (
	// Packages
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// ModelDownloadRequest is a request to download a model into the cache,
// and load it into memory, when it's to be loaded
type ModelDownloadRequest struct {
	Name      string `json:"name" help:"Path of a common model, or URL of a file: hf://org/repo/file, a Hugging Face URL, or any other http or https URL" example:"ggerganov/whisper.cpp/ggml-tiny-q5_1"`
	Load      bool   `json:"load,omitempty" help:"Load the model into memory once it's downloaded" optional:""`
	KeepAlive string `json:"keep_alive,omitempty" help:"How long the model stays loaded while it isn't used, such as 5m, or always when it's empty or zero" example:"5m" optional:""`
}

// VoiceForm is the form which uploads a voice: its name, what's known of
// it, and the clip, a WAV, MP3 or FLAC file of 3 to 30 seconds
type VoiceForm struct {
	VoiceMeta
	Name string     `json:"name" help:"Name of the voice, an identifier" example:"david"`
	File types.File `json:"file" help:"Clip of the voice, a WAV, MP3 or FLAC file of 3 to 30 seconds"`
}

// ProgressEvent is the data of a progress event, streamed as a model's
// files download
type ProgressEvent struct {
	File     string  `json:"file" help:"Name of the file which is downloading"`
	Received int64   `json:"received" help:"Bytes of the file received"`
	Total    int64   `json:"total,omitempty" help:"Size of the file, in bytes, when it's known"`
	Percent  float64 `json:"percent,omitempty" help:"Percentage of the file received, from 0 to 100, when its size is known"`
}

// ErrorEvent is the data of an error event, which ends a stream when it
// fails
type ErrorEvent struct {
	Error string `json:"error" help:"Why the request failed"`
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// The names of the events in a stream
const (
	EventProgress = "progress" // A file's progress, as a ProgressEvent
	EventResult   = "result"   // The result, which ends the stream
	EventError    = "error"    // An error, as an ErrorEvent, which ends the stream
)

///////////////////////////////////////////////////////////////////////////////
// STRINGIFY

func (r ModelDownloadRequest) String() string {
	return types.Stringify(r)
}
