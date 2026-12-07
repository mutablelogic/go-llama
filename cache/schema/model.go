// Package schema has the cache's models: what each is, where it is in the
// cache, its files, and what can be changed about it
package schema

import (
	"time"

	// Packages
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// ModelMeta is what can be changed about a model
type ModelMeta struct {
}

// Model is a model in the cache, which is a directory of its files. Each
// variant of a repository, such as a quantization, is a model of its own,
// and the models of a repository are grouped by it. The family is the base
// name of the model, such as Qwen3-TTS, whichever repository it's from.
type Model struct {
	ModelMeta
	Path      string      `json:"path" readonly:"" help:"Directory of the model, relative to the cache's directory" example:"ggml-org/Kokoro-82M-GGUF/Q8_0"`
	Repo      string      `json:"repo,omitempty" readonly:"" help:"Repository the model is from" example:"ggml-org/Kokoro-82M-GGUF"`
	Family    string      `json:"family,omitempty" readonly:"" help:"Family of the model, which is its base name, from the model's metadata" example:"Kokoro"`
	Variant   string      `json:"variant,omitempty" readonly:"" help:"Variant of the repository, such as a quantization, or empty when it has one" example:"Q8_0"`
	Files     []ModelFile `json:"files,omitempty" readonly:"" help:"Files of the model"`
	CreatedAt time.Time   `json:"created_at,omitzero" readonly:"" help:"When the model was added to the cache"`
}

// ModelFile is a file of a model, in its directory
type ModelFile struct {
	Name string   `json:"name" readonly:"" help:"Name of the file, in the model's directory" example:"Kokoro-82M-Q8_0.gguf"`
	Size int64    `json:"size" readonly:"" help:"Size of the file, in bytes"`
	Type FileType `json:"type" readonly:"" help:"What the file is" enum:"model,mmproj,voice,vad"`
}

// FileType is what a model's file is
type FileType string

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

const (
	FileModel  FileType = "model"  // The model's weights: llama.cpp's, whisper.cpp's or parakeet's
	FileMMProj FileType = "mmproj" // Multimodal projector, for audio or image input, and text to speech
	FileVoice  FileType = "voice"  // Voice for text to speech, such as a speaker reference
	FileVAD    FileType = "vad"    // Voice activity detection model, for speech to text
)

///////////////////////////////////////////////////////////////////////////////
// STRINGIFY

func (m ModelMeta) String() string {
	return types.Stringify(m)
}

func (m Model) String() string {
	return types.Stringify(m)
}

func (f ModelFile) String() string {
	return types.Stringify(f)
}
