// Package schema has the cache's models and voices: what each is, where it
// is in the cache, its files, and what can be changed about it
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
	Description string `json:"description,omitempty" help:"What the model is, and what it's good for" optional:""`
}

// Model is a model in the cache, which is a directory of its files, named
// after its model file. Each variant of a model, such as a quantization, is a
// model of its own, and the models of a repository are grouped by it. The family is the base
// name of the model, such as Qwen3-TTS, whichever repository it's from.
type Model struct {
	ModelMeta
	Path         string      `json:"path" readonly:"" help:"Directory of the model, relative to the cache's directory" example:"ggml-org/Kokoro-82M-GGUF/Kokoro-82M-Q8_0"`
	Repo         string      `json:"repo,omitempty" readonly:"" help:"Repository the model is from" example:"ggml-org/Kokoro-82M-GGUF"`
	Family       string      `json:"family,omitempty" readonly:"" help:"Family of the model, which is its base name, from the model's metadata" example:"Kokoro"`
	Engine       Engine      `json:"engine,omitempty" readonly:"" help:"Engine which runs the model" enum:"llamacpp,llamatts,whisper,parakeet" example:"llamatts"`
	Status       ModelStatus `json:"status,omitempty" readonly:"" help:"Whether the model is available to download, in the cache, or loaded" enum:"available,cached,loaded"`
	Capabilities []string    `json:"capabilities,omitempty" readonly:"" help:"What the model can do, such as chat, embedding, transcribe or speech"`
	Variant      string      `json:"variant,omitempty" readonly:"" help:"Variant of the repository, such as a quantization, or empty when it has one" example:"Q8_0"`
	Files        []ModelFile `json:"files,omitempty" readonly:"" help:"Files of the model"`
	CreatedAt    time.Time   `json:"created_at,omitzero" readonly:"" help:"When the model was added to the cache"`
	ExpiresAt    time.Time   `json:"expires_at,omitzero" readonly:"" help:"When the model, which is loaded, is unloaded unless it's used, or empty when it's kept loaded"`
}

// ModelFile is a file of a model, in its directory
type ModelFile struct {
	Name string   `json:"name" readonly:"" help:"Name of the file, in the model's directory" example:"Kokoro-82M-Q8_0.gguf"`
	Size int64    `json:"size,omitempty" readonly:"" help:"Size of the file, in bytes, or zero when it isn't in the cache"`
	URL  string   `json:"url,omitempty" readonly:"" help:"Where the file is downloaded from" example:"hf://ggml-org/Kokoro-82M-GGUF/Kokoro-82M-Q8_0.gguf"`
	Type FileType `json:"type" readonly:"" help:"What the file is" enum:"model,mmproj,voice,vad"`
}

// FileType is what a model's file is
type FileType string

// ModelStatus is whether a model is available to download, in the cache, or
// loaded
type ModelStatus string

// Engine is what runs a model: which of the bindings loads it
type Engine string

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

const (
	FileModel  FileType = "model"  // The model's weights: llama.cpp's, whisper.cpp's or parakeet's
	FileMMProj FileType = "mmproj" // Multimodal projector, for audio or image input, and text to speech
	FileVoice  FileType = "voice"  // Voice for text to speech, such as a speaker reference
	FileVAD    FileType = "vad"    // Voice activity detection model, for speech to text
)

const (
	EngineLlamaCpp Engine = "llamacpp" // llama.cpp: chat, vision and embedding models
	EngineLlamaTTS Engine = "llamatts" // llama.cpp's text to speech, with a model and its mmproj
	EngineWhisper  Engine = "whisper"  // whisper.cpp: speech to text, and voice activity detection
	EngineParakeet Engine = "parakeet" // whisper.cpp's parakeet: speech to text
)

const (
	ModelAvailable ModelStatus = "available" // A common model, which isn't in the cache
	ModelCached    ModelStatus = "cached"    // In the cache
	ModelLoaded    ModelStatus = "loaded"    // In the cache, and loaded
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

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// File returns the model's file of the type whose name is first, which is
// the first part of a split model, whichever part downloaded first, or nil
// when it hasn't one
func (m *Model) File(t FileType) *ModelFile {
	var file *ModelFile
	for i := range m.Files {
		if m.Files[i].Type == t && (file == nil || m.Files[i].Name < file.Name) {
			file = &m.Files[i]
		}
	}
	return file
}
