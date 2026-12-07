// Package schema has the cache's models: what each is, where it is in the
// cache, and what can be changed about it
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

// Model is a model in the cache: where it is, and when it was added
type Model struct {
	ModelMeta
	Path      string    `json:"path" readonly:"" help:"Path of the model, relative to the cache's directory" example:"ggml-org/Kokoro-82M-GGUF/Kokoro-82M-Q8_0.gguf"`
	CreatedAt time.Time `json:"created_at,omitzero" readonly:"" help:"When the model was added to the cache"`
}

///////////////////////////////////////////////////////////////////////////////
// STRINGIFY

func (m ModelMeta) String() string {
	return types.Stringify(m)
}

func (m Model) String() string {
	return types.Stringify(m)
}
