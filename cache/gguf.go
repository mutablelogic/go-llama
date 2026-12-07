package cache

import (
	// Packages
	schema "github.com/mutablelogic/go-llama/cache/schema"
	gguf "github.com/mutablelogic/go-llama/sys/gguf"
)

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// ggufFamily returns the family of the GGUF file at path, which is its base
// name, or its name when there's no base name, or empty when it has
// neither, and whether it's a GGUF file, which a whisper.cpp model isn't
func ggufFamily(path string) (string, bool) {
	ctx, err := gguf.Open(path)
	if err != nil {
		return "", false
	}
	defer ctx.Close()
	for _, key := range []string{"general.basename", "general.name"} {
		if value, err := ctx.MetaValue(key); err == nil {
			if family, ok := value.(string); ok && family != "" {
				return family, true
			}
		}
	}
	return "", true
}

// detectEngine returns the engine of a model which isn't a common model,
// from its model file: llama.cpp for a GGUF file, else whisper.cpp, as
// whisper.cpp and parakeet models have the same header
func detectEngine(isGGUF bool) schema.Engine {
	if isGGUF {
		return schema.EngineLlamaCpp
	}
	return schema.EngineWhisper
}
