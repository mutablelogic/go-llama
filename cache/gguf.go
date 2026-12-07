package cache

import (
	// Packages
	gguf "github.com/mutablelogic/go-llama/sys/gguf"
)

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// ggufFamily returns the family of the GGUF file at path, which is its base
// name, or its name when there's no base name, or empty when it isn't a
// GGUF file, such as a whisper.cpp model, or has neither
func ggufFamily(path string) string {
	ctx, err := gguf.Open(path)
	if err != nil {
		return ""
	}
	defer ctx.Close()
	for _, key := range []string{"general.basename", "general.name"} {
		if value, err := ctx.MetaValue(key); err == nil {
			if family, ok := value.(string); ok && family != "" {
				return family
			}
		}
	}
	return ""
}
