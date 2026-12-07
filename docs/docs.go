// Package docs embeds the documentation which programs use: models.json,
// the common models, with their descriptions and Hugging Face URLs
package docs

import (
	_ "embed"
)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

// Models is models.json: the common models, each with its name, family,
// capabilities, description and files
//
//go:embed models.json
var Models []byte
