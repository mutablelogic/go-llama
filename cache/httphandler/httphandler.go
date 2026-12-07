// Package httphandler has the cache's HTTP API: its models, which it
// downloads, loads and unloads, and its voices
package httphandler

import (
	_ "embed"
	"errors"

	// Packages
	cache "github.com/mutablelogic/go-llama/cache"
	httprouter "github.com/mutablelogic/go-server/pkg/httprouter"
	openapi "github.com/mutablelogic/go-server/pkg/openapi"
)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

//go:embed README.md
var readme []byte

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

// RegisterHandlers registers the cache's API with the router
func RegisterHandlers(manager *cache.Manager, router *httprouter.Router) error {
	documentation := openapi.ParseMarkdown(readme)
	return errors.Join(
		modelHandlers(manager, router, documentation),
		voiceHandlers(manager, router, documentation),
	)
}
