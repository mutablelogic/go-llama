package main

import (
	"errors"
	"fmt"
	"os"
	"strings"

	// Packages
	cmd "github.com/mutablelogic/go-server/pkg/cmd"
	httpresponse "github.com/mutablelogic/go-server/pkg/httpresponse"
	version "github.com/mutablelogic/go-server/pkg/version"
)

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

func main() {
	if err := cmd.Main(CLI{}, "gollama is a server for llama.cpp, whisper.cpp and parakeet models", version.Version()); err != nil {
		str, code := formatError(err)
		fmt.Fprintln(os.Stderr, "Error:", str)
		os.Exit(code)
	}
}

// formatError returns an error response's reason and code, or the error's
// text and -1 for any other error
func formatError(err error) (string, int) {
	if response, ok := errors.AsType[httpresponse.ErrResponse](err); ok {
		if reason := strings.TrimSpace(response.Reason); reason != "" {
			return reason, response.Code
		}
	}
	return err.Error(), -1
}
