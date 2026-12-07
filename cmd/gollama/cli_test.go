package main

import (
	"testing"

	// Packages
	kong "github.com/alecthomas/kong"
	require "github.com/stretchr/testify/require"
)

func Test_CLI_001(t *testing.T) {
	// The commands and their flags can be parsed, which kong otherwise
	// panics on as the command starts
	_, err := kong.New(&CLI{}, kong.Name("gollama"))
	require.NoError(t, err)
}
