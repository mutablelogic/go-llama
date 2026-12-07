package test_test

import (
	"context"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	test "github.com/mutablelogic/go-llama/cache/test"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

func Test_Silence_001(t *testing.T) {
	// Silence is spoken to the audio function, or isn't without one, and
	// is the result either way
	assert := assert.New(t)
	want := llama.SpeakResult{SampleRate: 1000, Channels: 1, Samples: 100, Duration: 0.1}
	speak := test.Silence(100, 1000)
	result, err := speak(context.Background(), llama.SpeakRequest{}, nil, nil)
	require.NoError(t, err)
	assert.Equal(want, result)

	var samples int
	result, err = speak(context.Background(), llama.SpeakRequest{}, nil, func(pcm []float32, sampleRate, channels int) error {
		samples += len(pcm)
		assert.Equal(1000, sampleRate)
		assert.Equal(1, channels)
		return nil
	})
	require.NoError(t, err)
	assert.Equal(want, result)
	assert.Equal(100, samples)
}
