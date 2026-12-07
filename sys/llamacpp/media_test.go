package llamacpp_test

import (
	"os"
	"testing"
	"time"

	// Packages
	llamacpp "github.com/mutablelogic/go-llama/sys/llamacpp"
	assert "github.com/stretchr/testify/assert"
)

func TestReadAudioMeta(t *testing.T) {
	for file, format := range map[string]llamacpp.AudioFormat{
		"jfk.wav":  llamacpp.AudioWAV,
		"jfk.mp3":  llamacpp.AudioMP3,
		"jfk.flac": llamacpp.AudioFLAC,
	} {
		t.Run(file, func(t *testing.T) {
			assert := assert.New(t)
			data, err := os.ReadFile("../../testdata/" + file)
			if err != nil {
				t.Fatal(err)
			}
			meta, err := llamacpp.ReadAudioMeta(data)
			if assert.NoError(err) {
				t.Log(meta)
				assert.Equal(format, meta.Format)
				assert.Equal(16000, meta.SampleRate)
				assert.InDelta(11*time.Second, meta.Duration, float64(time.Second))
			}
		})
	}
}

func TestReadAudioMetaInvalid(t *testing.T) {
	gguf, err := os.ReadFile("../../testdata/stories260K.gguf")
	if err != nil {
		t.Fatal(err)
	}
	wav, err := os.ReadFile("../../testdata/jfk.wav")
	if err != nil {
		t.Fatal(err)
	}
	for name, data := range map[string][]byte{
		"empty":     nil,
		"short":     []byte("RIFF"),
		"gguf":      gguf,
		"png":       []byte("\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"),
		"truncated": wav[:44],
		"header":    append([]byte("RIFF\x00\x00\x00\x00WAVE"), make([]byte, 32)...),
	} {
		t.Run(name, func(t *testing.T) {
			_, err := llamacpp.ReadAudioMeta(data)
			assert.ErrorIs(t, err, llamacpp.ErrInvalidArgument)
		})
	}
}
