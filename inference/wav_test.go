package inference

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	assert "github.com/stretchr/testify/assert"
	require "github.com/stretchr/testify/require"
)

func Test_WAV_001(t *testing.T) {
	// Audio is written as 16-bit PCM, clipped, after a header whose sizes
	// are set once it's closed
	assert := assert.New(t)
	f, err := os.Create(filepath.Join(t.TempDir(), "audio.wav"))
	require.NoError(t, err)
	w := newWAVWriter(f)
	require.NoError(t, w.Write([]float32{0, 0.5, -0.5, 1}, 24000, 2))
	require.NoError(t, w.Write([]float32{2, -2}, 24000, 2))
	require.NoError(t, w.Close())
	require.NoError(t, f.Close())

	data, err := os.ReadFile(f.Name())
	require.NoError(t, err)
	require.Len(t, data, wavHeaderSize+12)
	var header wavHeader
	require.NoError(t, binary.Read(bytes.NewReader(data), binary.LittleEndian, &header))
	assert.Equal(wavHeader{
		Riff: [4]byte{'R', 'I', 'F', 'F'}, RiffSize: 36 + 12, Wave: [4]byte{'W', 'A', 'V', 'E'},
		Fmt: [4]byte{'f', 'm', 't', ' '}, FmtSize: 16, Format: 1, Channels: 2, SampleRate: 24000,
		ByteRate: 24000 * 4, BlockAlign: 4, BitsPerSample: 16,
		Data: [4]byte{'d', 'a', 't', 'a'}, DataSize: 12,
	}, header)
	samples := make([]int16, 6)
	require.NoError(t, binary.Read(bytes.NewReader(data[wavHeaderSize:]), binary.LittleEndian, samples))
	assert.Equal([]int16{0, 16384, -16384, 32767, 32767, -32767}, samples)
}

func Test_WAV_002(t *testing.T) {
	// Audio whose rate or channels change isn't written, and nor is no audio
	assert := assert.New(t)
	f, err := os.Create(filepath.Join(t.TempDir(), "audio.wav"))
	require.NoError(t, err)
	defer f.Close()
	w := newWAVWriter(f)
	assert.ErrorIs(w.Close(), llama.ErrInternal, "no audio")
	assert.ErrorIs(w.Write([]float32{0}, 0, 1), llama.ErrInternal, "no rate")
	require.NoError(t, w.Write([]float32{0}, 24000, 1))
	assert.ErrorIs(w.Write([]float32{0}, 16000, 1), llama.ErrInternal, "rate")
	assert.ErrorIs(w.Write([]float32{0, 0}, 24000, 2), llama.ErrInternal, "channels")
}
