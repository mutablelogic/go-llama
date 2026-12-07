package inference

import (
	"encoding/binary"
	"io"
	"math"

	// Packages
	llama "github.com/mutablelogic/go-llama"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// wavWriter writes audio as a 16-bit PCM WAV file, whose header is written
// with the first audio, and whose sizes are set once it's closed
type wavWriter struct {
	w                    io.WriteSeeker
	sampleRate, channels int
	size                 uint32 // of the audio, in bytes
	buf                  []byte
}

// wavHeader is a WAV file's header, of its RIFF, fmt and data chunks
type wavHeader struct {
	Riff          [4]byte
	RiffSize      uint32
	Wave          [4]byte
	Fmt           [4]byte
	FmtSize       uint32
	Format        uint16
	Channels      uint16
	SampleRate    uint32
	ByteRate      uint32
	BlockAlign    uint16
	BitsPerSample uint16
	Data          [4]byte
	DataSize      uint32
}

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

const (
	wavHeaderSize = 44
	wavFormatPCM  = 1
)

///////////////////////////////////////////////////////////////////////////////
// LIFECYCLE

func newWAVWriter(w io.WriteSeeker) *wavWriter {
	return &wavWriter{w: w}
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Write writes the samples, float32 PCM with its channels interleaved, as
// 16-bit PCM. The sample rate and channels can't change.
func (w *wavWriter) Write(samples []float32, sampleRate, channels int) error {
	if w.sampleRate == 0 {
		if sampleRate <= 0 || channels <= 0 {
			return llama.ErrInternal.Withf("audio of %d Hz and %d channels", sampleRate, channels)
		}
		w.sampleRate, w.channels = sampleRate, channels
		if err := w.header(); err != nil {
			return err
		}
	} else if sampleRate != w.sampleRate || channels != w.channels {
		return llama.ErrInternal.Withf("audio changed from %d Hz and %d channels to %d Hz and %d channels", w.sampleRate, w.channels, sampleRate, channels)
	}
	if uint64(w.size)+2*uint64(len(samples)) > math.MaxUint32-wavHeaderSize {
		return llama.ErrInternal.With("audio is too long for a WAV file")
	}
	w.buf = w.buf[:0]
	for _, sample := range samples {
		w.buf = binary.LittleEndian.AppendUint16(w.buf, uint16(int16(math.Round(float64(max(-1, min(1, sample)))*math.MaxInt16))))
	}
	if _, err := w.w.Write(w.buf); err != nil {
		return err
	}
	w.size += uint32(len(w.buf))
	return nil
}

// Close sets the header's sizes. Returns an error when there's no audio.
func (w *wavWriter) Close() error {
	if w.sampleRate == 0 {
		return llama.ErrInternal.With("no audio")
	}
	if _, err := w.w.Seek(0, io.SeekStart); err != nil {
		return err
	}
	return w.header()
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// header writes the header, with the audio's size so far
func (w *wavWriter) header() error {
	blockAlign := 2 * w.channels
	return binary.Write(w.w, binary.LittleEndian, wavHeader{
		Riff:          [4]byte{'R', 'I', 'F', 'F'},
		RiffSize:      wavHeaderSize - 8 + w.size,
		Wave:          [4]byte{'W', 'A', 'V', 'E'},
		Fmt:           [4]byte{'f', 'm', 't', ' '},
		FmtSize:       16,
		Format:        wavFormatPCM,
		Channels:      uint16(w.channels),
		SampleRate:    uint32(w.sampleRate),
		ByteRate:      uint32(w.sampleRate * blockAlign),
		BlockAlign:    uint16(blockAlign),
		BitsPerSample: 16,
		Data:          [4]byte{'d', 'a', 't', 'a'},
		DataSize:      w.size,
	})
}
