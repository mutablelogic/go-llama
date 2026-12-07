package cache

import (
	"context"
	"errors"
	"io"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
	"time"

	// Packages
	otel "github.com/mutablelogic/go-client/pkg/otel"
	llama "github.com/mutablelogic/go-llama"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	llamacpp "github.com/mutablelogic/go-llama/sys/llamacpp"
	types "github.com/mutablelogic/go-server/pkg/types"
	attribute "go.opentelemetry.io/otel/attribute"
)

///////////////////////////////////////////////////////////////////////////////
// GLOBALS

const (
	// voicesDir is the directory of the voices, in the cache's directory,
	// which isn't a model's
	voicesDir = "voices"

	// voiceManifest is the file in a voice's directory which describes it
	voiceManifest = "manifest.json"

	// voiceFile is the name of a voice's clip, without its format's extension
	voiceFile = "audio"
)

const (
	// MinVoiceDuration and MaxVoiceDuration are how long a voice's clip can
	// be, as cloning works best with 5 to 15 seconds of speech
	MinVoiceDuration = 3 * time.Second
	MaxVoiceDuration = 30 * time.Second

	// MaxVoiceSize is the largest clip of a voice, in bytes
	MaxVoiceSize = 16 << 20
)

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// CreateVoice adds a voice to the cache, from a clip of someone speaking, a
// WAV, MP3 or FLAC file of 3 to 30 seconds, which is checked as libmtmd reads
// it, and kept as it is. The name is an identifier: a letter, then letters,
// digits, underscores or hyphens, up to 64 characters in all, which ignores
// case, so Alice and alice are the same voice. Returns
// ErrInvalidArgument when the name isn't an identifier, or the clip isn't
// one of these, and ErrConflict when there's a voice with the name.
func (m *Manager) CreateVoice(ctx context.Context, name string, meta schema.VoiceMeta, r io.Reader) (_ *schema.Voice, err error) {
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "cache.CreateVoice",
		attribute.String("arg.name", name),
		attribute.String("arg.meta", meta.String()),
	)
	defer func() { endSpan(err) }()

	// Read and check the clip
	if !types.IsIdentifier(name) {
		return nil, llama.ErrInvalidArgument.Withf("not an identifier: %q", name)
	}
	data, err := io.ReadAll(io.LimitReader(r, MaxVoiceSize+1))
	if err != nil {
		return nil, err
	} else if len(data) > MaxVoiceSize {
		return nil, llama.ErrInvalidArgument.Withf("the clip is larger than %d bytes", MaxVoiceSize)
	}
	audio, err := llamacpp.ReadAudioMeta(data)
	if err != nil {
		return nil, err
	}
	if audio.Duration < MinVoiceDuration || audio.Duration > MaxVoiceDuration {
		return nil, llama.ErrInvalidArgument.Withf("the clip is %v, which isn't %v to %v", audio.Duration.Round(time.Millisecond), MinVoiceDuration, MaxVoiceDuration)
	}

	// Hold the voice's lock, and refuse a voice which exists
	unlock, err := m.locks.lock(ctx, voicePath(name))
	if err != nil {
		return nil, err
	}
	defer unlock()
	dir := m.voiceDir(name)
	if _, err := os.Stat(filepath.Join(dir, voiceManifest)); err == nil {
		return nil, llama.ErrConflict.Withf("voice %q exists", name)
	}

	// Write the clip, and then the manifest, which makes it a voice
	voice := &schema.Voice{
		VoiceMeta:  meta,
		Name:       name,
		File:       voiceFile + "." + string(audio.Format),
		Size:       int64(len(data)),
		Format:     string(audio.Format),
		SampleRate: audio.SampleRate,
		Duration:   audio.Duration.Seconds(),
		CreatedAt:  time.Now().UTC().Truncate(time.Second),
	}
	m.mu.RLock()
	err = func() error {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		return writeFile(filepath.Join(dir, voice.File), data)
	}()
	m.mu.RUnlock()
	if err != nil {
		return nil, err
	}
	if err := m.writeVoice(dir, voice); err != nil {
		os.Remove(filepath.Join(dir, voice.File))
		m.removeEmpty(dir)
		return nil, err
	}

	// Return success
	return voice, nil
}

// GetVoice returns the voice with the name. Returns ErrNotFound when there's
// none.
func (m *Manager) GetVoice(ctx context.Context, name string) (_ *schema.Voice, err error) {
	_, endSpan := otel.StartSpan(m.tracer, ctx, "cache.GetVoice",
		attribute.String("arg.name", name),
	)
	defer func() { endSpan(err) }()
	return m.readVoice(name)
}

// ListVoices returns the voices, sorted by name, which match the request's
// filters, from its offset and at most its limit of them
func (m *Manager) ListVoices(ctx context.Context, req schema.VoiceListRequest) (_ *schema.VoiceList, err error) {
	_, endSpan := otel.StartSpan(m.tracer, ctx, "cache.ListVoices",
		attribute.String("arg.req", req.String()),
	)
	defer func() { endSpan(err) }()

	// Read the voices' manifests, which are sorted by name
	entries, err := os.ReadDir(filepath.Join(m.path, voicesDir))
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	voices := make([]*schema.Voice, 0, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() || !types.IsIdentifier(entry.Name()) {
			continue
		}
		voice, err := m.readVoice(entry.Name())
		if err != nil {
			continue
		}
		if req.Language != "" && !strings.EqualFold(voice.Language, req.Language) {
			continue
		}
		voices = append(voices, voice)
	}

	// Return the voices from the offset, up to the limit
	response := &schema.VoiceList{VoiceListRequest: req, Count: uint64(len(voices))}
	start := min(req.Offset, response.Count)
	end := response.Count
	if req.Limit != nil && *req.Limit < end-start {
		end = start + *req.Limit
	}
	response.Body = voices[start:end]
	return response, nil
}

// UpdateVoice replaces what can be changed about the voice: its
// description, transcript and language. Returns ErrNotFound when there's no
// voice with the name.
func (m *Manager) UpdateVoice(ctx context.Context, name string, meta schema.VoiceMeta) (_ *schema.Voice, err error) {
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "cache.UpdateVoice",
		attribute.String("arg.name", name),
		attribute.String("arg.meta", meta.String()),
	)
	defer func() { endSpan(err) }()

	unlock, err := m.lockVoice(ctx, name)
	if err != nil {
		return nil, err
	}
	defer unlock()
	voice, err := m.readVoice(name)
	if err != nil {
		return nil, err
	}
	voice.VoiceMeta = meta
	if err := m.writeVoice(m.voiceDir(name), voice); err != nil {
		return nil, err
	}
	return voice, nil
}

// DeleteVoice removes the voice from the cache, and returns it, as it was.
// Returns ErrNotFound when there's no voice with the name, and ErrConflict
// when a task is using it.
func (m *Manager) DeleteVoice(ctx context.Context, name string) (_ *schema.Voice, err error) {
	ctx, endSpan := otel.StartSpan(m.tracer, ctx, "cache.DeleteVoice",
		attribute.String("arg.name", name),
	)
	defer func() { endSpan(err) }()

	unlock, err := m.lockVoice(ctx, name)
	if err != nil {
		return nil, err
	}
	defer unlock()
	voice, err := m.readVoice(name)
	if err != nil {
		return nil, err
	} else if m.voiceInUse(name) {
		return nil, llama.ErrConflict.Withf("voice is in use: %q", name)
	}

	// Remove the manifest first, so the voice isn't listed as it's removed
	dir := m.voiceDir(name)
	if err := m.removeFile(filepath.Join(dir, voiceManifest)); err != nil {
		return nil, err
	}
	if err := os.Remove(filepath.Join(dir, voice.File)); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	m.removeEmpty(dir)
	return voice, nil
}

///////////////////////////////////////////////////////////////////////////////
// PRIVATE METHODS

// voicePath is the path of a voice's directory, relative to the cache's
// directory, which is what its lock is on. Names ignore case, as on macOS's
// filesystem, so the directory is the name in lower case, on every
// filesystem, and Alice and alice are the same voice.
func voicePath(name string) string {
	return voicesDir + "/" + strings.ToLower(name)
}

// voiceDir is the directory of a voice
func (m *Manager) voiceDir(name string) string {
	return filepath.Join(m.path, filepath.FromSlash(voicePath(name)))
}

// lockVoice waits for the lock on the voice, when it's a valid name
func (m *Manager) lockVoice(ctx context.Context, name string) (func(), error) {
	if !types.IsIdentifier(name) {
		return nil, llama.ErrInvalidArgument.Withf("not an identifier: %q", name)
	}
	return m.locks.lock(ctx, voicePath(name))
}

// readVoice returns the voice with the name, from its manifest
func (m *Manager) readVoice(name string) (*schema.Voice, error) {
	if !types.IsIdentifier(name) {
		return nil, llama.ErrInvalidArgument.Withf("not an identifier: %q", name)
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	var voice schema.Voice
	if err := readJSON(filepath.Join(m.voiceDir(name), voiceManifest), &voice); errors.Is(err, fs.ErrNotExist) {
		return nil, llama.ErrNotFound.Withf("voice: %q", name)
	} else if err != nil {
		return nil, err
	}
	if voice.Name == "" {
		voice.Name = name
	}
	return &voice, nil
}

// writeVoice writes the voice's manifest
func (m *Manager) writeVoice(dir string, voice *schema.Voice) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	return writeJSON(filepath.Join(dir, voiceManifest), voice)
}
