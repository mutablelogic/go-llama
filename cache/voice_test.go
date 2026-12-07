package cache_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	schema "github.com/mutablelogic/go-llama/cache/schema"
	assert "github.com/stretchr/testify/assert"
)

// clip returns the contents of a file in testdata
func clip(t *testing.T, name string) []byte {
	t.Helper()
	data, err := os.ReadFile(filepath.Join("../testdata", name))
	if err != nil {
		t.Fatal(err)
	}
	return data
}

// silence returns a WAV file of silence, 8 kHz mono, of the duration
func silence(d time.Duration) []byte {
	const rate = 8000
	n := uint32(d.Seconds() * rate * 2)
	var buf bytes.Buffer
	buf.WriteString("RIFF")
	binary.Write(&buf, binary.LittleEndian, 36+n)
	buf.WriteString("WAVEfmt ")
	for _, v := range []any{uint32(16), uint16(1), uint16(1), uint32(rate), uint32(rate * 2), uint16(2), uint16(16)} {
		binary.Write(&buf, binary.LittleEndian, v)
	}
	buf.WriteString("data")
	binary.Write(&buf, binary.LittleEndian, n)
	buf.Write(make([]byte, n))
	return buf.Bytes()
}

func Test_Voice_001(t *testing.T) {
	// A voice is created from a WAV, MP3 or FLAC clip, which is kept as it
	// is, with its manifest
	for file, format := range map[string]string{"jfk.wav": "wav", "jfk.mp3": "mp3", "jfk.flac": "flac"} {
		t.Run(file, func(t *testing.T) {
			assert := assert.New(t)
			manager := newManager(t)
			data := clip(t, file)
			meta := schema.VoiceMeta{Description: "President Kennedy", Transcript: "And so, my fellow Americans...", Language: "en"}
			voice, err := manager.CreateVoice(context.Background(), "jfk", meta, bytes.NewReader(data))
			if !assert.NoError(err) {
				t.FailNow()
			}
			assert.Equal(meta, voice.VoiceMeta)
			assert.Equal("jfk", voice.Name)
			assert.Equal("audio."+format, voice.File)
			assert.Equal(format, voice.Format)
			assert.Equal(int64(len(data)), voice.Size)
			assert.Equal(16000, voice.SampleRate)
			assert.InDelta(11, voice.Duration, 0.5)
			assert.False(voice.CreatedAt.IsZero())

			// The clip, as it was, and the manifest, in voices/jfk
			dir := filepath.Join(manager.Path(), "voices", "jfk")
			got, err := os.ReadFile(filepath.Join(dir, voice.File))
			if assert.NoError(err) {
				assert.Equal(data, got)
			}
			assert.FileExists(filepath.Join(dir, "manifest.json"))
			entries, err := os.ReadDir(dir)
			if assert.NoError(err) {
				assert.Len(entries, 2)
			}

			// It's got by name
			get, err := manager.GetVoice(context.Background(), "jfk")
			if assert.NoError(err) {
				assert.Equal(voice, get)
			}
		})
	}
}

func Test_Voice_002(t *testing.T) {
	// A voice isn't created with a name which isn't valid, or one which is
	// taken, or from a clip which isn't audio, or is too short, too long, or
	// too large
	manager := newManager(t)
	if _, err := manager.CreateVoice(context.Background(), "jfk", schema.VoiceMeta{}, bytes.NewReader(clip(t, "jfk.wav"))); err != nil {
		t.Fatal(err)
	}
	for name, test := range map[string]struct {
		name string
		data []byte
		err  error
	}{
		"taken":     {"jfk", clip(t, "jfk.mp3"), llama.ErrConflict},
		"empty":     {"", clip(t, "jfk.wav"), llama.ErrInvalidArgument},
		"hidden":    {".jfk", clip(t, "jfk.wav"), llama.ErrInvalidArgument},
		"slash":     {"a/b", clip(t, "jfk.wav"), llama.ErrInvalidArgument},
		"dots":      {"..", clip(t, "jfk.wav"), llama.ErrInvalidArgument},
		"digit":     {"3s", clip(t, "jfk.wav"), llama.ErrInvalidArgument},
		"dot":       {"a.b", clip(t, "jfk.wav"), llama.ErrInvalidArgument},
		"space":     {"a b", clip(t, "jfk.wav"), llama.ErrInvalidArgument},
		"too long":  {"a" + strings.Repeat("b", 64), clip(t, "jfk.wav"), llama.ErrInvalidArgument},
		"not audio": {"model", clip(t, "stories260K.gguf"), llama.ErrInvalidArgument},
		"short":     {"short", silence(2 * time.Second), llama.ErrInvalidArgument},
		"long":      {"long", silence(31 * time.Second), llama.ErrInvalidArgument},
		"large":     {"large", make([]byte, cache.MaxVoiceSize+1), llama.ErrInvalidArgument},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := manager.CreateVoice(context.Background(), test.name, schema.VoiceMeta{}, bytes.NewReader(test.data))
			assert.ErrorIs(t, err, test.err)
		})
	}

	// Silence of 3 to 30 seconds is a voice, with an identifier of up to 64
	// characters, and nothing else was written
	for name, d := range map[string]time.Duration{"min": 3 * time.Second, "max_30-s": 30 * time.Second, "a" + strings.Repeat("b", 63): 3 * time.Second} {
		_, err := manager.CreateVoice(context.Background(), name, schema.VoiceMeta{}, bytes.NewReader(silence(d)))
		assert.NoError(t, err, name)
	}
	entries, err := os.ReadDir(filepath.Join(manager.Path(), "voices"))
	if assert.NoError(t, err) {
		var names []string
		for _, entry := range entries {
			names = append(names, entry.Name())
		}
		assert.Equal(t, []string{"a" + strings.Repeat("b", 63), "jfk", "max_30-s", "min"}, names)
	}
}

func Test_Voice_003(t *testing.T) {
	// Voices are listed by name, filtered by language, and paged
	assert := assert.New(t)
	manager := newManager(t)
	for name, language := range map[string]string{"c": "de", "a": "en", "b": "EN", "d": ""} {
		if _, err := manager.CreateVoice(context.Background(), name, schema.VoiceMeta{Language: language}, bytes.NewReader(clip(t, "jfk.mp3"))); err != nil {
			t.Fatal(err)
		}
	}
	names := func(list *schema.VoiceList) []string {
		var result []string
		for _, voice := range list.Body {
			result = append(result, voice.Name)
		}
		return result
	}

	list, err := manager.ListVoices(context.Background(), schema.VoiceListRequest{})
	if assert.NoError(err) {
		assert.Equal(uint64(4), list.Count)
		assert.Equal([]string{"a", "b", "c", "d"}, names(list))
	}
	list, err = manager.ListVoices(context.Background(), schema.VoiceListRequest{Language: "en"})
	if assert.NoError(err) {
		assert.Equal([]string{"a", "b"}, names(list))
	}
	limit := uint64(2)
	list, err = manager.ListVoices(context.Background(), schema.VoiceListRequest{OffsetLimit: schema.OffsetLimit{Offset: 1, Limit: &limit}})
	if assert.NoError(err) {
		assert.Equal(uint64(4), list.Count)
		assert.Equal([]string{"b", "c"}, names(list))
	}

	// With no voices, the list is empty
	list, err = newManager(t).ListVoices(context.Background(), schema.VoiceListRequest{})
	if assert.NoError(err) {
		assert.Zero(list.Count)
		assert.Empty(list.Body)
	}
}

func Test_Voice_004(t *testing.T) {
	// A voice's description, transcript and language are replaced, and its
	// clip isn't
	assert := assert.New(t)
	manager := newManager(t)
	created, err := manager.CreateVoice(context.Background(), "jfk", schema.VoiceMeta{Description: "old", Language: "en"}, bytes.NewReader(clip(t, "jfk.wav")))
	if err != nil {
		t.Fatal(err)
	}
	meta := schema.VoiceMeta{Description: "new", Transcript: "ask not"}
	updated, err := manager.UpdateVoice(context.Background(), "jfk", meta)
	if assert.NoError(err) {
		assert.Equal(meta, updated.VoiceMeta)
		created.VoiceMeta = meta
		assert.Equal(created, updated)
	}
	got, err := manager.GetVoice(context.Background(), "jfk")
	if assert.NoError(err) {
		assert.Equal(updated, got)
	}

	_, err = manager.UpdateVoice(context.Background(), "missing", meta)
	assert.ErrorIs(err, llama.ErrNotFound)
}

func Test_Voice_005(t *testing.T) {
	// A voice is deleted, with its directory, and returned as it was
	assert := assert.New(t)
	manager := newManager(t)
	created, err := manager.CreateVoice(context.Background(), "jfk", schema.VoiceMeta{}, bytes.NewReader(clip(t, "jfk.wav")))
	if err != nil {
		t.Fatal(err)
	}
	deleted, err := manager.DeleteVoice(context.Background(), "jfk")
	if assert.NoError(err) {
		assert.Equal(created, deleted)
	}
	assert.NoDirExists(filepath.Join(manager.Path(), "voices", "jfk"))
	_, err = manager.GetVoice(context.Background(), "jfk")
	assert.ErrorIs(err, llama.ErrNotFound)
	_, err = manager.DeleteVoice(context.Background(), "jfk")
	assert.ErrorIs(err, llama.ErrNotFound)
	_, err = manager.DeleteVoice(context.Background(), "../jfk")
	assert.ErrorIs(err, llama.ErrInvalidArgument)
}

func Test_Voice_006(t *testing.T) {
	// The voices' directory isn't a model's, and voices aren't pruned
	assert := assert.New(t)
	manager := newManager(t)
	if _, err := manager.CreateVoice(context.Background(), "jfk", schema.VoiceMeta{}, bytes.NewReader(clip(t, "jfk.wav"))); err != nil {
		t.Fatal(err)
	}
	_, err := manager.DownloadModel(context.Background(), "hf://voices/repo/model.gguf", nil)
	assert.ErrorIs(err, llama.ErrInvalidArgument)
	_, err = manager.DownloadModel(context.Background(), "https://voices/repo/model.gguf", nil)
	assert.ErrorIs(err, llama.ErrInvalidArgument)
	_, err = manager.GetModel(context.Background(), "voices/jfk")
	assert.ErrorIs(err, llama.ErrInvalidArgument)
	_, err = manager.DeleteModel(context.Background(), "voices/jfk")
	assert.ErrorIs(err, llama.ErrInvalidArgument)
	list, err := manager.ListModels(context.Background(), schema.ModelListRequest{Status: schema.ModelCached})
	if assert.NoError(err) {
		assert.Empty(list.Body)
	}

	assert.NoError(manager.Prune(time.Now().Add(365 * 24 * time.Hour)))
	_, err = manager.GetVoice(context.Background(), "jfk")
	assert.NoError(err)
}

func Test_Voice_007(t *testing.T) {
	// Voice names ignore case: the directory is the name in lower case, a
	// name in another case is taken, and finds the voice, which keeps its
	// name
	assert := assert.New(t)
	manager := newManager(t)
	created, err := manager.CreateVoice(context.Background(), "Alice", schema.VoiceMeta{}, bytes.NewReader(clip(t, "jfk.wav")))
	if !assert.NoError(err) {
		t.FailNow()
	}
	assert.Equal("Alice", created.Name)
	assert.FileExists(filepath.Join(manager.Path(), "voices", "alice", "manifest.json"))

	_, err = manager.CreateVoice(context.Background(), "alice", schema.VoiceMeta{}, bytes.NewReader(clip(t, "jfk.mp3")))
	assert.ErrorIs(err, llama.ErrConflict)
	got, err := manager.GetVoice(context.Background(), "ALICE")
	if assert.NoError(err) {
		assert.Equal(created, got)
	}
	list, err := manager.ListVoices(context.Background(), schema.VoiceListRequest{})
	if assert.NoError(err) && assert.Len(list.Body, 1) {
		assert.Equal("Alice", list.Body[0].Name)
	}
	_, err = manager.DeleteVoice(context.Background(), "alice")
	assert.NoError(err)
	assert.NoDirExists(filepath.Join(manager.Path(), "voices", "alice"))
}

func Test_Voice_008(t *testing.T) {
	// Voices, in any case, isn't a model's directory
	manager := newManager(t)
	for _, name := range []string{"hf://Voices/repo/model.gguf", "https://VOICES/repo/model.gguf"} {
		_, err := manager.DownloadModel(context.Background(), name, nil)
		assert.ErrorIs(t, err, llama.ErrInvalidArgument, name)
	}
	_, err := manager.GetModel(context.Background(), "Voices/alice")
	assert.ErrorIs(t, err, llama.ErrInvalidArgument)

	// A model's manifest in a Voices directory isn't listed
	dir := filepath.Join(manager.Path(), "Voices", "org", "model")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, ".model.json"), []byte(`{"files":[{"name":"m.gguf","type":"model"}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	list, err := manager.ListModels(context.Background(), schema.ModelListRequest{Status: schema.ModelCached})
	if assert.NoError(t, err) {
		assert.Empty(t, list.Body)
	}
}
