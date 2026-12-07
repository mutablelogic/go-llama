package schema

import (
	"net/url"
	"time"

	// Packages
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// VoiceMeta is what can be changed about a voice
type VoiceMeta struct {
	Description string `json:"description,omitempty" help:"What the voice sounds like" optional:""`
	Transcript  string `json:"transcript,omitempty" help:"What's said in the clip, for models which clone a voice with it" optional:""`
	Language    string `json:"language,omitempty" help:"Language spoken in the clip" example:"en" optional:""`
}

// Voice is a clip of someone speaking, which a text to speech model clones,
// in its directory in the cache, with its manifest
type Voice struct {
	VoiceMeta
	Name       string    `json:"name" readonly:"" help:"Name of the voice, an identifier, which is its directory in the cache's voices" example:"david"`
	File       string    `json:"file" readonly:"" help:"Name of the clip, in the voice's directory" example:"audio.wav"`
	Size       int64     `json:"size" readonly:"" help:"Size of the clip, in bytes"`
	Format     string    `json:"format" readonly:"" help:"Format of the clip" enum:"wav,mp3,flac"`
	SampleRate int       `json:"sample_rate" readonly:"" help:"Sample rate of the clip, in Hz, which is resampled to a model's" example:"24000"`
	Duration   float64   `json:"duration" readonly:"" help:"Length of the clip, in seconds" example:"8.5"`
	CreatedAt  time.Time `json:"created_at,omitzero" readonly:"" help:"When the voice was added to the cache"`
}

// VoiceListRequest is a request to list voices, sorted by name, which
// returns only the voices which match every filter given
type VoiceListRequest struct {
	OffsetLimit
	Language string `json:"language,omitempty" help:"Returns only the voices in this language, ignoring case" example:"en" optional:""`
}

// VoiceList is a list of voices, and how many voices match the request's
// filters
type VoiceList struct {
	VoiceListRequest
	Count uint64   `json:"count" help:"How many voices match the filters" example:"3"`
	Body  []*Voice `json:"body,omitempty" help:"The voices"`
}

///////////////////////////////////////////////////////////////////////////////
// QUERY

// Query returns the request as a URL's query, without the filters which
// aren't set
func (r VoiceListRequest) Query() url.Values {
	values := r.OffsetLimit.Query()
	if r.Language != "" {
		values.Set("language", r.Language)
	}
	return values
}

///////////////////////////////////////////////////////////////////////////////
// STRINGIFY

func (v VoiceMeta) String() string {
	return types.Stringify(v)
}

func (v Voice) String() string {
	return types.Stringify(v)
}

func (r VoiceListRequest) String() string {
	return types.Stringify(r)
}

func (r VoiceList) String() string {
	return types.Stringify(r)
}
