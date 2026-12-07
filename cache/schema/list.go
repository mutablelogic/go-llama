package schema

import (
	// Packages
	types "github.com/mutablelogic/go-server/pkg/types"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// OffsetLimit is which items of a list to return: those after the offset,
// and at most the limit of them, or all of them when there's no limit
type OffsetLimit struct {
	Offset uint64  `json:"offset,omitempty" help:"Items to skip" example:"0" optional:""`
	Limit  *uint64 `json:"limit,omitempty" help:"Most items to return" example:"10" optional:""`
}

// ModelListRequest is a request to list models, sorted by path, which
// returns only the models which match every filter given
type ModelListRequest struct {
	OffsetLimit
	Status     ModelStatus `json:"status,omitempty" help:"Returns only the models with this status" enum:"available,cached,loaded" example:"cached" optional:""`
	Family     string      `json:"family,omitempty" help:"Returns only the models of this family, ignoring case" example:"Whisper" optional:""`
	Engine     Engine      `json:"engine,omitempty" help:"Returns only the models which this engine runs" enum:"llamacpp,llamatts,whisper,parakeet" example:"whisper" optional:""`
	Capability string      `json:"capability,omitempty" help:"Returns only the models with this capability" example:"transcribe" optional:""`
	Repo       string      `json:"repo,omitempty" help:"Returns only the models from this repository" example:"ggerganov/whisper.cpp" optional:""`
}

// ModelList is a list of models, and how many models match the
// request's filters
type ModelList struct {
	ModelListRequest
	Count uint64   `json:"count" help:"How many models match the filters" example:"42"`
	Body  []*Model `json:"body,omitempty" help:"The models"`
}

///////////////////////////////////////////////////////////////////////////////
// STRINGIFY

func (r ModelListRequest) String() string {
	return types.Stringify(r)
}

func (r ModelList) String() string {
	return types.Stringify(r)
}
