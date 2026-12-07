package cmd

import (
	"context"
	"fmt"
	"os"
	"strconv"

	// Packages
	schema "github.com/mutablelogic/go-llama/cache/schema"
	httpclient "github.com/mutablelogic/go-llama/httpclient"
	server "github.com/mutablelogic/go-server"
	tui "github.com/mutablelogic/go-server/pkg/tui"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

type VoiceCommands struct {
	VoiceList   VoiceListCmd   `cmd:"" name:"voices" help:"List the voices which text to speech models clone." group:"VOICES"`
	VoiceGet    VoiceGetCmd    `cmd:"" name:"voice" help:"Get a voice by its name." group:"VOICES"`
	VoiceCreate VoiceCreateCmd `cmd:"" name:"voice-create" help:"Create a voice from a clip of someone speaking: a WAV, MP3 or FLAC file of 3 to 30 seconds." group:"VOICES"`
	VoiceUpdate VoiceUpdateCmd `cmd:"" name:"voice-update" help:"Change a voice's description, transcript or language." group:"VOICES"`
	VoiceDelete VoiceDeleteCmd `cmd:"" name:"voice-delete" help:"Delete a voice." group:"VOICES"`
}

type VoiceListCmd struct {
	schema.VoiceListRequest
}

type VoiceGetCmd struct {
	Name string `arg:"" name:"name" help:"Name of the voice."`
}

type VoiceCreateCmd struct {
	Name string `arg:"" name:"name" help:"Name of the voice, an identifier."`
	File string `arg:"" name:"file" type:"existingfile" help:"Clip of the voice, a WAV, MP3 or FLAC file of 3 to 30 seconds."`
	schema.VoiceMeta
}

type VoiceUpdateCmd struct {
	Name        string  `arg:"" name:"name" help:"Name of the voice."`
	Description *string `name:"description" help:"What the voice sounds like, or nothing to remove it."`
	Transcript  *string `name:"transcript" help:"What's said in the clip, or nothing to remove it."`
	Language    *string `name:"language" help:"Language spoken in the clip, or nothing to remove it."`
}

type VoiceDeleteCmd struct {
	Name string `arg:"" name:"name" help:"Name of the voice."`
}

// voiceRow is a voice, as a row of a table
type voiceRow struct {
	*schema.Voice
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Run lists the voices as a table, with a summary
func (cmd *VoiceListCmd) Run(ctx server.Cmd) error {
	width := ctx.IsTerm()
	debug := ctx.IsDebug()
	return WithClient(ctx, "cache.VoiceListCmd", func(ctx context.Context, client *httpclient.Client) error {
		voices, err := client.ListVoices(ctx, cmd.VoiceListRequest)
		if err != nil {
			return err
		}
		if debug {
			fmt.Println(voices)
			return nil
		}
		rows := make([]voiceRow, 0, len(voices.Body))
		for _, voice := range voices.Body {
			rows = append(rows, voiceRow{voice})
		}
		if _, err := tui.TableFor[voiceRow](tui.SetWidth(width)).Write(os.Stdout, rows...); err != nil {
			return err
		}
		_, err = tui.TableSummary("voices", uint(voices.Count), uint(len(rows)), cmd.Offset, cmd.Limit).Write(os.Stdout)
		return err
	})
}

// Run prints the voice
func (cmd *VoiceGetCmd) Run(ctx server.Cmd) error {
	return WithClient(ctx, "cache.VoiceGetCmd", func(ctx context.Context, client *httpclient.Client) error {
		voice, err := client.GetVoice(ctx, cmd.Name)
		if err != nil {
			return err
		}
		fmt.Println(voice)
		return nil
	})
}

// Run uploads the clip, and creates the voice
func (cmd *VoiceCreateCmd) Run(ctx server.Cmd) error {
	debug := ctx.IsDebug()
	clip, err := os.Open(cmd.File)
	if err != nil {
		return err
	}
	defer clip.Close()
	return WithClient(ctx, "cache.VoiceCreateCmd", func(ctx context.Context, client *httpclient.Client) error {
		voice, err := client.CreateVoice(ctx, cmd.Name, cmd.VoiceMeta, clip)
		if err != nil {
			return err
		} else if debug {
			fmt.Println(voice)
		} else {
			fmt.Println("Created voice", voice.Name)
		}
		return nil
	})
}

// Run changes what's given of the voice, keeping the rest, as the API
// replaces all of it
func (cmd *VoiceUpdateCmd) Run(ctx server.Cmd) error {
	debug := ctx.IsDebug()
	return WithClient(ctx, "cache.VoiceUpdateCmd", func(ctx context.Context, client *httpclient.Client) error {
		voice, err := client.GetVoice(ctx, cmd.Name)
		if err != nil {
			return err
		}
		meta := voice.VoiceMeta
		if cmd.Description != nil {
			meta.Description = *cmd.Description
		}
		if cmd.Transcript != nil {
			meta.Transcript = *cmd.Transcript
		}
		if cmd.Language != nil {
			meta.Language = *cmd.Language
		}
		if voice, err = client.UpdateVoice(ctx, cmd.Name, meta); err != nil {
			return err
		} else if debug {
			fmt.Println(voice)
		} else {
			fmt.Println("Updated voice", voice.Name)
		}
		return nil
	})
}

// Run deletes the voice
func (cmd *VoiceDeleteCmd) Run(ctx server.Cmd) error {
	debug := ctx.IsDebug()
	return WithClient(ctx, "cache.VoiceDeleteCmd", func(ctx context.Context, client *httpclient.Client) error {
		voice, err := client.DeleteVoice(ctx, cmd.Name)
		if err != nil {
			return err
		} else if debug {
			fmt.Println(voice)
		} else {
			fmt.Println("Deleted voice", voice.Name)
		}
		return nil
	})
}

///////////////////////////////////////////////////////////////////////////////
// TABLE

func (voiceRow) Header() []string {
	return []string{"Name", "Language", "Format", "Duration", "Size", "Description"}
}

func (voiceRow) Width(int) int {
	return 0
}

func (v voiceRow) Cell(col int) tui.CellText {
	switch col {
	case 0:
		return v.Name
	case 1:
		return v.Language
	case 2:
		return v.Format
	case 3:
		return strconv.FormatFloat(v.Duration, 'f', 1, 64) + "s"
	case 4:
		return size(v.Size)
	case 5:
		return v.Description
	default:
		return ""
	}
}
