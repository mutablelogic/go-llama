package cmd

import (
	"context"
	"fmt"
	"os"
	"strings"

	// Packages
	schema "github.com/mutablelogic/go-llama/cache/schema"
	httpclient "github.com/mutablelogic/go-llama/httpclient"
	server "github.com/mutablelogic/go-server"
	tui "github.com/mutablelogic/go-server/pkg/tui"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

type ModelCommands struct {
	ModelList     ModelListCmd     `cmd:"" name:"models" help:"List the models: those in the cache, and the common models which aren't." group:"MODELS"`
	ModelGet      ModelGetCmd      `cmd:"" name:"model" help:"Get a model by its path." group:"MODELS"`
	ModelDownload ModelDownloadCmd `cmd:"" name:"model-download" help:"Download a model into the cache, and load it with --load." group:"MODELS"`
	ModelDelete   ModelDeleteCmd   `cmd:"" name:"model-delete" help:"Delete a model's files from the cache." group:"MODELS"`
	ModelUnload   ModelUnloadCmd   `cmd:"" name:"model-unload" help:"Unload a model from memory, keeping it in the cache." group:"MODELS"`
}

type ModelListCmd struct {
	schema.OffsetLimit
	Status     string `name:"status" help:"Lists only the models with this status." enum:",available,cached,loaded" default:""`
	Family     string `name:"family" help:"Lists only the models of this family, ignoring case." optional:""`
	Engine     string `name:"engine" help:"Lists only the models which this engine runs." enum:",llamacpp,llamatts,whisper,parakeet" default:""`
	Capability string `name:"capability" help:"Lists only the models with this capability, such as chat or transcribe." optional:""`
	Repo       string `name:"repo" help:"Lists only the models from this repository." optional:""`
}

type ModelGetCmd struct {
	Path string `arg:"" name:"path" help:"Path of the model, such as ggerganov/whisper.cpp/ggml-tiny-q5_1."`
}

type ModelDownloadCmd struct {
	Name      string `arg:"" name:"name" help:"Path of a common model, or URL of a file: hf://org/repo/file, a Hugging Face URL, or any other http or https URL."`
	Load      bool   `name:"load" help:"Load the model into memory once it's downloaded."`
	KeepAlive string `name:"keep-alive" help:"How long the model stays loaded while it isn't used, such as 5m, or always when it's empty." optional:""`
	Progress  bool   `name:"progress" help:"Show the download's progress, when the output is a terminal." default:"true" negatable:""`
}

type ModelDeleteCmd struct {
	Path string `arg:"" name:"path" help:"Path of the model."`
}

type ModelUnloadCmd struct {
	Path string `arg:"" name:"path" help:"Path of the model."`
}

// modelRow is a model, as a row of a table
type modelRow struct {
	*schema.Model
}

///////////////////////////////////////////////////////////////////////////////
// PUBLIC METHODS

// Run lists the models as a table, with a summary
func (cmd *ModelListCmd) Run(ctx server.Cmd) error {
	width := ctx.IsTerm()
	debug := ctx.IsDebug()
	return WithClient(ctx, "cache.ModelListCmd", func(ctx context.Context, client *httpclient.Client) error {
		models, err := client.ListModels(ctx, schema.ModelListRequest{
			OffsetLimit: cmd.OffsetLimit,
			Status:      schema.ModelStatus(cmd.Status),
			Family:      cmd.Family,
			Engine:      schema.Engine(cmd.Engine),
			Capability:  cmd.Capability,
			Repo:        cmd.Repo,
		})
		if err != nil {
			return err
		}
		if debug {
			fmt.Println(models)
			return nil
		}
		rows := make([]modelRow, 0, len(models.Body))
		for _, model := range models.Body {
			rows = append(rows, modelRow{model})
		}
		if _, err := tui.TableFor[modelRow](tui.SetWidth(width)).Write(os.Stdout, rows...); err != nil {
			return err
		}
		_, err = tui.TableSummary("models", uint(models.Count), uint(len(rows)), cmd.Offset, cmd.Limit).Write(os.Stdout)
		return err
	})
}

// Run prints the model
func (cmd *ModelGetCmd) Run(ctx server.Cmd) error {
	return WithClient(ctx, "cache.ModelGetCmd", func(ctx context.Context, client *httpclient.Client) error {
		model, err := client.GetModel(ctx, cmd.Path)
		if err != nil {
			return err
		}
		fmt.Println(model)
		return nil
	})
}

// Run downloads the model, showing its progress on one line, redrawn as it
// changes, when the output is a terminal
func (cmd *ModelDownloadCmd) Run(ctx server.Cmd) error {
	width := ctx.IsTerm()
	debug := ctx.IsDebug()
	var progress httpclient.ProgressFn
	if cmd.Progress && width > 0 {
		widget := tui.Progress(tui.SetWidth(width))
		progress = func(event schema.ProgressEvent) error {
			fmt.Print("\r")
			_, err := widget.Write(os.Stdout, event.File, event.Percent)
			return err
		}
	}
	return WithClient(ctx, "cache.ModelDownloadCmd", func(ctx context.Context, client *httpclient.Client) error {
		model, err := client.DownloadModel(ctx, schema.ModelDownloadRequest{
			Name:      cmd.Name,
			Load:      cmd.Load,
			KeepAlive: cmd.KeepAlive,
		}, progress)
		if progress != nil {
			fmt.Println()
		}
		if err != nil {
			return err
		} else if debug {
			fmt.Println(model)
		} else if model.Status == schema.ModelLoaded {
			fmt.Println("Loaded model", model.Path)
		} else {
			fmt.Println("Downloaded model", model.Path)
		}
		return nil
	})
}

// Run deletes the model
func (cmd *ModelDeleteCmd) Run(ctx server.Cmd) error {
	debug := ctx.IsDebug()
	return WithClient(ctx, "cache.ModelDeleteCmd", func(ctx context.Context, client *httpclient.Client) error {
		model, err := client.DeleteModel(ctx, cmd.Path)
		if err != nil {
			return err
		} else if debug {
			fmt.Println(model)
		} else {
			fmt.Println("Deleted model", model.Path)
		}
		return nil
	})
}

// Run unloads the model
func (cmd *ModelUnloadCmd) Run(ctx server.Cmd) error {
	debug := ctx.IsDebug()
	return WithClient(ctx, "cache.ModelUnloadCmd", func(ctx context.Context, client *httpclient.Client) error {
		model, err := client.UnloadModel(ctx, cmd.Path)
		if err != nil {
			return err
		} else if debug {
			fmt.Println(model)
		} else {
			fmt.Println("Unloaded model", model.Path)
		}
		return nil
	})
}

///////////////////////////////////////////////////////////////////////////////
// TABLE

func (modelRow) Header() []string {
	return []string{"Path", "Engine", "Status", "Family", "Size", "Capabilities", "Description"}
}

func (modelRow) Width(int) int {
	return 0
}

func (m modelRow) Cell(col int) tui.CellText {
	switch col {
	case 0:
		return m.Path
	case 1:
		return string(m.Engine)
	case 2:
		return string(m.Status)
	case 3:
		return m.Family
	case 4:
		var total int64
		for _, file := range m.Files {
			total += file.Size
		}
		return size(total)
	case 5:
		return strings.Join(m.Capabilities, ", ")
	case 6:
		return m.Description
	default:
		return ""
	}
}
