# The removed pkg and cmd

`pkg/llamacpp` and `cmd/go-llama` were removed on 2026-12-07, to rethink their structure around
all the bindings, not only llama.cpp. They are in git history at `e894963`.

## pkg/llamacpp

A `Llama` singleton over `sys/llamacpp`:

- **Store** (`store/`): a directory of GGUF files.
  - List, get (by relative path, filename or model name) and delete.
  - Metadata read from each file with `sys/gguf`: architecture, context and embedding size,
    layers, heads, chat template, raw key/values.
  - Pull from `hf://org/repo[@branch]/path/file.gguf` or an https URL (Hugging Face
    `/resolve/` and `/blob/` URLs too).
  - Skips the download when a file of the same size exists, and reports progress through a callback.
- **Model cache**: `LoadModel` / `UnloadModel` keep `*llamacpp.Model` handles by name.
  - Options: GPU index, layers offloaded, mmap, mlock.
  - Each cached model has a RWMutex and runtime stats (parameters, size, layers).
- **Tasks**: `WithModel` and `WithContext` load a model if needed, then call a function.
  - `WithContext` creates a context for the call and frees it after.
  - Context size defaults to the model's; batch size equals the context size, so a prompt
    decodes in one batch.
  - Options: threads, attention type, flash attention, embeddings, unified KV.
- **Operations**: completion and chat (streaming chunks, stop words trimmed across chunk
  boundaries, finish reason, token usage), embeddings (a batch of texts), tokenize and detokenize.
- **Reasoning**: splits `<think>...</think>` style output into thinking and content.
- **GPU info**: devices, memory and the backend name.
- **OpenTelemetry** spans on each operation.

## HTTP API

`httphandler/` registered these routes under a prefix (default `/api`), with `httpclient/`
as their client:

- `GET /model` lists models; `POST /model` pulls one, streaming progress.
- `GET /model/{id}`, `POST /model/{id}` (load or unload), `DELETE /model/{id}`.
- `POST /completion` and `POST /chat`, streaming as server-sent events.
- `POST /embed`, `POST /tokenize`, `POST /detokenize`.

## cmd/go-llama

A kong CLI, as a server (`run`, `gpuinfo`) or a client of it (`GOLLAMA_ADDR`):

- Models: `models`, `model`, `pull`, `load`, `unload`, `delete`.
- Generation: `chat` (interactive, with readline), `complete`, `embed`.
- Tokenizer: `tokenize`, `detokenize`.
- OpenTelemetry export through `OTEL_EXPORTER_OTLP_*`.

## Also removed

- `etc/Dockerfile.{debian,cuda,vulkan}`, which built the server image `ghcr.io/mutablelogic/go-llama`.
- The `cli.yml` workflow, which built the client for each platform on a tag.
- The `docker.yaml` workflow, which built the images on a release.

## Known issues to fix in the rewrite

- `schema.CachedModel` embeds a mutex and is copied by value in `String()` (`go vet`).
- The model cache is keyed by name, with no limit on memory.
- Only llama.cpp models: whisper, parakeet and speech models (and their mmproj files) have no place in it.
