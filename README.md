# go-llama

[![Go Reference](https://pkg.go.dev/badge/github.com/mutablelogic/go-llama.svg)](https://pkg.go.dev/github.com/mutablelogic/go-llama)
[![License](https://img.shields.io/badge/license-Apache-blue.svg)](LICENSE)

Go bindings for [llama.cpp](https://github.com/ggml-org/llama.cpp) and
[whisper.cpp](https://github.com/ggml-org/whisper.cpp), built against one shared ggml:

- Text generation, chat templates, grammars and embeddings (llama.cpp).
- Text to speech, through libmtmd: Soprano, Kokoro, tiny-voca, Qwen3-TTS and others.
- Speech to text with whisper.cpp, and Parakeet TDT models.
- GPU backends loaded at runtime: CUDA and Vulkan on Linux, Metal on macOS.

The model store, HTTP server and CLI were removed while they're redesigned around all of these.
[docs/pkg.md](docs/pkg.md) describes what they did.

## Docker

`ghcr.io/mutablelogic/gollama` runs the server on docker-cudaml's `ml-rt` image. The GPU backend is
picked at runtime: CUDA, else Vulkan, else the best CPU variant.

~~~bash
# NVIDIA (amd64, arm64 servers)
docker run --gpus all -p 8084:8084 -v gollama:/var/lib/gollama ghcr.io/mutablelogic/gollama
# Intel, AMD and other Vulkan GPUs
docker run --device /dev/dri -p 8084:8084 -v gollama:/var/lib/gollama ghcr.io/mutablelogic/gollama
# Jetson Orin on JetPack 6
docker run --runtime nvidia -p 8084:8084 -v gollama:/var/lib/gollama ghcr.io/mutablelogic/gollama:latest-jetson
~~~

- Models and voices are in `/var/lib/gollama`; task files, such as audio, in `/var/cache/gollama`.
- [docker/compose.yaml](docker/compose.yaml) has a service for each, picked with a profile:
  `docker compose -f docker/compose.yaml --profile vulkan up -d`.
- `make docker` builds the image from [docker/Dockerfile](docker/Dockerfile) for this machine's architecture, and `PLATFORM=jetson` for Jetson.
- Releases build and push `<version>` and `latest` (amd64, arm64), and `<version>-jetson` and `latest-jetson`.

## Development

### Project Structure

- `sys/llamacpp` contains native bindings to llama.cpp, including text to speech (`Speech`, through libmtmd)
- `sys/gguf` contains GGUF parsing helpers
- `sys/whisper` contains native bindings to whisper.cpp
- `sys/parakeet` contains native bindings to whisper.cpp's Parakeet TDT models
- `sys/ggml` loads ggml's backends and lists their devices
- `cache` downloads and loads models and voices, with an HTTP API (`cache/httphandler`)
- `httpclient` is a client of the cache's, tasks' and inference HTTP APIs, which needs none of the libraries
- `cmd/gollama` is the server
- `task` queues tasks, such as transcriptions, and runs them in a pool of a number at once
- `task/httphandler` is the task manager's HTTP API: list, get, cancel and delete tasks
- `inference` makes tasks of requests, such as speaking text, which run the cache's models
- `inference/httphandler` is its HTTP API, with the task manager's: speak text, and get the audio
- `third_party/docker-cudaml` is a submodule which pins and builds ggml, llama.cpp and whisper.cpp

### Building

~~~bash
# Build ggml, llama.cpp and whisper.cpp into build/install (once; make libs to rebuild)
make libs
~~~

ggml, llama.cpp and whisper.cpp are built as shared libraries, which the bindings link from `build/install`.
Set `PREFIX` to install them elsewhere, or to use libraries already installed, such as `/opt/ggml` in the
`ghcr.io/mutablelogic/ml-dev` image.

- **Linux:** CUDA is built if `nvcc` is found, and Vulkan if `glslc` and the Vulkan headers are.
  GPU backends are loaded at runtime, so one binary runs on CPU, CUDA or Vulkan.
- **macOS:** Metal is built in.
- Override with `GGML_CUDA=ON|OFF` or `GGML_VULKAN=ON|OFF` (for example `make libs GGML_CUDA=OFF`).

Build the server with `make build`, then run it with `build/gollama run`. Models and voices are kept in
the user's data folder, and files which tasks make, such as audio, in the user's cache folder, until the task is
deleted. Turn engines off with
`--no-llamacpp`, `--no-llamatts`, `--no-whisper` or `--no-parakeet`.

`make client` builds `gollama` without the server, which needs none of the libraries. Both have the commands which
call a server, such as `gollama models`, `gollama model-download` and `gollama voice-create`, at `$GOLLAMA_ADDR`.

Run `go vet` and the tests with `make test`, or the tests with the race detector with `make race-test`.
The tests download models, once, to the user cache directory:

- Parakeet (356 MB), which also checks what the text to speech models say
- Text to speech: Soprano (146 MB), tiny-voca (26 MB), Kokoro (270 MB) and Qwen3-TTS (1.5 GB)

`TEST_FLAGS=-short` skips those tests. GitHub Actions runs `make vet race-test TEST_FLAGS=-short` on each
pull request, with the libraries cached for each docker-cudaml commit.

## Contributing & License

Please file issues and feature requests in GitHub issues. Licensed under Apache 2.0.
