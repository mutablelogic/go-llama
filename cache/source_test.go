package cache_test

import (
	"strings"
	"testing"

	// Packages
	llama "github.com/mutablelogic/go-llama"
	cache "github.com/mutablelogic/go-llama/cache"
	assert "github.com/stretchr/testify/assert"
)

func Test_Source_001(t *testing.T) {
	// URLs of models, and where they go in the cache
	tests := []struct {
		url  string
		want cache.Source
	}{
		{"hf://ggml-org/Kokoro-82M-GGUF/Kokoro-82M-Q8_0.gguf", cache.Source{
			URL:  "https://huggingface.co/ggml-org/Kokoro-82M-GGUF/resolve/main/Kokoro-82M-Q8_0.gguf",
			Repo: "ggml-org/Kokoro-82M-GGUF", Variant: "Q8_0", File: "Kokoro-82M-Q8_0.gguf", Path: "ggml-org/Kokoro-82M-GGUF/Kokoro-82M-Q8_0",
		}},
		{"hf://org/repo@dev/sub/model-q4_k_m.gguf", cache.Source{
			URL:  "https://huggingface.co/org/repo/resolve/dev/sub/model-q4_k_m.gguf",
			Repo: "org/repo", Variant: "Q4_K_M", File: "model-q4_k_m.gguf", Path: "org/repo/model-q4_k_m",
		}},
		{"https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-q5_1.bin", cache.Source{
			URL:  "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny-q5_1.bin",
			Repo: "ggerganov/whisper.cpp", Variant: "Q5_1", File: "ggml-tiny-q5_1.bin", Path: "ggerganov/whisper.cpp/ggml-tiny-q5_1",
		}},
		{"https://huggingface.co/org/repo/blob/main/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf", cache.Source{
			URL:  "https://huggingface.co/org/repo/resolve/main/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf",
			Repo: "org/repo", Variant: "Q4_K_M", File: "Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M.gguf", Path: "org/repo/Qwen3-TTS-12Hz-1.7B-Base-Q4_K_M",
		}},
		{"https://huggingface.co/org/repo/resolve/main/model-BF16.gguf", cache.Source{
			URL:  "https://huggingface.co/org/repo/resolve/main/model-BF16.gguf",
			Repo: "org/repo", Variant: "BF16", File: "model-BF16.gguf", Path: "org/repo/model-BF16",
		}},
		{"hf://org/repo/Big-Q4_K_M-00001-of-00003.gguf", cache.Source{
			URL:  "https://huggingface.co/org/repo/resolve/main/Big-Q4_K_M-00001-of-00003.gguf",
			Repo: "org/repo", Variant: "Q4_K_M", File: "Big-Q4_K_M-00001-of-00003.gguf", Path: "org/repo/Big-Q4_K_M",
		}},
		{"https://example.com/models/tiny.gguf", cache.Source{
			URL:  "https://example.com/models/tiny.gguf",
			Repo: "example.com/models", File: "tiny.gguf", Path: "example.com/models/tiny",
		}},
	}
	for _, test := range tests {
		t.Run(test.url, func(t *testing.T) {
			src, err := cache.ParseSource(test.url)
			if assert.NoError(t, err) {
				assert.Equal(t, test.want, *src)
			}
		})
	}
}

func Test_Source_002(t *testing.T) {
	// URLs which aren't of a model's file
	for _, url := range []string{
		"",
		"file:///tmp/model.gguf",
		"hf://org",
		"hf://org/repo",
		"https://huggingface.co/org/repo",
		"https://huggingface.co/org/repo/tree/main/model.gguf",
		"https://example.com/",
		"hf://org/repo/../model.gguf",
		"hf://org/repo/.hidden.gguf",
		"http://../escaped/model.gguf",
		"http://./model.gguf",
		"https://huggingface.co/../repo/resolve/main/model.gguf",
		"https://example.com/org/repo/model%0A.gguf",
		"https://example.com/org/repo/a%20b.gguf",
		"https://example.com/org/repo/-model.gguf",
		"https://example.com/org/a:b/model.gguf",
		"https://example.com/org/repo/a%5Cb.gguf",
		"https://example.com/org/repo/" + strings.Repeat("a", 252) + ".gguf",
	} {
		_, err := cache.ParseSource(url)
		assert.ErrorIs(t, err, llama.ErrInvalidArgument, url)
	}
}
