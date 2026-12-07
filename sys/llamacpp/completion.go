package llamacpp

/*
#include "completion.h"
#include "llama.h"
#include <stdbool.h>
#include <stdlib.h>
*/
import "C"
import (
	"context"
	"runtime/cgo"
	"strings"
	"unsafe"
)

///////////////////////////////////////////////////////////////////////////////
// TYPES

// CompletionOptions configures text generation
type CompletionOptions struct {
	// MaxTokens is the maximum number of tokens to generate (0 = default 128)
	MaxTokens int

	// StopWords are strings that stop generation when encountered
	StopWords []string

	// OnToken callback is called for each generated token
	// Return false to stop generation early
	OnToken func(token string) bool

	// Sampler parameters
	SamplerParams SamplerParams

	// EnablePrefixCaching reuses KV cache for matching prompt prefix
	EnablePrefixCaching bool

	// AbortContext cancels generation when done
	AbortContext context.Context
}

// DefaultCompletionOptions returns sensible defaults
func DefaultCompletionOptions() CompletionOptions {
	return CompletionOptions{
		MaxTokens:           2048,
		StopWords:           nil,
		OnToken:             nil,
		SamplerParams:       DefaultSamplerParams(),
		EnablePrefixCaching: true,
	}
}

///////////////////////////////////////////////////////////////////////////////
// C++ CALLBACK BRIDGE

// Callbacks receive a cgo.Handle to the Go value, as an integer, so no Go
// pointer is passed to C

//export goTokenCallback
func goTokenCallback(handle C.uintptr_t, token *C.char) C.bool {
	if handle == 0 {
		return C.bool(true)
	}
	callback, ok := cgo.Handle(handle).Value().(func(string) bool)
	if !ok || callback == nil {
		return C.bool(true)
	}
	return C.bool(callback(C.GoString(token)))
}

//export goAbortCallback
func goAbortCallback(handle C.uintptr_t) C.bool {
	if handle == 0 {
		return C.bool(false)
	}
	ctx, ok := cgo.Handle(handle).Value().(context.Context)
	if !ok || ctx == nil {
		return C.bool(false)
	}
	return C.bool(ctx.Err() != nil)
}

///////////////////////////////////////////////////////////////////////////////
// TEXT GENERATION

// CompleteNative generates text completion using the C++ generation loop
func (ctx *Context) CompleteNative(prompt string, opts CompletionOptions) (string, error) {
	text, _, err := ctx.CompleteNativeWithStopInfo(prompt, opts)
	return text, err
}

// CompleteNativeWithStopInfo generates text completion and returns whether a stop sequence was hit
func (ctx *Context) CompleteNativeWithStopInfo(prompt string, opts CompletionOptions) (string, bool, error) {
	if ctx.handle == nil {
		return "", false, ErrInvalidContext
	}

	if ctx.model == nil || ctx.model.handle == nil {
		return "", false, ErrInvalidModel
	}

	// Set up default options
	if opts.MaxTokens <= 0 {
		opts.MaxTokens = DefaultCompletionOptions().MaxTokens
	}

	// Register callback if provided
	var callbackHandle cgo.Handle
	if opts.OnToken != nil {
		callbackHandle = cgo.NewHandle(opts.OnToken)
		defer callbackHandle.Delete()
	}

	// Register abort callback if provided: checked between tokens, and
	// during a decode by the CPU backend
	var abortHandle cgo.Handle
	if opts.AbortContext != nil {
		abortHandle = cgo.NewHandle(opts.AbortContext)
		C.llama_go_completion_set_abort(ctx.handle, C.uintptr_t(abortHandle))
		defer func() {
			C.llama_go_completion_set_abort(ctx.handle, 0)
			abortHandle.Delete()
		}()
	}

	// Convert SamplerParams to C struct
	cParams := C.llama_go_completion_default_params()
	cParams.seed = C.uint32_t(opts.SamplerParams.Seed)
	cParams.temperature = C.float(opts.SamplerParams.Temperature)
	cParams.top_k = C.int32_t(opts.SamplerParams.TopK)
	cParams.top_p = C.float(opts.SamplerParams.TopP)
	cParams.min_p = C.float(opts.SamplerParams.MinP)
	cParams.repeat_penalty = C.float(opts.SamplerParams.RepeatPenalty)
	cParams.repeat_last_n = C.int32_t(opts.SamplerParams.RepeatLastN)
	cParams.frequency_penalty = C.float(opts.SamplerParams.FrequencyPenalty)
	cParams.presence_penalty = C.float(opts.SamplerParams.PresencePenalty)
	cParams.max_tokens = C.int32_t(opts.MaxTokens)
	cParams.enable_prefix_caching = C.bool(opts.EnablePrefixCaching)

	// Convert stop words to C array
	var cStopWords **C.char
	if len(opts.StopWords) > 0 {
		cStopWords = (**C.char)(C.malloc(C.size_t(len(opts.StopWords)+1) * C.size_t(unsafe.Sizeof(uintptr(0)))))
		defer C.free(unsafe.Pointer(cStopWords))

		stopWordsSlice := (*[1 << 30]*C.char)(unsafe.Pointer(cStopWords))[: len(opts.StopWords)+1 : len(opts.StopWords)+1]
		for i, word := range opts.StopWords {
			stopWordsSlice[i] = C.CString(word)
			defer C.free(unsafe.Pointer(stopWordsSlice[i]))
		}
		stopWordsSlice[len(opts.StopWords)] = nil
		cParams.stop_words = cStopWords
		cParams.stop_words_count = C.int32_t(len(opts.StopWords))
	}

	// Set callback handle if provided
	cParams.callback_handle = C.uintptr_t(callbackHandle)
	cParams.abort_handle = C.uintptr_t(abortHandle)

	// The tokens in memory from the last completion, copied to C memory, as
	// cParams is passed to C
	if opts.EnablePrefixCaching && len(ctx.cached) > 0 {
		n := len(ctx.cached)
		cached := (*C.int32_t)(C.malloc(C.size_t(n) * C.size_t(unsafe.Sizeof(C.int32_t(0)))))
		defer C.free(unsafe.Pointer(cached))
		copy(unsafe.Slice((*Token)(unsafe.Pointer(cached)), n), ctx.cached)
		cParams.cached_tokens = cached
		cParams.n_cached_tokens = C.int32_t(n)
	}

	// Convert prompt to C string
	cPrompt := C.CString(prompt)
	defer C.free(unsafe.Pointer(cPrompt))

	// Call C++ generation function
	cResult := C.llama_go_completion_generate(ctx.handle, ctx.model.handle, cPrompt, &cParams)

	// Remember what is in memory, for the next completion's prefix caching
	ctx.cached = nil
	if cResult != nil && cResult.n_tokens > 0 {
		ctx.cached = append([]Token(nil), unsafe.Slice((*Token)(unsafe.Pointer(cResult.tokens)), int(cResult.n_tokens))...)
	}

	// When aborted, return the text so far with the context's error
	var abortErr error
	if opts.AbortContext != nil {
		abortErr = opts.AbortContext.Err()
	}
	if cResult == nil {
		if abortErr != nil {
			return "", false, abortErr
		}
		return "", false, getLastError()
	}
	defer C.llama_go_completion_free_result(cResult)

	text := C.GoString(cResult.text)
	if abortErr != nil {
		return text, false, abortErr
	}
	return text, bool(cResult.stop_word_hit), nil
}

// aborted returns ctx's error, nil if ctx is nil or not done
func aborted(ctx context.Context) error {
	if ctx == nil {
		return nil
	}
	return ctx.Err()
}

// Complete generates text completion for the given prompt
// This Go implementation makes multiple CGO calls per token.
// For better performance, use CompleteNative which keeps the generation loop in C++
func (ctx *Context) Complete(prompt string, opts CompletionOptions) (string, error) {
	if ctx.handle == nil {
		return "", ErrInvalidContext
	}

	if ctx.model == nil || ctx.model.handle == nil {
		return "", ErrInvalidModel
	}

	// Tokenize prompt
	tokenizeOpts := DefaultTokenizeOptions()
	tokenizeOpts.AddSpecial = true
	tokens, err := ctx.model.Tokenize(prompt, tokenizeOpts)
	if err != nil {
		return "", err
	}

	if len(tokens) == 0 {
		return "", ErrInvalidArgument.With("empty token sequence")
	}

	// Check context size
	nCtx := int(ctx.ContextSize())
	if len(tokens) >= nCtx {
		return "", ErrInvalidArgument.With("prompt too long for context size")
	}

	// Set max tokens
	maxTokens := opts.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 128
	}

	// Create sampler
	sampler, err := NewSampler(ctx.model, opts.SamplerParams)
	if err != nil {
		return "", err
	}
	defer sampler.Close()

	// Keep the cached tokens which match the start of the prompt, as
	// CompleteNative does, and remember what is in memory when done
	nKeep := 0
	if opts.EnablePrefixCaching {
		// The memory must still hold exactly the cached tokens
		cached := ctx.cached
		if int(ctx.MemorySeqPosMax(0)) != len(cached)-1 {
			cached = nil
		}
		for nKeep < len(cached) && nKeep < len(tokens)-1 && cached[nKeep] == tokens[nKeep] {
			nKeep++
		}
		if nKeep > 0 && !bool(C.llama_memory_seq_rm(C.llama_get_memory((*C.struct_llama_context)(ctx.handle)), 0, C.llama_pos(nKeep), -1)) {
			nKeep = 0
		}
	}
	if nKeep == 0 {
		ctx.MemoryClear(true)
	}
	kv := append([]Token(nil), tokens[:nKeep]...)
	defer func() { ctx.cached = kv }()

	// Create batch and decode the rest of the prompt
	batch, err := BatchFromTokens(tokens[nKeep:], int32(nKeep), 0, true)
	if err != nil {
		return "", err
	}
	defer batch.Close()

	if err := aborted(opts.AbortContext); err != nil {
		return "", err
	}
	if err := batch.Decode(ctx); err != nil {
		kv = nil
		return "", err
	}
	kv = append(kv, tokens[nKeep:]...)

	// Generation loop
	var result strings.Builder
	nPast := len(tokens)

	for i := 0; i < maxTokens; i++ {
		if err := aborted(opts.AbortContext); err != nil {
			return result.String(), err
		}
		// Sample next token
		newToken, err := sampler.Sample(ctx, -1)
		if err != nil {
			break
		}

		// Check for EOS
		if ctx.model.IsEOG(newToken) {
			break
		}

		// Detokenize
		detokenizeOpts := DefaultDetokenizeOptions()
		tokenStr, err := ctx.model.Detokenize([]Token{newToken}, detokenizeOpts)
		if err != nil {
			break
		}
		result.WriteString(tokenStr)

		// Call callback if provided
		if opts.OnToken != nil {
			if !opts.OnToken(tokenStr) {
				break // User requested stop
			}
		}

		// Check stop words
		if len(opts.StopWords) > 0 {
			currentText := result.String()
			shouldStop := false
			for _, stopWord := range opts.StopWords {
				if strings.Contains(currentText, stopWord) {
					shouldStop = true
					break
				}
			}
			if shouldStop {
				break
			}
		}

		// Decode the sampled token for next iteration
		genBatch, err := BatchFromTokens([]Token{newToken}, int32(nPast), 0, true)
		if err != nil {
			break
		}

		if err := genBatch.Decode(ctx); err != nil {
			genBatch.Close()
			kv = nil // what the failed decode left in memory is unknown
			break
		}
		genBatch.Close()
		kv = append(kv, newToken)

		nPast++
	}

	// When aborted, however the loop ended, return the text so far with the
	// context's error, as CompleteNative does
	return result.String(), aborted(opts.AbortContext)
}

// CompleteWithMessages generates a completion using chat messages
// The messages are formatted using the model's chat template
func (ctx *Context) CompleteWithMessages(messages []ChatMessage, opts CompletionOptions) (string, error) {
	if ctx.model == nil {
		return "", ErrInvalidModel
	}

	// Apply chat template
	prompt, err := ApplyTemplateWithModel(ctx.model, "", messages, true)
	if err != nil {
		return "", err
	}

	return ctx.Complete(prompt, opts)
}
