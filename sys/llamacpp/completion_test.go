package llamacpp_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/mutablelogic/go-llama/sys/llamacpp"
)

const testModelCompletion = "../../testdata/stories260K.gguf"

// TestBasicCompletion tests simple text completion
func TestBasicCompletion(t *testing.T) {
	llamacpp.Init()
	defer llamacpp.Cleanup()

	// Load model
	modelParams := llamacpp.DefaultModelParams()
	model, err := llamacpp.LoadModel(testModelCompletion, modelParams)
	if err != nil {
		t.Fatalf("Failed to load model: %v", err)
	}
	defer model.Close()

	// Create context
	ctxParams := llamacpp.DefaultContextParams()
	ctxParams.NCtx = 512
	ctx, err := llamacpp.NewContext(model, ctxParams)
	if err != nil {
		t.Fatalf("Failed to create context: %v", err)
	}
	defer ctx.Close()

	// Test completion
	opts := llamacpp.DefaultCompletionOptions()
	opts.MaxTokens = 20
	opts.SamplerParams = llamacpp.GreedySamplerParams() // Deterministic

	result, err := ctx.Complete("Once upon a time", opts)
	if err != nil {
		t.Fatalf("Completion failed: %v", err)
	}

	if result == "" {
		t.Error("Got empty completion result")
	}

	t.Logf("Completion result: %q", result)
}

// TestCompletionWithCallback tests token streaming callback
func TestCompletionWithCallback(t *testing.T) {
	llamacpp.Init()
	defer llamacpp.Cleanup()

	// Load model
	modelParams := llamacpp.DefaultModelParams()
	model, err := llamacpp.LoadModel(testModelCompletion, modelParams)
	if err != nil {
		t.Fatalf("Failed to load model: %v", err)
	}
	defer model.Close()

	// Create context
	ctxParams := llamacpp.DefaultContextParams()
	ctxParams.NCtx = 512
	ctx, err := llamacpp.NewContext(model, ctxParams)
	if err != nil {
		t.Fatalf("Failed to create context: %v", err)
	}
	defer ctx.Close()

	// Track tokens
	var tokens []string
	opts := llamacpp.DefaultCompletionOptions()
	opts.MaxTokens = 10
	opts.SamplerParams = llamacpp.GreedySamplerParams()
	opts.OnToken = func(token string) bool {
		tokens = append(tokens, token)
		return true // Continue
	}

	result, err := ctx.Complete("Hello", opts)
	if err != nil {
		t.Fatalf("Completion failed: %v", err)
	}

	if len(tokens) == 0 {
		t.Error("No tokens received in callback")
	}

	// Verify tokens reconstruct result
	reconstructed := strings.Join(tokens, "")
	if reconstructed != result {
		t.Errorf("Tokens don't match result: %q vs %q", reconstructed, result)
	}

	t.Logf("Received %d tokens: %v", len(tokens), tokens)
}

// TestCompletionWithStopWords tests stop word handling
func TestCompletionWithStopWords(t *testing.T) {
	llamacpp.Init()
	defer llamacpp.Cleanup()

	// Load model
	modelParams := llamacpp.DefaultModelParams()
	model, err := llamacpp.LoadModel(testModelCompletion, modelParams)
	if err != nil {
		t.Fatalf("Failed to load model: %v", err)
	}
	defer model.Close()

	// Create context
	ctxParams := llamacpp.DefaultContextParams()
	ctxParams.NCtx = 512
	ctx, err := llamacpp.NewContext(model, ctxParams)
	if err != nil {
		t.Fatalf("Failed to create context: %v", err)
	}
	defer ctx.Close()

	// Generate with stop words
	opts := llamacpp.DefaultCompletionOptions()
	opts.MaxTokens = 50
	opts.StopWords = []string{".", "\n"}
	opts.SamplerParams = llamacpp.GreedySamplerParams()

	result, err := ctx.Complete("Once upon a time", opts)
	if err != nil {
		t.Fatalf("Completion failed: %v", err)
	}

	hasStopWord := strings.Contains(result, ".") || strings.Contains(result, "\n")
	if hasStopWord {
		t.Logf("Correctly stopped at stop word: %q", result)
	} else {
		t.Logf("Result (may not have hit stop word): %q", result)
	}
}

// abortProbe is a cancelled context which counts the abort callback's checks
type abortProbe struct {
	context.Context
	checks atomic.Int32
}

func (p *abortProbe) Err() error {
	p.checks.Add(1)
	return context.Canceled
}

// TestCompletionAbortContext checks a cancelled context stops generation,
// on any backend
func TestCompletionAbortContext(t *testing.T) {
	llamacpp.Init()
	defer llamacpp.Cleanup()

	modelParams := llamacpp.DefaultModelParams()
	model, err := llamacpp.LoadModel(testModelCompletion, modelParams)
	if err != nil {
		t.Fatalf("Failed to load model: %v", err)
	}
	defer model.Close()

	ctxParams := llamacpp.DefaultContextParams()
	ctxParams.NCtx = 512
	ctx, err := llamacpp.NewContext(model, ctxParams)
	if err != nil {
		t.Fatalf("Failed to create context: %v", err)
	}
	defer ctx.Close()

	opts := llamacpp.DefaultCompletionOptions()
	opts.MaxTokens = 10
	opts.SamplerParams = llamacpp.GreedySamplerParams()
	for name, complete := range map[string]func(string, llamacpp.CompletionOptions) (string, error){
		"Complete":       ctx.Complete,
		"CompleteNative": ctx.CompleteNative,
	} {
		t.Run(name, func(t *testing.T) {
			ctx.MemoryClear(true) // the subtests share a context
			probe := &abortProbe{Context: context.Background()}
			opts.AbortContext = probe
			result, err := complete("Hello", opts)
			t.Logf("result %q, err %v, %d checks", result, err, probe.checks.Load())
			if probe.checks.Load() == 0 {
				t.Error("abort was never checked")
			}
			if !errors.Is(err, context.Canceled) {
				t.Errorf("expected context.Canceled, got %v", err)
			}
			if result != "" {
				t.Errorf("generation was not aborted: %q", result)
			}
		})
	}
}

// TestCompletionAbortMidway cancels on the third token: the text so far
// comes back with the context's error, however generation then ends
func TestCompletionAbortMidway(t *testing.T) {
	llamacpp.Init()
	defer llamacpp.Cleanup()

	model, err := llamacpp.LoadModel(testModelCompletion, llamacpp.DefaultModelParams())
	if err != nil {
		t.Fatalf("Failed to load model: %v", err)
	}
	defer model.Close()

	ctxParams := llamacpp.DefaultContextParams()
	ctxParams.NCtx = 512
	ctx, err := llamacpp.NewContext(model, ctxParams)
	if err != nil {
		t.Fatalf("Failed to create context: %v", err)
	}
	defer ctx.Close()

	// Cancel on the third token: with more to come, on the last token, and
	// when the callback also stops
	cases := []struct {
		name      string
		maxTokens int
		keepGoing bool
	}{
		{"midway", 50, true},
		{"last", 3, true},
		{"stop", 50, false},
	}
	for name, complete := range map[string]func(string, llamacpp.CompletionOptions) (string, error){
		"Complete":       ctx.Complete,
		"CompleteNative": ctx.CompleteNative,
	} {
		for _, c := range cases {
			t.Run(name+"/"+c.name, func(t *testing.T) {
				ctx.MemoryClear(true) // the subtests share a context
				abort, cancel := context.WithCancel(context.Background())
				defer cancel()
				var tokens int
				opts := llamacpp.DefaultCompletionOptions()
				opts.MaxTokens = c.maxTokens
				opts.SamplerParams = llamacpp.GreedySamplerParams()
				opts.AbortContext = abort
				opts.OnToken = func(string) bool {
					if tokens++; tokens == 3 {
						cancel()
						return c.keepGoing
					}
					return true
				}
				result, err := complete("Hello", opts)
				t.Logf("result %q after %d tokens, err %v", result, tokens, err)
				if !errors.Is(err, context.Canceled) {
					t.Errorf("expected context.Canceled, got %v", err)
				}
				if tokens != 3 || result == "" {
					t.Errorf("expected the 3 tokens so far, got %d: %q", tokens, result)
				}
			})
		}
	}
}

// TestCompletionPrefixCaching runs completions one after another on one
// context: with prefix caching, a repeated prompt reuses the memory and gives
// what a fresh context gives; without, the memory is cleared each time
func TestCompletionPrefixCaching(t *testing.T) {
	llamacpp.Init()
	defer llamacpp.Cleanup()

	model, err := llamacpp.LoadModel(testModelCompletion, llamacpp.DefaultModelParams())
	if err != nil {
		t.Fatalf("Failed to load model: %v", err)
	}
	defer model.Close()

	newContext := func(t *testing.T) *llamacpp.Context {
		ctxParams := llamacpp.DefaultContextParams()
		ctxParams.NCtx = 512
		ctx, err := llamacpp.NewContext(model, ctxParams)
		if err != nil {
			t.Fatalf("Failed to create context: %v", err)
		}
		t.Cleanup(func() { ctx.Close() })
		return ctx
	}

	const prompt = "Once upon a time, there was a little girl"
	for name, complete := range map[string]func(*llamacpp.Context, string, llamacpp.CompletionOptions) (string, error){
		"Complete":       (*llamacpp.Context).Complete,
		"CompleteNative": (*llamacpp.Context).CompleteNative,
	} {
		for _, caching := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/caching=%v", name, caching), func(t *testing.T) {
				opts := llamacpp.DefaultCompletionOptions()
				opts.MaxTokens = 8
				opts.SamplerParams = llamacpp.GreedySamplerParams()
				opts.EnablePrefixCaching = caching

				fresh, err := complete(newContext(t), prompt, opts)
				if err != nil {
					t.Fatal(err)
				}

				// The same context: a longer prompt, then the first again
				ctx := newContext(t)
				var evaluated []int32
				for i, p := range []string{prompt, prompt + " named Lily", prompt} {
					ctx.PerfReset()
					result, err := complete(ctx, p, opts)
					if err != nil {
						t.Fatalf("call %d: %v", i, err)
					}
					if p == prompt && result != fresh {
						t.Errorf("call %d: %q, a fresh context gives %q", i, result, fresh)
					}
					perf, _ := ctx.Perf()
					evaluated = append(evaluated, perf.PromptCount)
				}

				// With caching, the second prompt's start is in memory, so
				// fewer of its tokens are evaluated
				t.Log("prompt tokens evaluated:", evaluated)
				if caching && evaluated[1] >= evaluated[0] {
					t.Errorf("the cache wasn't used: %v prompt tokens evaluated", evaluated)
				}
				if !caching && evaluated[1] <= evaluated[0] {
					t.Errorf("the memory wasn't cleared: %v prompt tokens evaluated", evaluated)
				}

				// The memory changed by other means: the cache is dropped
				if err := ctx.MemorySeqRm(0, 2, -1); err != nil {
					t.Fatal(err)
				}
				if result, err := complete(ctx, prompt, opts); err != nil {
					t.Fatal(err)
				} else if result != fresh {
					t.Errorf("after MemorySeqRm: %q, a fresh context gives %q", result, fresh)
				}
			})
		}
	}
}
