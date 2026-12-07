#include "batch.h"
#include "error.h"
#include "llama.h"
#include <new>
#include <vector>

// A batch of tokens. llama.cpp's llama_batch_ext is tied to a context, so the
// tokens are kept here and copied into one on each decode or encode, as
// llama.cpp's own compatibility layer did for the old llama_batch.
struct llama_go_batch {
    int32_t capacity;                       // Maximum tokens this batch can hold
    int32_t n_seq_max;                      // Maximum sequence IDs per token
    std::vector<llama_token> token;         // Token ids
    std::vector<llama_pos> pos;             // Positions
    std::vector<int8_t> logits;             // Output logits for each token
    std::vector<int32_t> n_seq_id;          // Number of sequence IDs for each token
    std::vector<llama_seq_id> seq_id;       // Sequence IDs, n_seq_max for each token
};

static bool batch_push(llama_go_batch* b, int32_t token, int32_t pos,
                       const int32_t* seq_ids, int32_t n_seq, bool logits) {
    if ((int32_t)b->token.size() >= b->capacity) {
        return false;
    }
    b->token.push_back(token);
    b->pos.push_back(pos);
    b->logits.push_back(logits ? 1 : 0);
    b->n_seq_id.push_back(n_seq);
    for (int32_t i = 0; i < b->n_seq_max; i++) {
        b->seq_id.push_back(i < n_seq ? seq_ids[i] : 0);
    }
    return true;
}

// Copy the batch into a llama_batch_ext for ctx and process it.
// Returns llama_process's result, or a LLAMA_GO_BATCH_* code with the error
// set when the batch doesn't fit the context.
static int32_t batch_process(llama_context* ctx, llama_go_batch* b, llama_process_type type, bool* built) {
    *built = false;
    llama_batch_ext* ext = nullptr;
    try {
        ext = llama_batch_ext_init(ctx);
    } catch (...) {
        llama_go_set_error("batch: allocation failed");
        return -1;
    }

    const int32_t n = (int32_t)b->token.size();
    for (int32_t i = 0; i < n; i++) {
        const llama_seq_id* sids = &b->seq_id[(size_t)i * b->n_seq_max];
        int32_t idx = llama_batch_ext_add_token(ext, sids[0], b->token[i]);
        if (idx < 0) {
            llama_batch_ext_free(ext);
            switch (idx) {
            case -1:
                llama_go_set_error("batch: more tokens than the context's batch size");
                return LLAMA_GO_BATCH_TOO_LARGE;
            case -2:
                llama_go_set_error("batch: token not in the vocabulary");
                return LLAMA_GO_BATCH_BAD_TOKEN;
            default:
                llama_go_set_error("batch: invalid sequence id");
                return LLAMA_GO_BATCH_BAD_SEQ_ID;
            }
        }
        for (int32_t s = 1; s < b->n_seq_id[i]; s++) {
            if (!llama_batch_ext_add_seq(ext, idx, sids[s])) {
                llama_batch_ext_free(ext);
                llama_go_set_error("batch: invalid sequence id");
                return LLAMA_GO_BATCH_BAD_SEQ_ID;
            }
        }
        llama_pos pos = b->pos[i];
        llama_batch_ext_set_pos(ext, idx, &pos);
        llama_batch_ext_set_output_logits(ext, idx, b->logits[i] != 0);
    }

    *built = true;
    int32_t result = llama_process(ctx, type, ext);
    llama_batch_ext_free(ext);
    return result;
}

extern "C" {

llama_go_batch* llama_go_batch_init(int32_t n_tokens, int32_t n_seq_max) {
    if (n_tokens <= 0 || n_seq_max <= 0) {
        llama_go_set_error("batch init: invalid parameters");
        return nullptr;
    }

    auto* b = new (std::nothrow) llama_go_batch;
    if (!b) {
        llama_go_set_error("batch init: allocation failed");
        return nullptr;
    }
    b->capacity = n_tokens;
    b->n_seq_max = n_seq_max;

    try {
        b->token.reserve(n_tokens);
        b->pos.reserve(n_tokens);
        b->logits.reserve(n_tokens);
        b->n_seq_id.reserve(n_tokens);
        b->seq_id.reserve((size_t)n_tokens * n_seq_max);
    } catch (...) {
        delete b;
        llama_go_set_error("batch init: allocation failed");
        return nullptr;
    }

    return b;
}

void llama_go_batch_free(llama_go_batch* batch) {
    delete batch;
}

void llama_go_batch_clear(llama_go_batch* batch) {
    if (batch) {
        batch->token.clear();
        batch->pos.clear();
        batch->logits.clear();
        batch->n_seq_id.clear();
        batch->seq_id.clear();
    }
}

int32_t llama_go_batch_n_tokens(llama_go_batch* batch) {
    return batch ? (int32_t)batch->token.size() : 0;
}

int32_t llama_go_batch_capacity(llama_go_batch* batch) {
    return batch ? batch->capacity : 0;
}

bool llama_go_batch_add(llama_go_batch* batch, int32_t token, int32_t pos, int32_t seq_id, bool logits) {
    if (!batch) {
        return false;
    }
    return batch_push(batch, token, pos, &seq_id, 1, logits);
}

bool llama_go_batch_add_seq(llama_go_batch* batch, int32_t token, int32_t pos,
                            const int32_t* seq_ids, int32_t n_seq, bool logits) {
    if (!batch || !seq_ids || n_seq <= 0) {
        return false;
    }
    if (n_seq > batch->n_seq_max) {
        n_seq = batch->n_seq_max;  // Clamp to max
    }
    return batch_push(batch, token, pos, seq_ids, n_seq, logits);
}

int32_t llama_go_batch_add_tokens(llama_go_batch* batch, const int32_t* tokens, int32_t n_tokens,
                                   int32_t pos_start, int32_t seq_id, bool logits_last) {
    if (!batch || !tokens || n_tokens <= 0) {
        return 0;
    }

    int32_t added = 0;
    for (int32_t i = 0; i < n_tokens; i++) {
        bool output_logits = logits_last && (i == n_tokens - 1);
        if (!batch_push(batch, tokens[i], pos_start + i, &seq_id, 1, output_logits)) {
            break;
        }
        added++;
    }
    return added;
}

void llama_go_batch_set_logits(llama_go_batch* batch, int32_t idx, bool logits) {
    if (batch && idx >= 0 && idx < (int32_t)batch->logits.size()) {
        batch->logits[idx] = logits ? 1 : 0;
    }
}

int32_t llama_go_batch_decode(void* ctx_handle, llama_go_batch* batch) {
    if (!ctx_handle || !batch) {
        llama_go_set_error("batch decode: invalid context or batch");
        return -1;
    }

    auto* ctx = static_cast<llama_context*>(ctx_handle);
    bool built;
    int32_t result = batch_process(ctx, batch, LLAMA_PROCESS_TYPE_DECODE, &built);
    if (result == 1) {
        llama_go_set_error("batch decode: no KV slot available");
    } else if (result != 0 && built) {
        llama_go_set_error("batch decode failed");
    }
    return result;
}

int32_t llama_go_batch_encode(void* ctx_handle, llama_go_batch* batch) {
    if (!ctx_handle || !batch) {
        llama_go_set_error("batch encode: invalid context or batch");
        return -1;
    }

    auto* ctx = static_cast<llama_context*>(ctx_handle);
    bool built;
    int32_t result = batch_process(ctx, batch, LLAMA_PROCESS_TYPE_ENCODE, &built);
    if (result != 0 && built) {
        llama_go_set_error("batch encode failed");
    }
    return result;
}

} // extern "C"
