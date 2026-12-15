#include "wrapper.h"
#include "llama.cpp/include/llama.h"
#include "llama.cpp/ggml/include/ggml.h"
#include "llama.cpp/ggml/include/gguf.h"
#include "llama.cpp/common/common.h"
#include "llama.cpp/common/sampling.h"
#include "llama.cpp/common/speculative.h"
#include "llama.cpp/common/chat.h"
#include "llama.cpp/tools/mtmd/mtmd.h"
#include "llama.cpp/tools/mtmd/mtmd-helper.h"
#include "llama.cpp/tools/server/server-decision.h"
#include "llama.cpp/src/llama-ext.h"  // staging API: llama_get_embeddings_pool_span
// Use angle-bracket form so this resolves via -I paths in both modes:
// dev (-I./llama.cpp/vendor → submodule) and consumer
// (-I./cgo_headers/llama.cpp/thirdparty → vendored copy). The vendored copy
// can't live under a directory named "vendor" because Go's module zip excludes
// any nested vendor/ subtree.
#include <nlohmann/json.hpp>

#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <random>
#include <cstring>
#include <regex>
#include <mutex>

// CUDA backend header for GPU info
#ifdef GGML_USE_CUDA
#include "llama.cpp/ggml/include/ggml-cuda.h"
#endif

// Error message for the last failure, per thread so concurrent failures can't overwrite it
static thread_local std::string g_last_error;

// Global log level control
static ggml_log_level g_min_log_level = GGML_LOG_LEVEL_INFO;

// llama.cpp logs why a call failed just before returning null, on the calling thread, so
// error-level lines are kept while a log_capture is open and added to the error we report.
// This happens whatever LLAMA_LOG says, as it only decides what is printed
static thread_local bool g_log_capturing = false;
static thread_local std::string g_log_captured;
static thread_local ggml_log_level g_log_prev_level = GGML_LOG_LEVEL_NONE;

struct log_capture {
    log_capture() {
        g_log_captured.clear();
        g_log_capturing = true;
    }
    ~log_capture() {
        g_log_capturing = false;
    }

    // The message followed by what llama.cpp logged, if it logged anything
    std::string explain(const std::string& message) const {
        std::string reason;
        size_t start = 0;
        while (start < g_log_captured.size()) {
            size_t end = g_log_captured.find('\n', start);
            if (end == std::string::npos) end = g_log_captured.size();
            std::string line = g_log_captured.substr(start, end - start);
            if (!line.empty()) {
                reason += (reason.empty() ? "" : "; ") + line;
            }
            start = end + 1;
        }
        return reason.empty() ? message : message + ": " + reason;
    }
};

// Log callback that respects LLAMA_LOG environment variable
static void llama_log_callback(ggml_log_level level, const char * text, void * /*user_data*/) {
    // A continuation belongs to the level of the line it continues
    const ggml_log_level effective = level == GGML_LOG_LEVEL_CONT ? g_log_prev_level : level;
    if (level != GGML_LOG_LEVEL_CONT) {
        g_log_prev_level = level;
    }
    if (g_log_capturing && effective == GGML_LOG_LEVEL_ERROR && g_log_captured.size() < 4096) {
        g_log_captured += text;
    }
    if (level >= g_min_log_level) {
        fprintf(stderr, "%s", text);
    }
}

// Chat session plus a stable copy of its rendered prompt for the C API
struct llama_wrapper_chat_session_t {
    explicit llama_wrapper_chat_session_t(common_chat_session s)
        : session(std::move(s)), prompt(session.prompt().str()) {}

    common_chat_session session;
    std::string prompt;

    // Generated pieces with their tokens, not yet fed to the parser, which
    // matches some markup (e.g. Gemma 4's channel tokens) by token, as the
    // server's slot.generated. Generation appends while Go feeds from
    // another thread when streaming.
    std::mutex generated_mutex;
    common_chat_input generated;
};

// Apply a chat session's sampling settings (generation prompt, grammar and
// the tokens it preserves) and its thinking tags, so the sampler starts in
// the right reasoning state and can enforce the thinking budget.
static void apply_chat_session_sampling(common_params_sampling & sampling, const llama_model * model,
                                        void * chat_session, int reasoning_budget) {
    if (!chat_session) return;
    const auto * session = &static_cast<const llama_wrapper_chat_session_t*>(chat_session)->session;

    session->apply_sampling(sampling);

    if (reasoning_budget < 0 || session->thinking_start_tag().empty() || session->thinking_end_tags().empty()) {
        return;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    sampling.reasoning_budget_tokens = reasoning_budget;
    sampling.reasoning_budget_start = common_tokenize(vocab, session->thinking_start_tag(), false, true);
    sampling.reasoning_budget_end.clear();
    for (const auto & tag : session->thinking_end_tags()) {
        sampling.reasoning_budget_end.push_back(common_tokenize(vocab, tag, false, true));
    }
    sampling.reasoning_budget_forced = sampling.reasoning_budget_end.front();
}

// Decode a batch in n_batch chunks, returning llama_process's result
static int32_t decode_batch(llama_context * ctx, common_batch & batch) {
    const int32_t n_batch = (int32_t)llama_n_batch(ctx);
    for (int32_t off = 0; off < batch.size(); off += n_batch) {
        const int32_t n = std::min(n_batch, batch.size() - off);
        const int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get_sub_batch(off, n));
        if (ret != 0) {
            return ret;
        }
    }
    return 0;
}

extern "C" {

// Initialise logging based on LLAMA_LOG environment variable
// Supported values: none, debug, info (default), warn, error
void llama_wrapper_init_logging() {
    const char* log_level = std::getenv("LLAMA_LOG");
    if (log_level != nullptr) {
        std::string level_str(log_level);
        if (level_str == "none") {
            g_min_log_level = GGML_LOG_LEVEL_NONE;
        } else if (level_str == "debug") {
            g_min_log_level = GGML_LOG_LEVEL_DEBUG;
        } else if (level_str == "info") {
            g_min_log_level = GGML_LOG_LEVEL_INFO;
        } else if (level_str == "warn") {
            g_min_log_level = GGML_LOG_LEVEL_WARN;
        } else if (level_str == "error") {
            g_min_log_level = GGML_LOG_LEVEL_ERROR;
        }
    }
    llama_log_set(llama_log_callback, nullptr);
    mtmd_helper_log_set(llama_log_callback, nullptr);
}

// Forward declarations of Go callback functions
extern bool goTokenCallback(uintptr_t handle, const char* token);
extern bool goProgressCallback(float progress, void* user_data);

// Separate wrappers for model and context
struct llama_wrapper_model_t {
    llama_model* model;
    int n_gpu_layers;  // Number of GPU layers requested (for stats reporting)
    bool has_mtp_head = false;  // The file holds a built-in MTP head
    bool mtp_loaded = false;    // ...and it was loaded alongside the weights
    // Multimodal projector, if loaded, and its media marker: llama-server's,
    // random for each process, so text from users can't place media
    mtmd_context* mtmd = nullptr;
    std::string media_marker;
    // Typed decisions, through llama-server's decision code
    server_decision_context decision;
    std::string decision_type;  // "<arch>.decision.type", empty if not a decision model
};

// Whether a model file holds MTP head tensors. A file can declare a head and
// ship without it, so check the tensor names, across every split. Only the
// headers are read.
static bool file_has_mtp_head(const char * path) {
    const gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    int n_split = 1;
    auto scan = [&](const char * file, bool first) {
        gguf_context * gguf = gguf_init_from_file(file, gparams);
        if (!gguf) {
            return false;
        }
        if (first) {
            const int64_t key = gguf_find_key(gguf, "split.count");
            n_split = key >= 0 ? gguf_get_val_u16(gguf, key) : 1;
        }
        bool found = false;
        for (int64_t i = 0; i < gguf_get_n_tensors(gguf) && !found; i++) {
            found = strstr(gguf_get_tensor_name(gguf, i), ".nextn.") != nullptr;
        }
        gguf_free(gguf);
        return found;
    };

    if (scan(path, true)) {
        return true;
    }
    char prefix[4096];
    if (n_split <= 1 || llama_split_prefix(prefix, sizeof(prefix), path, 0, n_split) == 0) {
        return false;
    }
    for (int i = 1; i < n_split; i++) {
        char split_path[4096];
        llama_split_path(split_path, sizeof(split_path), prefix, i, n_split);
        if (scan(split_path, false)) {
            return true;
        }
    }
    return false;
}

// A prompt as the model sees it, as in llama-server's server_tokens: text
// tokens, with each media chunk taking one LLAMA_TOKEN_NULL entry per token.
// Media chunks can take a different number of positions than tokens (M-RoPE),
// so positions are counted separately from indices.
struct prompt_input {
    llama_tokens tokens;
    std::map<size_t, std::shared_ptr<mtmd_input_chunk>> media;  // first index -> chunk

    size_t size() const { return tokens.size(); }
    bool has_media() const { return !media.empty(); }
    void clear() { tokens.clear(); media.clear(); }

    // Append a chunk from mtmd_tokenize
    void add_chunk(const mtmd_input_chunk * chunk) {
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * text = mtmd_input_chunk_get_tokens_text(chunk, &n);
            tokens.insert(tokens.end(), text, text + n);
            return;
        }
        media[tokens.size()] = std::shared_ptr<mtmd_input_chunk>(mtmd_input_chunk_copy(chunk), mtmd_input_chunk_free);
        tokens.resize(tokens.size() + mtmd_input_chunk_get_n_tokens(chunk), LLAMA_TOKEN_NULL);
    }

    // The media chunk covering index i and where it starts, or nullptr
    const mtmd_input_chunk * chunk_at(size_t i, size_t & start) const {
        auto it = media.upper_bound(i);
        if (it == media.begin()) {
            return nullptr;
        }
        --it;
        if (i >= it->first + mtmd_input_chunk_get_n_tokens(it->second.get())) {
            return nullptr;
        }
        start = it->first;
        return it->second.get();
    }

    // The first n entries, which must end on a chunk boundary
    prompt_input head(size_t n) const {
        prompt_input out;
        out.tokens.assign(tokens.begin(), tokens.begin() + n);
        for (const auto & [start, chunk] : media) {
            if (start < n) {
                out.media[start] = chunk;
            }
        }
        return out;
    }

    // Index i, moved back to the start of the media chunk it falls inside
    size_t boundary(size_t i) const {
        size_t start = 0;
        return chunk_at(i, start) ? start : i;
    }

    // Position of index i, which must be on a chunk boundary
    llama_pos pos_at(size_t i) const {
        llama_pos pos = (llama_pos)i;
        for (const auto & [start, chunk] : media) {
            if (start >= i) {
                break;
            }
            pos += mtmd_input_chunk_get_n_pos(chunk.get()) - (llama_pos)mtmd_input_chunk_get_n_tokens(chunk.get());
        }
        return pos;
    }

    // Length of the prefix shared with another prompt, matching media chunks
    // by id (a hash of the media's bytes) as the server does
    size_t common_prefix(const prompt_input & other) const {
        const size_t n = std::min(size(), other.size());
        for (size_t i = 0; i < n; i++) {
            if (tokens[i] == LLAMA_TOKEN_NULL && other.tokens[i] == LLAMA_TOKEN_NULL) {
                size_t start_a = 0, start_b = 0;
                const mtmd_input_chunk * a = chunk_at(i, start_a);
                const mtmd_input_chunk * b = other.chunk_at(i, start_b);
                if (!a || !b || start_a != i || start_b != i ||
                    std::string(mtmd_input_chunk_get_id(a)) != mtmd_input_chunk_get_id(b) ||
                    mtmd_input_chunk_get_n_tokens(a) != mtmd_input_chunk_get_n_tokens(b)) {
                    return i;
                }
                i += mtmd_input_chunk_get_n_tokens(a) - 1;
                continue;
            }
            if (tokens[i] != other.tokens[i]) {
                return i;
            }
        }
        return n;
    }
};

struct llama_wrapper_context_t {
    llama_context* ctx;
    llama_model* model;  // Reference to parent model
    prompt_input cached;  // Prompt currently held in memory for sequence 0
    mtmd_context* mtmd = nullptr;  // The model's multimodal projector, if loaded
    const server_decision_context* decision = nullptr;  // The model's decision context
    uint32_t n_spans_max = 0;  // Most questions and options one joint decision prompt can hold
    // Recurrent, hybrid and sliding-window memory can't be trimmed to an
    // arbitrary position, so reuse restores a checkpoint saved before the last
    // prompt token instead
    bool needs_checkpoint = false;
    common_prompt_checkpoint checkpoint;
    // How the memory can be trimmed, from the probe at creation
    common_context_seq_rm_type rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_PART;
    // State before the current speculative step, for rolling back rejected
    // drafted tokens on the same kinds of memory
    common_prompt_checkpoint step_checkpoint;

    // Speculative decoding: a draft context owned by this one, kept in step
    // with it through the speculative module
    llama_wrapper_context_t* draft = nullptr;
    common_speculative* spec = nullptr;
    int n_draft = 0;
};

void llama_wrapper_context_free(void* ctx);

const char* llama_wrapper_last_error() {
    return g_last_error.c_str();
}

void llama_wrapper_clear_last_error() {
    g_last_error.clear();
}

void llama_wrapper_free_result(char* result) {
    if (result) {
        free(result);
    }
}

// Static no-op callback for silent loading
static bool silent_progress_callback(float progress, void* user_data) {
    (void)progress;
    (void)user_data;
    return true;  // Continue loading
}

// Convert our params to llama.cpp model params
static struct llama_model_params convert_model_params(llama_wrapper_model_params params) {
    struct llama_model_params model_params = llama_model_default_params();

    // Only set n_gpu_layers if not -1 (which means "use default/all layers")
    // llama.cpp default is 999 which effectively means all layers
    if (params.n_gpu_layers != -1) {
        model_params.n_gpu_layers = params.n_gpu_layers;
    }

    model_params.main_gpu = params.main_gpu ? atoi(params.main_gpu) : 0;
    // b10675 replaced the use_mmap/use_mlock booleans with a single load_mode enum
    if (params.mmap) {
        model_params.load_mode = params.mlock ? LLAMA_LOAD_MODE_MMAP_MLOCK : LLAMA_LOAD_MODE_MMAP;
    } else {
        model_params.load_mode = params.mlock ? LLAMA_LOAD_MODE_MLOCK : LLAMA_LOAD_MODE_NONE;
    }
    model_params.no_host = false;  // Use host buffers (b6709 added field)
    model_params.load_mtp = params.load_mtp;

    // Configure progress callback
    if (params.disable_progress_callback) {
        model_params.progress_callback = silent_progress_callback;
        model_params.progress_callback_user_data = nullptr;
    } else if (params.progress_callback) {
        model_params.progress_callback = params.progress_callback;
        model_params.progress_callback_user_data = params.progress_callback_user_data;
    }
    // Otherwise NULL → llama.cpp installs default dot printer

    return model_params;
}

// Convert our params to llama.cpp context params
static struct llama_context_params convert_context_params(llama_wrapper_model_params params) {
    struct llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = params.n_ctx > 0 ? params.n_ctx : 2048;
    ctx_params.n_batch = params.n_batch > 0 ? params.n_batch : 512;
    // n_ubatch: 0 means match n_batch. Encoder-only models (nomic, BERT) require
    // n_ubatch >= longest sequence length, since the whole input must fit in one
    // forward pass.
    ctx_params.n_ubatch = params.n_ubatch > 0 ? params.n_ubatch : ctx_params.n_batch;
    ctx_params.n_threads = params.n_threads > 0 ? params.n_threads : 4;
    ctx_params.n_threads_batch = params.n_threads_batch > 0 ? params.n_threads_batch : ctx_params.n_threads;
    ctx_params.n_seq_max = params.n_parallel > 0 ? params.n_parallel : 1;
    ctx_params.embeddings = params.embeddings;
    ctx_params.swa_full = params.swa_full;

    // Set KV cache quantization type
    if (params.kv_cache_type != nullptr) {
        std::string cache_type(params.kv_cache_type);
        if (cache_type == "f16") {
            ctx_params.type_k = GGML_TYPE_F16;
            ctx_params.type_v = GGML_TYPE_F16;
        } else if (cache_type == "q8_0") {
            ctx_params.type_k = GGML_TYPE_Q8_0;
            ctx_params.type_v = GGML_TYPE_Q8_0;
        } else if (cache_type == "q4_0") {
            ctx_params.type_k = GGML_TYPE_Q4_0;
            ctx_params.type_v = GGML_TYPE_Q4_0;
        }
        // If unrecognized, leave as default (f16)
    }

    // Set Flash Attention mode
    if (params.flash_attn != nullptr) {
        std::string fa_mode(params.flash_attn);
        if (fa_mode == "enabled") {
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        } else if (fa_mode == "disabled") {
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        } else if (fa_mode == "auto") {
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        }
        // If unrecognized, leave as default (auto)
    }

    // RoPE/YaRN overrides, validated on the Go side
    const unsigned int ro = params.rope_overrides;
    if (params.rope_scaling_type != nullptr) {
        std::string scaling(params.rope_scaling_type);
        if (scaling == "none") {
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_NONE;
        } else if (scaling == "linear") {
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
        } else if (scaling == "yarn") {
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_YARN;
        } else if (scaling == "longrope") {
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LONGROPE;
        }
    }
    if (ro & LLAMA_WRAPPER_ROPE_FREQ_BASE)   ctx_params.rope_freq_base   = params.rope_freq_base;
    if (ro & LLAMA_WRAPPER_ROPE_FREQ_SCALE)  ctx_params.rope_freq_scale  = params.rope_freq_scale;
    if (ro & LLAMA_WRAPPER_YARN_EXT_FACTOR)  ctx_params.yarn_ext_factor  = params.yarn_ext_factor;
    if (ro & LLAMA_WRAPPER_YARN_ATTN_FACTOR) ctx_params.yarn_attn_factor = params.yarn_attn_factor;
    if (ro & LLAMA_WRAPPER_YARN_BETA_FAST)   ctx_params.yarn_beta_fast   = params.yarn_beta_fast;
    if (ro & LLAMA_WRAPPER_YARN_BETA_SLOW)   ctx_params.yarn_beta_slow   = params.yarn_beta_slow;
    if (ro & LLAMA_WRAPPER_YARN_ORIG_CTX)    ctx_params.yarn_orig_ctx    = params.yarn_orig_ctx;

    return ctx_params;
}

void* llama_wrapper_model_load(const char* model_path, llama_wrapper_model_params params) {
    if (!model_path) {
        g_last_error = "Model path cannot be null";
        return nullptr;
    }

    log_capture capture;
    try {
        // Initialize llama backend
        llama_backend_init();

        // Load model (weights only)
        auto model_params = convert_model_params(params);

        // Proportions per device, separated by ',' or '/' as in llama.cpp's --tensor-split.
        // The model copies the array, so it only needs to outlive the load
        std::vector<float> tensor_split(llama_max_devices(), 0.0f);
        if (params.tensor_split && params.tensor_split[0] != '\0') {
            const std::string split = params.tensor_split;
            size_t n = 0;
            for (size_t start = 0; start <= split.size();) {
                size_t end = split.find_first_of(",/", start);
                if (end == std::string::npos) end = split.size();
                const std::string part = split.substr(start, end - start);
                if (n >= tensor_split.size()) {
                    g_last_error = "Tensor split names more than " + std::to_string(tensor_split.size()) + " devices";
                    return nullptr;
                }
                size_t used = 0;
                float value = -1.0f;
                try {
                    value = std::stof(part, &used);
                } catch (const std::exception&) {
                }
                if (part.empty() || used != part.size() || !(value >= 0.0f)) {
                    g_last_error = "Invalid tensor split \"" + split + "\": each part must be a non-negative number";
                    return nullptr;
                }
                tensor_split[n++] = value;
                start = end + 1;
            }
            model_params.tensor_split = tensor_split.data();
        }

        // Tensor overrides, ending with the empty entry llama.cpp expects. The loader only
        // reads them while loading, so they need not outlive this call
        std::vector<llama_model_tensor_buft_override> tensor_overrides;
        if (params.n_tensor_overrides > 0) {
            for (int i = 0; i < params.n_tensor_overrides; i++) {
                const char* pattern = params.tensor_override_patterns[i];
                const char* name = params.tensor_override_devices[i];
                try {
                    std::regex check(pattern);
                } catch (const std::regex_error& e) {
                    g_last_error = "Invalid tensor override pattern \"" + std::string(pattern) + "\": " + e.what();
                    return nullptr;
                }
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
                ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : nullptr;
                if (!buft) {
                    std::string available;
                    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
                        ggml_backend_dev_t candidate = ggml_backend_dev_get(d);
                        if (ggml_backend_dev_buffer_type(candidate)) {
                            available += (available.empty() ? "" : ", ") + std::string(ggml_backend_dev_name(candidate));
                        }
                    }
                    g_last_error = "Unknown tensor override device \"" + std::string(name) + "\" (available: " + available + ")";
                    return nullptr;
                }
                tensor_overrides.push_back({pattern, buft});
            }
            tensor_overrides.push_back({nullptr, nullptr});
            model_params.tensor_buft_overrides = tensor_overrides.data();
        }

        llama_model* model = llama_model_load_from_file(model_path, model_params);
        if (!model) {
            g_last_error = capture.explain("Failed to load model from: " + std::string(model_path));
            return nullptr;
        }

        // Create wrapper (model only, no context)
        auto wrapper = new llama_wrapper_model_t();
        wrapper->model = model;
        // Store n_gpu_layers for stats reporting
        // If -1 was passed (meaning "use default"), llama.cpp uses 999 layers
        wrapper->n_gpu_layers = (params.n_gpu_layers == -1) ? 999 : params.n_gpu_layers;
        wrapper->has_mtp_head = llama_model_n_layer_nextn(model) > 0 && file_has_mtp_head(model_path);
        wrapper->mtp_loaded = params.load_mtp && wrapper->has_mtp_head;

        try {
            wrapper->decision.init(model);
        } catch (const std::exception& e) {
            llama_model_free(model);
            delete wrapper;
            g_last_error = "Unsupported decision model: " + std::string(e.what());
            return nullptr;
        }
        if (wrapper->decision.type != COMMON_DECISION_TYPE_NONE) {
            char arch[128] = {0};
            char type[128] = {0};
            llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
            llama_model_meta_val_str(model, (std::string(arch) + ".decision.type").c_str(), type, sizeof(type));
            wrapper->decision_type = type;
        }

        if (params.mmproj && params.mmproj[0] != '\0') {
            // the decision code places media with the server's marker too
            wrapper->media_marker = get_media_marker();

            mtmd_context_params mparams = mtmd_context_params_default();
            mparams.use_gpu = params.n_gpu_layers != 0;
            mparams.print_timings = false;
            mparams.media_marker = wrapper->media_marker.c_str();
            if (params.image_min_tokens > 0) {
                mparams.image_min_tokens = params.image_min_tokens;
            }
            if (params.image_max_tokens > 0) {
                mparams.image_max_tokens = params.image_max_tokens;
            }
            wrapper->mtmd = mtmd_init_from_file(params.mmproj, model, mparams);
            if (!wrapper->mtmd) {
                llama_model_free(model);
                delete wrapper;
                g_last_error = capture.explain("Failed to load multimodal projector from: " + std::string(params.mmproj));
                return nullptr;
            }
        }

        return wrapper;
    } catch (const std::exception& e) {
        g_last_error = "Exception loading model: " + std::string(e.what());
        return nullptr;
    }
}

void llama_wrapper_model_free(void* model) {
    if (!model) return;

    auto wrapper = static_cast<llama_wrapper_model_t*>(model);
    if (wrapper->mtmd) {
        mtmd_free(wrapper->mtmd);
        wrapper->mtmd = nullptr;
    }
    if (wrapper->model) {
        llama_model_free(wrapper->model);
        wrapper->model = nullptr;  // Prevent double-free
    }
    delete wrapper;
}

// Create a context on a model and probe how its memory can be trimmed. The
// probe decodes two tokens, so do it once here. A window-sized SWA cache drops
// positions as it goes, so it needs checkpoints too. A batch too small to
// probe gets checkpoints, which fall back to a full clear on any memory type.
// Embedding contexts never reuse memory.
static llama_wrapper_context_t* create_context(llama_model* model, const llama_context_params& ctx_params,
                                               bool reuses_memory = false) {
    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        return nullptr;
    }

    auto ctx_wrapper = new llama_wrapper_context_t();
    ctx_wrapper->ctx = ctx;
    ctx_wrapper->model = model;

    const bool probe = !ctx_params.embeddings || reuses_memory;
    if (probe && llama_n_batch(ctx) < 2) {
        ctx_wrapper->rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
        ctx_wrapper->needs_checkpoint = true;
    } else if (probe) {
        ctx_wrapper->rm_type = common_context_can_seq_rm(ctx);
        ctx_wrapper->needs_checkpoint = ctx_wrapper->rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_PART ||
                                        (llama_model_n_swa(model) > 0 && !ctx_params.swa_full);
    }
    return ctx_wrapper;
}

void* llama_wrapper_context_create(void* model, llama_wrapper_model_params params) {
    if (!model) {
        g_last_error = "Model cannot be null";
        return nullptr;
    }

    llama_wrapper_context_t* ctx_wrapper = nullptr;
    log_capture capture;
    try {
        auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);
        auto ctx_params = convert_context_params(params);

        const bool speculate = params.draft_model || params.mtp;
        if (speculate && (params.embeddings || ctx_params.n_seq_max != 1)) {
            g_last_error = "Speculative decoding needs a single-sequence generation context";
            return nullptr;
        }
        // With a draft model, MTP runs that model as a separate head, as for
        // Gemma 4; without one, it runs the head built into this model
        if (params.mtp && !params.draft_model && !model_wrapper->mtp_loaded) {
            g_last_error = model_wrapper->has_mtp_head
                ? "Load the model with its MTP head to speculate with it"
                : "Model has no MTP head";
            return nullptr;
        }

        // The whole verification batch is decoded at once, so the draft must
        // fit in a batch alongside the token before it
        int n_draft = 0;
        if (speculate) {
            n_draft = std::min(params.n_draft > 0 ? params.n_draft : 3, (int)ctx_params.n_batch - 1);
            if (n_draft < 1) {
                g_last_error = "Batch size is too small for speculative decoding";
                return nullptr;
            }
        }

        // As in common, an MTP target keeps a recurrent-state snapshot per
        // drafted token, so rejected tokens can be trimmed without a checkpoint
        if (params.mtp) {
            ctx_params.n_rs_seq = n_draft;
        }

        // As in common, decision models that score from the embeddings output
        // need it enabled, unpooled except where the GGUF pools class scores
        const common_decision_type decision_type = model_wrapper->decision.type;
        if (decision_type == COMMON_DECISION_TYPE_LAYA || decision_type == COMMON_DECISION_TYPE_KEV ||
            decision_type == COMMON_DECISION_TYPE_CLEF || decision_type == COMMON_DECISION_TYPE_CLEF_OMNI ||
            decision_type == COMMON_DECISION_TYPE_LFM2_D1_OMNI ||
            decision_type == COMMON_DECISION_TYPE_VLLM_DECISION2 || decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV) {
            ctx_params.embeddings = true;
            ctx_params.pooling_type = decision_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV
                ? LLAMA_POOLING_TYPE_UNSPECIFIED : LLAMA_POOLING_TYPE_NONE;
            ctx_params.n_outputs_max = ctx_params.n_batch;
            ctx_params.n_outputs_max_per_seq = 1;
        }
        // embeddings need the whole batch in one micro-batch
        if (ctx_params.embeddings && ctx_params.n_batch > ctx_params.n_ubatch) {
            ctx_params.n_batch = ctx_params.n_ubatch;
        }

        ctx_wrapper = create_context(model_wrapper->model, ctx_params, decision_type != COMMON_DECISION_TYPE_NONE);
        if (!ctx_wrapper) {
            g_last_error = capture.explain("Failed to create context");
            return nullptr;
        }
        ctx_wrapper->mtmd = model_wrapper->mtmd;
        ctx_wrapper->decision = &model_wrapper->decision;
        ctx_wrapper->n_spans_max = llama_n_spans_max(ctx_wrapper->ctx);

        if (speculate) {
            ctx_wrapper->n_draft = std::min(n_draft, (int)llama_n_batch(ctx_wrapper->ctx) - 1);

            // The draft context follows the target's settings, as in common,
            // and is linked to the target for drafters that read its memory.
            // A built-in MTP head runs on the target's own weights.
            auto draft_params = ctx_params;
            draft_params.n_ctx = llama_n_ctx(ctx_wrapper->ctx);
            draft_params.n_rs_seq = 0;
            draft_params.ctx_other = ctx_wrapper->ctx;
            if (params.mtp) {
                draft_params.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
            }
            llama_model* draft_model = params.draft_model
                ? static_cast<llama_wrapper_model_t*>(params.draft_model)->model
                : model_wrapper->model;
            ctx_wrapper->draft = create_context(draft_model, draft_params);
            if (!ctx_wrapper->draft) {
                throw std::runtime_error("failed to create draft context");
            }

            common_params_speculative spec_params;
            spec_params.types         = { params.mtp ? COMMON_SPECULATIVE_TYPE_DRAFT_MTP : COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE };
            spec_params.draft.n_max   = ctx_wrapper->n_draft;
            if (params.n_spec_synth_rates > 0) {
                spec_params.synth_rates.assign(params.spec_synth_rates, params.spec_synth_rates + params.n_spec_synth_rates);
            }
            spec_params.draft.ctx_tgt = ctx_wrapper->ctx;
            spec_params.draft.ctx_dft = ctx_wrapper->draft->ctx;
            ctx_wrapper->spec = common_speculative_init(spec_params, 1);
            if (!ctx_wrapper->spec) {
                throw std::runtime_error("failed to initialise speculative decoding");
            }
        }

        return ctx_wrapper;
    } catch (const std::exception& e) {
        llama_wrapper_context_free(ctx_wrapper);
        g_last_error = "Exception creating context: " + std::string(e.what());
        return nullptr;
    }
}

void llama_wrapper_context_free(void* ctx) {
    if (!ctx) return;

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    if (wrapper->spec) {
        common_speculative_free(wrapper->spec);
        wrapper->spec = nullptr;
    }
    llama_wrapper_context_free(wrapper->draft);
    wrapper->draft = nullptr;
    if (wrapper->ctx) {
        llama_free(wrapper->ctx);
        wrapper->ctx = nullptr;  // Prevent double-free
    }
    delete wrapper;
}

int llama_wrapper_get_model_context_length(void* model) {
    if (!model) {
        return 32768;  // Fallback if model is null
    }

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);

    // Query model's native context length from GGUF metadata
    int n_ctx_train = llama_model_n_ctx_train(model_wrapper->model);

    // Return model's training context, or reasonable fallback
    return (n_ctx_train > 0) ? n_ctx_train : 32768;
}

// Get the width of the model's output embeddings
int llama_wrapper_model_n_embd_out(void* model) {
    if (!model) {
        return -1;  // Error if model is null
    }

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);
    return llama_model_n_embd_out(model_wrapper->model);
}

int llama_wrapper_dry_max_seq_breakers(void) {
    return LLAMA_DRY_MAX_SEQ_BREAKERS;
}

bool llama_wrapper_model_supports_vision(void* model) {
    auto wrapper = static_cast<llama_wrapper_model_t*>(model);
    return wrapper && wrapper->mtmd && mtmd_support_vision(wrapper->mtmd);
}

bool llama_wrapper_model_supports_audio(void* model) {
    auto wrapper = static_cast<llama_wrapper_model_t*>(model);
    return wrapper && wrapper->mtmd && mtmd_support_audio(wrapper->mtmd);
}

const char* llama_wrapper_model_media_marker(void* model) {
    auto wrapper = static_cast<llama_wrapper_model_t*>(model);
    return wrapper && wrapper->mtmd ? wrapper->media_marker.c_str() : nullptr;
}

bool llama_wrapper_model_has_mtp_head(void* model) {
    return model && static_cast<llama_wrapper_model_t*>(model)->has_mtp_head;
}

// Build sampling parameters for a generation request
static common_params_sampling make_sampling_params(const llama_wrapper_generate_params & params, const llama_model * model) {
    common_params_sampling sampling_params;
    // Basic sampling
    sampling_params.seed = params.seed;
    sampling_params.temp = params.temperature;
    sampling_params.top_k = params.top_k;
    sampling_params.top_p = params.top_p;
    sampling_params.min_p = params.min_p;
    sampling_params.typ_p = params.typ_p;
    sampling_params.top_n_sigma = params.top_n_sigma;
    sampling_params.min_keep = params.min_keep;

    // Repetition penalties
    sampling_params.penalty_last_n = params.penalty_last_n;
    sampling_params.penalty_repeat = params.penalty_repeat;
    sampling_params.penalty_freq = params.penalty_freq;
    sampling_params.penalty_present = params.penalty_present;

    // DRY sampling
    sampling_params.dry_multiplier = params.dry_multiplier;
    sampling_params.dry_base = params.dry_base;
    sampling_params.dry_allowed_length = params.dry_allowed_length;
    sampling_params.dry_penalty_last_n = params.dry_penalty_last_n;
    sampling_params.dry_sequence_breakers.clear();
    for (int i = 0; i < params.dry_sequence_breakers_count; i++) {
        sampling_params.dry_sequence_breakers.push_back(std::string(params.dry_sequence_breakers[i]));
    }

    // Dynamic temperature
    sampling_params.dynatemp_range = params.dynatemp_range;
    sampling_params.dynatemp_exponent = params.dynatemp_exponent;

    // XTC sampling
    sampling_params.xtc_probability = params.xtc_probability;
    sampling_params.xtc_threshold = params.xtc_threshold;

    // Mirostat sampling
    sampling_params.mirostat = params.mirostat;
    sampling_params.mirostat_tau = params.mirostat_tau;
    sampling_params.mirostat_eta = params.mirostat_eta;

    // Other parameters
    sampling_params.n_prev = params.n_prev;
    sampling_params.n_probs = params.n_probs;
    // As in common, ignoring EOS means never sampling an end-of-generation
    // token, which needs a vocab with an EOS token to ignore
    const llama_vocab * vocab = llama_model_get_vocab(model);
    sampling_params.ignore_eos = params.ignore_eos && llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL;
    if (sampling_params.ignore_eos) {
        for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
            if (llama_vocab_is_eog(vocab, i)) {
                sampling_params.logit_bias.push_back({i, -INFINITY});
            }
        }
    }

    apply_chat_session_sampling(sampling_params, model, params.chat_session, params.reasoning_budget);
    return sampling_params;
}

// Decodes one batch of at most n_batch entries into a context
using decode_fn = std::function<bool(common_batch &)>;

// Decode prompt entries [from, to): text in n_batch chunks with explicit
// positions through decode_text, media chunks through mtmd, which encodes them
// and decodes their embeddings. Sets g_last_error on failure.
static bool decode_prompt_range(llama_wrapper_context_t * w, const prompt_input & prompt, int from, int to,
                                bool output_last, const decode_fn & decode_text) {
    const int n_batch = (int)llama_n_batch(w->ctx);
    int i = from;
    while (i < to) {
        size_t start = 0;
        if (const mtmd_input_chunk * chunk = prompt.chunk_at(i, start)) {
            const int end = i + (int)mtmd_input_chunk_get_n_tokens(chunk);
            // a model with non-causal attention on media needs the
            // whole chunk in one micro-batch
            if (mtmd_decode_use_non_causal(w->mtmd, chunk) &&
                (int)mtmd_input_chunk_get_n_tokens(chunk) > (int)llama_n_ubatch(w->ctx)) {
                g_last_error = "Media needs " + std::to_string(mtmd_input_chunk_get_n_tokens(chunk)) +
                               " tokens in one micro-batch, more than the context's " +
                               std::to_string(llama_n_ubatch(w->ctx)) + "; increase WithUBatch";
                return false;
            }
            llama_pos new_pos = 0;
            if (mtmd_helper_eval_chunk_single(w->mtmd, w->ctx, chunk, prompt.pos_at(i), 0, n_batch,
                                              output_last && end >= to, &new_pos) != 0) {
                g_last_error = "Failed to decode media";
                return false;
            }
            i = end;
            continue;
        }
        auto next = prompt.media.lower_bound(i);
        const int run_end = next == prompt.media.end() ? to : std::min(to, (int)next->first);
        const llama_pos pos0 = prompt.pos_at(i);
        for (int run = i; run < run_end; run += n_batch) {
            const int end = std::min(run_end, run + n_batch);
            common_batch batch(w->ctx);
            for (int k = run; k < end; k++) {
                batch.add(prompt.tokens[k], pos0 + (k - i), 0, output_last && k == to - 1);
            }
            if (!decode_text(batch)) {
                g_last_error = "Failed to decode prompt";
                return false;
            }
        }
        i = run_end;
    }
    return true;
}

// Verify drafted tokens with synthetic acceptance, as the server does for
// benchmarking: each drafted token is accepted at random with its rate
// instead of by matching the target. With rates of 0 every drafted token is
// rejected and the target's own token kept, so output stays valid while
// every step rolls back.
static llama_tokens sample_and_accept_synth(common_sampler * smpl, llama_context * ctx, const llama_tokens & draft,
                                            const std::vector<double> & synth_probs, std::mt19937 & rng) {
    llama_tokens result;
    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, (int)i);
        // a drafted end-of-generation token would end generation early
        if (dist(rng) < synth_probs[i] && !llama_vocab_is_eog(vocab, draft[i])) {
            // synthetic draft tokens don't advance grammar or reasoning state
            common_sampler_accept(smpl, draft[i], false);
            result.push_back(draft[i]);
            continue;
        }
        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }
    const llama_token id = common_sampler_sample(smpl, ctx, (int)draft.size());
    common_sampler_accept(smpl, id, true);
    result.push_back(id);
    return result;
}


// Restore a context's memory to resume a prompt after at most limit entries,
// leaving the last entry to decode so its logits are fresh unless keep_last
// is false, and never resuming inside a media chunk. Memory that can't be
// trimmed resumes from a checkpoint, or from the start. Returns the index
// decoding resumes from, or -1 with g_last_error set.
static int restore_prompt(llama_wrapper_context_t * w, const prompt_input & prompt, int limit, bool keep_last = true) {
    // Memory no longer matches the cached prompt until the new one is decoded
    w->cached.clear();

    const int n_tokens = (int)prompt.size();
    llama_memory_t mem = llama_get_memory(w->ctx);
    int resume_from = (int)prompt.boundary(std::min(limit, keep_last ? n_tokens - 1 : n_tokens));
    if (w->needs_checkpoint) {
        const auto & ckpt = w->checkpoint;
        if (!ckpt.empty() && ckpt.n_tokens <= resume_from &&
            ckpt.load_tgt(w->ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) &&
            llama_memory_seq_rm(mem, 0, ckpt.pos_max + 1, -1)) {
            resume_from = (int)ckpt.n_tokens;
            if (w->spec) {
                common_speculative_set_state(w->spec, 0, ckpt.data_spec);
            }
        } else {
            resume_from = 0;
        }
    }
    if (resume_from == 0) {
        w->checkpoint.clear();
        if (!llama_memory_seq_rm(mem, 0, -1, -1)) {
            g_last_error = "Failed to clear memory";
            return -1;
        }
    } else if (!w->needs_checkpoint && !llama_memory_seq_rm(mem, 0, prompt.pos_at(resume_from), -1)) {
        g_last_error = "Failed to trim memory to the cached prefix";
        return -1;
    }
    return resume_from;
}

// Save the prompt checkpoint before the last prompt token, for memory that
// can't be trimmed back to it. A prompt ending in media has no such point.
static void save_prompt_checkpoint(llama_wrapper_context_t * w, const prompt_input & prompt) {
    const int n_tokens = (int)prompt.size();
    if (!w->needs_checkpoint || n_tokens < 2 || prompt.tokens.back() == LLAMA_TOKEN_NULL ||
        (!w->checkpoint.empty() && w->checkpoint.n_tokens == n_tokens - 1)) {
        return;
    }
    llama_memory_t mem = llama_get_memory(w->ctx);
    w->checkpoint.update_pos(n_tokens - 1, llama_memory_seq_pos_min(mem, 0), llama_memory_seq_pos_max(mem, 0));
    w->checkpoint.update_tgt(w->ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
    // The drafter's own state (e.g. an MTP head's boundary hidden row) goes
    // with the checkpoint, as in the server
    if (w->spec) {
        common_speculative_get_state(w->spec, 0, w->checkpoint.data_spec);
    }
}

// Whether rolling back n tokens after a speculative step needs the state
// saved before it, as in the server: memory that can only be cleared whole
// always does, and recurrent memory does beyond its snapshots
static bool step_needs_checkpoint(const llama_wrapper_context_t * w, size_t n) {
    return w->rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
           (w->rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n > llama_n_rs_seq(w->ctx));
}

// Save the state before a speculative step at n_past
static void save_step(llama_wrapper_context_t * w, llama_pos n_past) {
    llama_memory_t mem = llama_get_memory(w->ctx);
    w->step_checkpoint.update_pos(n_past, llama_memory_seq_pos_min(mem, 0), n_past - 1);
    w->step_checkpoint.update_tgt(w->ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
}

// Roll a context back after a speculative step at n_past so its memory ends
// with the kept tokens, by trimming, or by restoring the state saved before
// the step and decoding the kept tokens again
static bool roll_back_step(llama_wrapper_context_t * w, llama_pos n_past, const llama_tokens & keep,
                           bool from_checkpoint, const decode_fn & decode) {
    llama_memory_t mem = llama_get_memory(w->ctx);
    if (!from_checkpoint) {
        return llama_memory_seq_rm(mem, 0, n_past + (llama_pos)keep.size(), -1);
    }
    if (!w->step_checkpoint.load_tgt(w->ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
        !llama_memory_seq_rm(mem, 0, n_past, -1)) {
        return false;
    }
    if (keep.empty()) {
        return true;
    }
    common_batch batch(w->ctx);
    for (size_t i = 0; i < keep.size(); i++) {
        batch.add(keep[i], n_past + (llama_pos)i, 0, false);
    }
    return decode(batch);
}

// Generate from a prompt, reusing the first prefix_len entries of what the
// context's memory holds
static char* generate_prompt(llama_wrapper_context_t* wrapper, const prompt_input & prompt, int prefix_len,
                             llama_wrapper_generate_params params) {
    try {
        const std::vector<llama_token> & prompt_tokens = prompt.tokens;
        const int n_tokens = (int)prompt.size();

        if (prompt_tokens.empty()) {
            g_last_error = "Token array is empty";
            return nullptr;
        }
        if (prompt.has_media() && wrapper->spec) {
            g_last_error = "Speculative decoding doesn't support media input yet";
            return nullptr;
        }

        // Check context size with safety margin BEFORE manipulating KV cache
        int available_ctx = llama_n_ctx(wrapper->ctx);
        if (available_ctx <= 0) {
            g_last_error = "Invalid context size";
            return nullptr;
        }
        // Check if prompt fits with room for at least a few generated tokens
        int tokens_needed = (int)prompt_tokens.size() + params.max_tokens;
        if (tokens_needed > available_ctx) {
            char err_msg[256];
            snprintf(err_msg, sizeof(err_msg),
                    "Prompt too long for context size: need %d tokens (%d prompt + %d generation) but context is only %d tokens",
                    tokens_needed, (int)prompt_tokens.size(), params.max_tokens > 0 ? params.max_tokens : 128, available_ctx);
            g_last_error = err_msg;
            return nullptr;
        }
        if ((int)prompt_tokens.size() >= available_ctx - 1) {
            g_last_error = "Prompt too long for context size (need at least 1 token for generation)";
            return nullptr;
        }

        // Reject negative max_tokens (0 is allowed and means "use default")
        if (params.max_tokens < 0) {
            g_last_error = "Invalid max_tokens value (must be >= 0)";
            return nullptr;
        }
        const int n_predict = params.max_tokens > 0 ? params.max_tokens : 128;

        // With a drafter, every batch decoded into the target is passed on to
        // the speculative module straight after, as in the server: it decodes
        // the batch into the draft context, and an MTP head reads the target's
        // hidden states for it
        llama_wrapper_context_t * draft = wrapper->draft;
        common_speculative * spec = wrapper->spec;
        const decode_fn decode_dft = [&](common_batch & batch) {
            return common_speculative_process(spec, batch);
        };
        const decode_fn decode_tgt = [&](common_batch & batch) {
            return decode_batch(wrapper->ctx, batch) == 0;
        };
        const decode_fn decode_both = [&](common_batch & batch) {
            return decode_tgt(batch) && (!spec || decode_dft(batch));
        };

        // Both contexts resume the prompt from the same position, the furthest
        // one they can both restore
        const bool cache = params.enable_prefix_caching;
        int resume_from = restore_prompt(wrapper, prompt, prefix_len);
        while (draft && resume_from >= 0) {
            const int draft_limit = std::min(resume_from, cache ? (int)draft->cached.common_prefix(prompt) : 0);
            const int draft_from = restore_prompt(draft, prompt, draft_limit);
            if (draft_from < 0 || draft_from == resume_from) {
                resume_from = draft_from;
                break;
            }
            resume_from = restore_prompt(wrapper, prompt, draft_from);
        }
        if (resume_from < 0) {
            return nullptr;
        }

        auto decode_prompt = [&](int from, int to, bool output_last) {
            return decode_prompt_range(wrapper, prompt, from, to, output_last, decode_both);
        };

        // Decode up to the last prompt token, checkpoint there if the memory
        // can't be trimmed, then decode the last token for its logits. A
        // prompt ending in media decodes it whole, logits and all.
        bool prompt_ok;
        if (prompt_tokens.back() == LLAMA_TOKEN_NULL) {
            prompt_ok = decode_prompt(resume_from, n_tokens, true);
        } else {
            prompt_ok = decode_prompt(resume_from, n_tokens - 1, false);
            if (prompt_ok && cache) {
                save_prompt_checkpoint(wrapper, prompt);
                if (draft) {
                    save_prompt_checkpoint(draft, prompt);
                }
            }
            prompt_ok = prompt_ok && decode_prompt(n_tokens - 1, n_tokens, true);
        }
        if (!prompt_ok) {
            wrapper->checkpoint.clear();
            if (draft) {
                draft->checkpoint.clear();
            }
            return nullptr;
        }
        if (cache) {
            wrapper->cached = prompt;
            if (draft) {
                draft->cached = prompt;
            }
        }

        common_params_sampling sampling_params = make_sampling_params(params, wrapper->model);
        common_sampler_ptr sampler(common_sampler_init(wrapper->model, sampling_params));
        if (!sampler) {
            g_last_error = "Failed to initialise sampler";
            return nullptr;
        }
        // The penalties count the prompt as well as what's generated, as in
        // the server's init_sampler. Not generated, so the grammar and the
        // reasoning budget don't see it.
        for (const llama_token id : prompt.tokens) {
            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(sampler.get(), id, false);
            }
        }

        // Emit a sampled token, returning false once generation should stop
        const llama_vocab * vocab = llama_model_get_vocab(wrapper->model);
        std::string result;
        int n_gen = 0;
        auto emit = [&](llama_token id) {
            if (llama_vocab_is_eog(vocab, id)) {
                return false;
            }
            const std::string piece = common_token_to_piece(wrapper->ctx, id);
            if (params.chat_session) {
                // before the callback, which may feed the parser this piece
                auto * chat = static_cast<llama_wrapper_chat_session_t *>(params.chat_session);
                std::lock_guard<std::mutex> lock(chat->generated_mutex);
                chat->generated.append(piece, id);
            }
            if (params.callback_handle != 0 && !goTokenCallback(params.callback_handle, piece.c_str())) {
                return false;
            }
            result += piece;
            n_gen++;
            for (int j = 0; j < params.stop_words_count; j++) {
                if (result.find(params.stop_words[j]) != std::string::npos) {
                    return false;
                }
            }
            return n_gen < n_predict;
        };

        // id is the latest sampled token: emitted, but not yet decoded at n_past
        llama_tokens history(prompt_tokens);
        llama_pos n_past = prompt.pos_at(n_tokens);
        llama_token id = common_sampler_sample(sampler.get(), wrapper->ctx, -1);
        common_sampler_accept(sampler.get(), id, true);
        if (spec) {
            common_speculative_begin(spec, 0, history);
        }

        // Synthetic acceptance, if configured, seeded like the server's
        static const std::vector<double> no_synth;
        const std::vector<double> & synth_probs = spec ? common_speculative_get_synth_probs(spec) : no_synth;
        std::mt19937 synth_rng(common_sampler_get_seed(sampler.get()));

        // A draft context that can't be trimmed is restored to before each
        // step: after drafting, and after rejected drafted tokens
        const bool draft_ckpt = spec && step_needs_checkpoint(draft, wrapper->n_draft + 1);

        llama_tokens drafted;
        bool generating = emit(id);
        while (generating) {
            drafted.clear();
            if (spec) {
                if (draft_ckpt) {
                    save_step(draft, n_past);
                }
                auto & dp = common_speculative_get_draft_params(spec, 0);
                dp.drafting = true;
                dp.n_max = std::min(wrapper->n_draft, n_predict - n_gen);
                dp.pos0 = n_past;
                dp.id_last = id;
                dp.prompt = &history;
                dp.result = &drafted;
                dp.result_q = nullptr;
                common_speculative_draft(spec);

                // Return the draft context to before id; the verification
                // batch decodes id and the drafted tokens into it again
                if (!roll_back_step(draft, n_past, {}, draft_ckpt, decode_dft)) {
                    g_last_error = "Failed to roll back the draft context";
                    return nullptr;
                }
            }

            // Decode id, and any drafted tokens to verify them in one pass
            const bool target_ckpt = !drafted.empty() && step_needs_checkpoint(wrapper, drafted.size());
            if (target_ckpt) {
                save_step(wrapper, n_past);
            }
            common_batch batch(wrapper->ctx);
            batch.add(id, n_past, 0, true);
            for (size_t i = 0; i < drafted.size(); i++) {
                batch.add(drafted[i], n_past + 1 + (llama_pos)i, 0, true);
            }
            if (llama_process(wrapper->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                g_last_error = "Failed to decode generated tokens";
                return nullptr;
            }
            if (spec && !common_speculative_process(spec, batch)) {
                g_last_error = "Failed to decode generated tokens into the draft context";
                return nullptr;
            }

            // The target keeps the drafted tokens it agrees with, then samples
            // its own next token
            const llama_tokens accepted = synth_probs.empty()
                ? common_sampler_sample_and_accept_n(sampler.get(), wrapper->ctx, drafted)
                : sample_and_accept_synth(sampler.get(), wrapper->ctx, drafted, synth_probs, synth_rng);
            const size_t n_accepted = accepted.size() - 1;
            if (spec && !drafted.empty()) {
                common_speculative_accept(spec, 0, (uint16_t)n_accepted);
            }
            if (params.debug && !drafted.empty()) {
                fprintf(stderr, "DEBUG: accepted %zu/%zu drafted tokens at position %d\n",
                        n_accepted, drafted.size(), n_past);
            }

            llama_tokens keep{ id };
            keep.insert(keep.end(), accepted.begin(), accepted.begin() + n_accepted);
            if (n_accepted < drafted.size()) {
                if (!roll_back_step(wrapper, n_past, keep, target_ckpt, decode_tgt)) {
                    g_last_error = "Failed to roll back rejected drafted tokens";
                    return nullptr;
                }
                if (spec && !roll_back_step(draft, n_past, keep, draft_ckpt, decode_dft)) {
                    g_last_error = "Failed to roll back the draft context";
                    return nullptr;
                }
            }
            history.insert(history.end(), keep.begin(), keep.end());
            n_past += (llama_pos)keep.size();

            for (size_t i = 0; i < n_accepted && generating; i++) {
                generating = emit(accepted[i]);
            }
            id = accepted.back();
            if (generating) {
                generating = emit(id);
            }
        }

        // Return allocated string (caller must free)
        char* c_result = (char*)malloc(result.length() + 1);
        if (c_result) {
            memcpy(c_result, result.c_str(), result.length());
            c_result[result.length()] = '\0';
        } else {
            g_last_error = "Failed to allocate memory for result";
        }
        return c_result;

    } catch (const std::exception& e) {
        g_last_error = "Exception during generation: " + std::string(e.what());
        return nullptr;
    }
}

char* llama_wrapper_generate_with_tokens(void* ctx, const int* tokens, int n_tokens, int prefix_len, llama_wrapper_generate_params params) {
    if (!ctx || !tokens) {
        g_last_error = "Context and tokens cannot be null";
        return nullptr;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    if (!wrapper->ctx) {
        g_last_error = "Context has been freed";
        return nullptr;
    }

    prompt_input prompt;
    prompt.tokens.assign(tokens, tokens + n_tokens);
    return generate_prompt(wrapper, prompt, prefix_len, params);
}

// Tokenise a text prompt, with any media it places through mtmd, into a
// prompt input. Returns false with g_last_error set.
static bool tokenize_prompt(llama_wrapper_context_t * wrapper, const char * text_in, const unsigned char * const * media,
                            const size_t * media_sizes, int n_media, prompt_input & prompt) {
    if (n_media == 0) {
        prompt.tokens = common_tokenize(wrapper->ctx, text_in, true, true);
        return true;
    }
    if (!wrapper->mtmd) {
        g_last_error = "Media input needs the model loaded with a multimodal projector (WithMMProj)";
        return false;
    }

    // mtmd reports a marker count mismatch as a general failure, so check it
    // first for a clear error
    const std::string marker = mtmd_get_marker(wrapper->mtmd);
    int n_markers = 0;
    for (const char * at = strstr(text_in, marker.c_str()); at; at = strstr(at + marker.size(), marker.c_str())) {
        n_markers++;
    }
    if (n_markers != n_media) {
        g_last_error = "The prompt's media markers (" + std::to_string(n_markers) +
                       ") don't match the number of media items (" + std::to_string(n_media) + ")";
        return false;
    }

    // mtmd decodes images and audio itself, and ids each item by a hash of
    // its bytes, which prefix caching compares
    std::vector<mtmd::bitmap_ptr> bitmaps;
    std::vector<const mtmd_bitmap *> bitmap_ptrs;
    std::vector<mtmd_helper_video *> videos;
    auto free_videos = [&]() {
        for (auto * video : videos) {
            mtmd_helper_video_free(video);
        }
    };
    for (int i = 0; i < n_media; i++) {
        const auto out = mtmd_helper_bitmap_init_from_buf(wrapper->mtmd, media[i], media_sizes[i], false,
                                                          mtmd_helper_init_opt_default());
        if (out.video_ctx) {
            videos.push_back(out.video_ctx);
        }
        if (!out.bitmap) {
            free_videos();
            g_last_error = "Failed to load media item " + std::to_string(i) + ": not a supported image or audio format";
            return false;
        }
        bitmaps.emplace_back(out.bitmap);
        bitmap_ptrs.push_back(out.bitmap);
    }

    const mtmd_input_text text = { text_in, strlen(text_in), /*add_special*/ true, /*parse_special*/ true };
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    const int32_t res = mtmd_tokenize(wrapper->mtmd, chunks.get(), &text, bitmap_ptrs.data(), bitmap_ptrs.size());
    free_videos();
    if (res != 0) {
        g_last_error = "Failed to process media";
        return false;
    }
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); i++) {
        prompt.add_chunk(mtmd_input_chunks_get(chunks.get(), i));
    }
    return true;
}

// Simple wrapper that tokenises the prompt and handles prefix caching automatically
char* llama_wrapper_generate(void* ctx, llama_wrapper_generate_params params) {
    if (!ctx) {
        g_last_error = "Context cannot be null";
        return nullptr;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    if (!wrapper->ctx) {
        g_last_error = "Context has been freed";
        return nullptr;
    }

    try {
        prompt_input prompt;
        if (!tokenize_prompt(wrapper, params.prompt, params.media, params.media_sizes, params.n_media, prompt)) {
            return nullptr;
        }
        if (prompt.tokens.empty()) {
            g_last_error = "Failed to tokenize prompt";
            return nullptr;
        }

        // Find the prefix shared with the cached prompt (only if prefix caching
        // enabled); generate_prompt records the new prompt once it has decoded
        const int prefix_len = params.enable_prefix_caching ? (int)wrapper->cached.common_prefix(prompt) : 0;
        return generate_prompt(wrapper, prompt, prefix_len, params);

    } catch (const std::exception& e) {
        g_last_error = "Exception during generation: " + std::string(e.what());
        return nullptr;
    }
}

// Convert a decision task's prompt, with its media chunks, to a prompt input
static prompt_input decision_prompt(const server_tokens & tokens) {
    // get_tokens() is for text-only prompts, so read entry by entry, with
    // LLAMA_TOKEN_NULL for each media token
    prompt_input prompt;
    prompt.tokens.resize(tokens.size());
    for (size_t i = 0; i < tokens.size(); i++) {
        prompt.tokens[i] = tokens[i];
    }
    // each media chunk starts at its first LLAMA_TOKEN_NULL entry
    for (size_t i = 0; i < prompt.size();) {
        if (prompt.tokens[i] != LLAMA_TOKEN_NULL) {
            i++;
            continue;
        }
        const mtmd::input_chunk_ptr & chunk = tokens.find_chunk(i);
        prompt.media[i] = std::shared_ptr<mtmd_input_chunk>(mtmd_input_chunk_copy(chunk.get()), mtmd_input_chunk_free);
        i += mtmd_input_chunk_get_n_tokens(chunk.get());
    }
    return prompt;
}

// Add a media chunk's encoder output to a batch as embeddings, at the
// positions mtmd decodes it at, as the server's add_mtmd_chunk does. The
// batch only points at its embeddings and mtmd reuses its output buffer for
// the next chunk, so the output is copied into store, which must outlive the
// decode, as the server copies it into its batch.
static bool add_media_embd(llama_wrapper_context_t * w, const mtmd_input_chunk * chunk, llama_pos pos0, bool output,
                           common_batch & batch, std::vector<std::vector<float>> & store, llama_seq_id seq = 0) {
    if (mtmd_encode_chunk(w->mtmd, chunk) != 0) {
        return false;
    }
    const size_t n_embd = llama_model_n_embd_inp(w->model);
    const float * out = mtmd_get_output_embd(w->mtmd);
    store.emplace_back(out, out + mtmd_input_chunk_get_n_tokens(chunk) * n_embd);
    const float * embd = store.back().data();
    const auto * image = mtmd_input_chunk_get_tokens_image(chunk);
    const bool is_mrope = mtmd_decode_use_mrope(w->mtmd);
    for (size_t i = 0; i < mtmd_input_chunk_get_n_tokens(chunk); i++) {
        const llama_pos p = pos0 + (llama_pos)i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        batch.add_embd({ embd + i * n_embd, 1, n_embd }, pos, seq, output);
    }
    return true;
}

// Floats in one pooled output: a rank-pooled model gives n_cls_out scores
// per sequence rather than an n_embd_out embedding
static int pooled_width(const llama_wrapper_context_t * wrapper) {
    if (llama_pooling_type(wrapper->ctx) == LLAMA_POOLING_TYPE_RANK) {
        return (int)llama_model_n_cls_out(wrapper->model);
    }
    return llama_model_n_embd_out(wrapper->model);
}

// Run one decision task as llama-server does: decode its prompt with every
// output it reads in one batch, then read its scores as send_decision does.
// Sets g_last_error on failure.
static bool run_decision_task(llama_wrapper_context_t * w, const server_task & task, bool cache, std::vector<float> & scores) {
    const auto & decision = task.decision;
    const prompt_input prompt = decision_prompt(task.tokens);
    const int n_tokens = (int)prompt.size();
    if (n_tokens == 0) {
        g_last_error = "Decision prompt is empty";
        return false;
    }
    if (n_tokens >= (int)llama_n_ctx(w->ctx)) {
        g_last_error = "Decision prompt needs " + std::to_string(n_tokens) + " tokens, more than the context's " +
                       std::to_string(llama_n_ctx(w->ctx)) + "; increase WithContext";
        return false;
    }

    // A model without memory or with non-causal attention reads the whole
    // prompt in one batch, media and all, as in the server's mixed batches
    const bool mixed = !llama_get_memory(w->ctx) || !llama_get_causal_attn(w->ctx);
    const bool need_embd = task.need_embd();
    int read_from = mixed ? 0 : (decision.pos_first() >= 0 ? decision.pos_first() : n_tokens - 1);
    // packed questions are answered at their own positions, read from there
    for (const int32_t pos : decision.label_pos) {
        read_from = std::min(read_from, (int)pos);
    }
    // with non-causal attention the whole batch must fit in one ubatch, as in the server
    const bool causal = llama_get_causal_attn(w->ctx);
    const int n_batch = causal ? (int)llama_n_batch(w->ctx) : (int)std::min(llama_n_batch(w->ctx), llama_n_ubatch(w->ctx));
    if (n_tokens - read_from > n_batch) {
        g_last_error = "Decision needs " + std::to_string(n_tokens - read_from) + " tokens in one batch, more than the context's " +
                       std::to_string(n_batch) + (causal ? "; increase WithBatch" : "; increase WithBatch and WithUBatch");
        return false;
    }

    // Reuse the cached prompt up to the outputs, which must be decoded
    const int limit = cache && !mixed ? std::min((int)w->cached.common_prefix(prompt), read_from) : 0;
    const int resume_from = restore_prompt(w, prompt, limit);
    if (resume_from < 0) {
        return false;
    }
    const decode_fn decode_tgt = [&](common_batch & batch) {
        return decode_batch(w->ctx, batch) == 0;
    };
    if (!decode_prompt_range(w, prompt, resume_from, read_from, false, decode_tgt)) {
        return false;
    }

    common_batch batch(w->ctx);
    std::vector<std::vector<float>> media_embd;  // the media embeddings the batch points at
    for (int i = read_from; i < n_tokens;) {
        size_t start = 0;
        if (const mtmd_input_chunk * chunk = prompt.chunk_at(i, start)) {
            if (!mixed) {
                g_last_error = "Decision outputs must follow any media in the prompt";
                return false;
            }
            if (!add_media_embd(w, chunk, prompt.pos_at(i), need_embd, batch, media_embd)) {
                g_last_error = "Failed to encode media";
                return false;
            }
            i += (int)mtmd_input_chunk_get_n_tokens(chunk);
            continue;
        }
        const bool is_label = std::find(decision.label_pos.begin(), decision.label_pos.end(), i) != decision.label_pos.end();
        const int idx = batch.add(prompt.tokens[i], prompt.pos_at(i), 0, need_embd || is_label || i == n_tokens - 1);
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.tokens[idx].span = decision.span[i];
            batch.tokens[idx].span_type = decision.span_types[decision.span[i] - 1];
        }
        if (!decision.attn_scope.empty()) {
            batch.tokens[idx].attn_scope = decision.attn_scope[i];
        }
        i++;
    }
    if (llama_process(w->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        g_last_error = "Failed to decode decision prompt";
        return false;
    }

    const int32_t n_embd_out = llama_model_n_embd_out(w->model);
    if (decision.pooled) {
        const float * embd = llama_get_embeddings_seq(w->ctx, 0);
        if (!embd) {
            g_last_error = "Failed to get the class scores";
            return false;
        }
        scores.assign(embd, embd + pooled_width(w));
    } else if (!decision.labels.empty()) {
        // one score per output, the best of its labels, read at the last
        // token or at each packed question's answer position
        const size_t n_out = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
        if (!decision.label_pos.empty() && decision.label_pos.size() != n_out) {
            g_last_error = "Decision has a different number of answer positions and outputs";
            return false;
        }
        size_t i = 0;
        for (size_t o = 0; o < n_out; o++) {
            const int32_t i_out = decision.label_pos.empty() ? -1 : decision.label_pos[o] - read_from;
            const float * logits = llama_get_logits_ith(w->ctx, i_out);
            const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
            if (!logits || i + n > decision.labels.size()) {
                g_last_error = "Failed to get logits";
                return false;
            }
            float score = -INFINITY;
            for (size_t j = i; j < i + n; j++) {
                score = std::max(score, logits[decision.labels[j]]);
            }
            scores.push_back(score);
            i += n;
        }
    } else {
        // every entry of the batch is an output, from prompt index read_from
        auto get_embd = [&](int32_t pos) -> const float * {
            const int32_t i = pos - read_from;
            return i >= 0 && i < batch.size() ? llama_get_embeddings_ith(w->ctx, i) : nullptr;
        };
        // joint head: one score per option span
        for (size_t i = 0; i < decision.span_types.size(); i++) {
            if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                continue;
            }
            const float * embd = llama_get_embeddings_pool_span(w->ctx, (int32_t)i + 1);
            if (!embd) {
                g_last_error = "Failed to get embeddings";
                return false;
            }
            scores.push_back(embd[0]);
        }
        const int32_t n_pointer = n_embd_out / 2;
        const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
        for (const int32_t marker : decision.markers) {
            const float * embd = get_embd(marker);
            if (!embd || (decision.pointer >= 0 && !embd_q)) {
                g_last_error = "Failed to get embeddings, the question and its options must fit in one batch";
                return false;
            }
            if (decision.pointer < 0) {
                scores.push_back(embd[decision.column]);
                continue;
            }
            float dot = 0.0f;
            for (int32_t i = 0; i < n_pointer; i++) {
                dot += embd_q[i] * embd[n_pointer + i];
            }
            scores.push_back(dot / sqrtf((float)n_pointer));
        }
    }

    if (cache && !mixed) {
        w->cached = prompt;
    }
    return true;
}

char* llama_wrapper_decide(void* ctx, const char* request, const unsigned char* const* media, const size_t* media_sizes,
                           int n_media, bool enable_prefix_caching) {
    if (!ctx || !request) {
        g_last_error = "Context and request cannot be null";
        return nullptr;
    }
    auto w = static_cast<llama_wrapper_context_t*>(ctx);
    if (!w->ctx) {
        g_last_error = "Context has been freed";
        return nullptr;
    }
    if (!w->decision || w->decision->type == COMMON_DECISION_TYPE_NONE) {
        g_last_error = "Model is not a decision model";
        return nullptr;
    }
    if (w->spec) {
        g_last_error = "Decisions don't support speculative decoding";
        return nullptr;
    }

    try {
        // As llama-server's /v1/systemone handler
        const server_decision_context & decision = *w->decision;
        const json body = json::parse(request);
        const auto questions = decision.parse_questions(body, w->mtmd && mtmd_support_audio(w->mtmd));
        const size_t set_size = decision.set_size(questions);
        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        for (int i = 0; i < n_media; i++) {
            files.emplace_back(media[i], media[i] + media_sizes[i]);
        }
        if (!files.empty() && !decision.can_use_images()) {
            g_last_error = "This decision model doesn't read media";
            return nullptr;
        }
        if (!files.empty() && !w->mtmd) {
            g_last_error = "Media input needs the model loaded with a multimodal projector (WithMMProj)";
            return nullptr;
        }

        // one task per variant of each question, or one task for all the
        // questions, or one per packed set of them
        const mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
        const bool is_packed = decision.is_joint() || set_size > 0;
        std::vector<server_task> tasks;
        if (decision.is_joint()) {
            server_task task(SERVER_TASK_TYPE_DECISION);
            decision.fill_task_joint(state, questions, files, w->mtmd, init_opt, task);
            // As the server checks with n_spans_max, which depends on the
            // context, so it's checked here rather than set on the model's
            // shared decision context
            if (w->n_spans_max > 0 && task.decision.span_types.size() > w->n_spans_max) {
                throw std::invalid_argument(string_format("too many questions and options (%zu), the maximum is %u",
                    task.decision.span_types.size(), w->n_spans_max));
            }
            tasks.push_back(std::move(task));
        } else if (set_size > 0) {
            for (size_t i = 0; i < questions.size(); i += set_size) {
                const std::vector<server_decision_question> set(
                    questions.begin() + i, questions.begin() + std::min(questions.size(), i + set_size));
                server_task task(SERVER_TASK_TYPE_DECISION);
                decision.fill_task_set(state, set, files, w->mtmd, init_opt, task);
                tasks.push_back(std::move(task));
            }
        } else {
            for (const auto & question : questions) {
                for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                    server_task task(SERVER_TASK_TYPE_DECISION);
                    decision.fill_task(state, questions, question, variant, files, w->mtmd, init_opt, task);
                    tasks.push_back(std::move(task));
                }
            }
        }

        // The tasks share the rendered state, which the server decodes once
        // and copies to a sequence per task. Here the tasks run in turn, so
        // decode the shared part once and keep it for each of them: memory
        // that can be trimmed keeps it anyway, other memory gets a checkpoint
        // at its end, which also serves the next request about the same state.
        if (enable_prefix_caching && tasks.size() > 1 && llama_get_memory(w->ctx) && llama_get_causal_attn(w->ctx)) {
            std::vector<prompt_input> prompts;
            for (const auto & task : tasks) {
                prompts.push_back(decision_prompt(task.tokens));
            }
            size_t shared = prompts[0].size();
            for (size_t i = 0; i < prompts.size(); i++) {
                shared = std::min(shared, prompts[0].common_prefix(prompts[i]));
                const int32_t pos_first = tasks[i].decision.pos_first();
                shared = std::min(shared, (size_t)(pos_first >= 0 ? pos_first : prompts[i].size() - 1));
                for (const int32_t pos : tasks[i].decision.label_pos) {
                    shared = std::min(shared, (size_t)pos);
                }
            }
            shared = prompts[0].boundary(shared);
            if (shared > 1) {
                const prompt_input state = prompts[0].head(shared);
                const int limit = std::min((int)w->cached.common_prefix(state), (int)shared);
                const int resume_from = restore_prompt(w, state, limit, /*keep_last*/ false);
                const decode_fn decode_tgt = [&](common_batch & batch) {
                    return decode_batch(w->ctx, batch) == 0;
                };
                if (resume_from < 0 || !decode_prompt_range(w, state, resume_from, (int)shared, false, decode_tgt)) {
                    return nullptr;
                }
                if (w->needs_checkpoint && (w->checkpoint.empty() || w->checkpoint.n_tokens != (int64_t)shared)) {
                    llama_memory_t mem = llama_get_memory(w->ctx);
                    w->checkpoint.update_pos(shared, llama_memory_seq_pos_min(mem, 0), llama_memory_seq_pos_max(mem, 0));
                    w->checkpoint.update_tgt(w->ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
                w->cached = state;
            }
        }

        std::vector<std::vector<float>> results(tasks.size());
        int32_t n_tokens = 0;
        for (size_t i = 0; i < tasks.size(); i++) {
            if (!run_decision_task(w, tasks[i], enable_prefix_caching, results[i])) {
                return nullptr;
            }
            n_tokens += tasks[i].n_tokens();
        }

        json answers = json::object();
        size_t i_result = 0;
        size_t i_score = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                // each result has the scores of its questions, in order
                if (i_result >= results.size() || i_score + question.options.size() > results[i_result].size()) {
                    g_last_error = "Decision result has fewer scores than options";
                    return nullptr;
                }
                const auto & packed = results[i_result];
                scores.emplace_back(packed.begin() + i_score, packed.begin() + i_score + question.options.size());
                i_score += question.options.size();
                if (i_score == packed.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                scores.push_back(results[i_result++]);
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty());
        }

        const json response = {
            {"answers", answers},
            {"usage", {{"input_tokens", n_tokens}, {"output_tokens", 0}}},
        };
        return strdup(response.dump().c_str());
    } catch (const std::exception& e) {
        g_last_error = "Decision failed: " + std::string(e.what());
        return nullptr;
    }
}

const char* llama_wrapper_model_decision_type(void* model) {
    auto wrapper = static_cast<llama_wrapper_model_t*>(model);
    return wrapper && !wrapper->decision_type.empty() ? wrapper->decision_type.c_str() : nullptr;
}

int llama_wrapper_tokenize(void* ctx, const char* text, int* tokens, int max_tokens) {
    if (!ctx || !text || !tokens) {
        g_last_error = "Invalid parameters for tokenization";
        return -1;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);

    try {
        std::vector<llama_token> token_vec = common_tokenize(wrapper->ctx, text, true, true);

        int count = std::min((int)token_vec.size(), max_tokens);
        for (int i = 0; i < count; i++) {
            tokens[i] = token_vec[i];
        }

        return count;
    } catch (const std::exception& e) {
        g_last_error = "Exception during tokenization: " + std::string(e.what());
        return -1;
    }
}

// Tokenise with dynamic allocation (C manages memory)
// Caller must free the returned tokens array with llama_wrapper_free_tokens
void llama_wrapper_tokenize_alloc(void* ctx, const char* text, int** tokens, int* count) {
    // Initialise outputs to safe defaults
    if (tokens) *tokens = nullptr;
    if (count) *count = -1;

    if (!ctx || !text || !tokens || !count) {
        g_last_error = "Invalid parameters for tokenization";
        return;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);

    try {
        // Tokenise text (no truncation)
        std::vector<llama_token> token_vec = common_tokenize(wrapper->ctx, text, true, true);

        // Allocate exact size needed
        int n_tokens = token_vec.size();
        int* allocated_tokens = (int*)malloc(n_tokens * sizeof(int));
        if (!allocated_tokens) {
            g_last_error = "Failed to allocate memory for tokens";
            return;
        }

        // Copy tokens from vector to allocated array
        for (int i = 0; i < n_tokens; i++) {
            allocated_tokens[i] = token_vec[i];
        }

        // Return pointer and count
        *tokens = allocated_tokens;
        *count = n_tokens;

    } catch (const std::exception& e) {
        g_last_error = "Exception during tokenization: " + std::string(e.what());
        if (tokens && *tokens) {
            free(*tokens);
            *tokens = nullptr;
        }
        if (count) *count = -1;
    }
}

// Free tokens allocated by llama_wrapper_tokenize_alloc
void llama_wrapper_free_tokens(int* tokens) {
    if (tokens) {
        free(tokens);
    }
}

// A model without pooling gives an embedding per token, not one per text
int llama_wrapper_embedding_width(void* ctx) {
    if (!ctx) {
        g_last_error = "Context cannot be null";
        return -1;
    }
    return pooled_width(static_cast<llama_wrapper_context_t*>(ctx));
}

static bool check_pooling(const llama_wrapper_context_t * wrapper) {
    if (llama_pooling_type(wrapper->ctx) == LLAMA_POOLING_TYPE_NONE) {
        g_last_error = "Model has no pooling, so it can't produce one embedding per text";
        return false;
    }
    return true;
}

int llama_wrapper_embeddings(void* ctx, const char* text, float* embeddings, int max_embeddings) {
    if (!ctx || !text || !embeddings) {
        g_last_error = "Invalid parameters for embeddings";
        return -1;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    if (!check_pooling(wrapper)) {
        return -1;
    }
    const int n_embd = pooled_width(wrapper);
    if (max_embeddings < n_embd) {
        g_last_error = "Embedding buffer is smaller than the model's output width";
        return -1;
    }

    try {
        // Clear KV cache to ensure clean state
        llama_memory_seq_rm(llama_get_memory(wrapper->ctx), 0, -1, -1);

        // Tokenize text
        std::vector<llama_token> tokens = common_tokenize(wrapper->ctx, text, true, true);

        // Models whose tokeniser adds no BOS give no tokens for empty text
        if (tokens.empty()) {
            g_last_error = "Input content cannot be empty";
            return -1;
        }

        // Evaluate tokens; all of them need output for embeddings
        common_batch batch(wrapper->ctx);
        for (size_t i = 0; i < tokens.size(); i++) {
            batch.add(tokens[i], (llama_pos)i, 0, true);
        }
        if (decode_batch(wrapper->ctx, batch) != 0) {
            g_last_error = "Failed to decode tokens for embeddings";
            return -1;
        }

        // Get embeddings from sequence 0 (works for both single and multi-sequence contexts)
        const float* embd = llama_get_embeddings_seq(wrapper->ctx, 0);
        if (!embd) {
            g_last_error = "Failed to get embeddings from context";
            return -1;
        }

        memcpy(embeddings, embd, n_embd * sizeof(float));
        return n_embd;
    } catch (const std::exception& e) {
        g_last_error = "Exception during embedding generation: " + std::string(e.what());
        return -1;
    }
}

int llama_wrapper_embeddings_batch(void* ctx, const char** texts, int n_texts, float* embeddings, int n_embd) {
    if (!ctx || !texts || !embeddings || n_texts <= 0 || n_embd <= 0) {
        g_last_error = "Invalid parameters for batch embeddings";
        return -1;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    if (!check_pooling(wrapper)) {
        return -1;
    }
    if (n_embd != pooled_width(wrapper)) {
        g_last_error = "Embedding width doesn't match the model's output width";
        return -1;
    }

    try {
        // Clear KV cache to ensure clean state
        llama_memory_clear(llama_get_memory(wrapper->ctx), true);

        // Tokenize all texts
        std::vector<std::vector<llama_token>> all_tokens;
        all_tokens.reserve(n_texts);

        for (int i = 0; i < n_texts; i++) {
            if (!texts[i]) {
                g_last_error = "Null text in batch at index " + std::to_string(i);
                return -1;
            }
            std::vector<llama_token> tokens = common_tokenize(wrapper->ctx, texts[i], true, true);
            if (tokens.empty()) {
                g_last_error = "Input content cannot be empty (text at index " + std::to_string(i) + ")";
                return -1;
            }
            all_tokens.push_back(std::move(tokens));
        }

        // Get batch size and max sequences
        int n_batch = llama_n_batch(wrapper->ctx);
        int n_seq_max = llama_n_seq_max(wrapper->ctx);

        common_batch batch(wrapper->ctx);

        int embeddings_stored = 0;  // Track how many embeddings we've extracted

        // Process texts in batches
        int s = 0;  // Current sequence ID in batch
        for (int k = 0; k < n_texts; k++) {
            const auto& tokens = all_tokens[k];
            int n_tokens = tokens.size();

            // Check if adding this text would exceed batch size or sequence limit
            if (batch.size() + n_tokens > n_batch || s >= n_seq_max) {
                // Decode current batch
                if (llama_process(wrapper->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    g_last_error = "Failed to decode batch";
                    return -1;
                }

                // Extract embeddings for all sequences in this batch
                for (int seq = 0; seq < s; seq++) {
                    const float* embd = llama_get_embeddings_seq(wrapper->ctx, seq);
                    if (!embd) {
                        g_last_error = "Failed to get embeddings for sequence " + std::to_string(seq);
                        return -1;
                    }
                    // Copy embedding to output buffer
                    memcpy(embeddings + embeddings_stored * n_embd, embd, n_embd * sizeof(float));
                    embeddings_stored++;
                }

                // Clear KV cache for processed sequences before resetting
                for (int seq = 0; seq < s; seq++) {
                    llama_memory_seq_rm(llama_get_memory(wrapper->ctx), seq, -1, -1);
                }

                // Reset for next batch
                s = 0;
                batch.clear();
            }

            // Add tokens for this text with unique seq_id
            for (int j = 0; j < n_tokens; j++) {
                // Position is relative to this sequence (starts at 0)
                // All tokens need logits for embeddings
                batch.add(tokens[j], j, s, true);
            }

            s++;  // Move to next sequence ID
        }

        // Process final batch if there are remaining sequences
        if (s > 0) {
            if (llama_process(wrapper->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                g_last_error = "Failed to decode final batch";
                return -1;
            }

            // Extract embeddings for remaining sequences
            for (int seq = 0; seq < s; seq++) {
                const float* embd = llama_get_embeddings_seq(wrapper->ctx, seq);
                if (!embd) {
                    g_last_error = "Failed to get embeddings for final sequence " + std::to_string(seq);
                    return -1;
                }
                memcpy(embeddings + embeddings_stored * n_embd, embd, n_embd * sizeof(float));
                embeddings_stored++;
            }
        }

        // Verify we got all embeddings
        if (embeddings_stored != n_texts) {
            g_last_error = "Embedding count mismatch: expected " + std::to_string(n_texts) +
                          ", got " + std::to_string(embeddings_stored);
            return -1;
        }

        return embeddings_stored;

    } catch (const std::exception& e) {
        g_last_error = "Exception during batch embedding generation: " + std::string(e.what());
        return -1;
    }
}

int llama_wrapper_embeddings_media_batch(void* ctx, const char** texts, int n_inputs,
                                         const unsigned char* const* media, const size_t* media_sizes,
                                         const int* n_media, float* embeddings, int n_embd) {
    if (!ctx || !texts || !n_media || !embeddings || n_inputs <= 0 || n_embd <= 0) {
        g_last_error = "Invalid parameters for media embeddings";
        return -1;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    if (!check_pooling(wrapper)) {
        return -1;
    }
    if (n_embd != pooled_width(wrapper)) {
        g_last_error = "Embedding width doesn't match the model's output width";
        return -1;
    }

    try {
        // Each input is its text with the media it places, as the server's
        // multimodal /v1/embeddings input
        std::vector<prompt_input> inputs(n_inputs);
        int offset = 0;
        for (int k = 0; k < n_inputs; k++) {
            if (!texts[k] || n_media[k] < 0 || (n_media[k] > 0 && (!media || !media_sizes))) {
                g_last_error = "Invalid input at index " + std::to_string(k);
                return -1;
            }
            if (!tokenize_prompt(wrapper, texts[k], media ? media + offset : nullptr,
                                 media_sizes ? media_sizes + offset : nullptr, n_media[k], inputs[k])) {
                g_last_error = "Input " + std::to_string(k) + ": " + g_last_error;
                return -1;
            }
            if (inputs[k].size() == 0) {
                g_last_error = "Input content cannot be empty (input at index " + std::to_string(k) + ")";
                return -1;
            }
            offset += n_media[k];
        }

        // Each input is pooled from one decode, and with non-causal attention
        // that decode must fit in one ubatch
        const bool causal = llama_get_causal_attn(wrapper->ctx);
        const int n_batch = causal ? (int)llama_n_batch(wrapper->ctx)
                                   : (int)std::min(llama_n_batch(wrapper->ctx), llama_n_ubatch(wrapper->ctx));
        const int n_seq_max = (int)llama_n_seq_max(wrapper->ctx);

        llama_memory_t mem = llama_get_memory(wrapper->ctx);
        llama_memory_clear(mem, true);
        wrapper->cached.clear();

        common_batch batch(wrapper->ctx);
        std::vector<std::vector<float>> media_embd;  // the media embeddings the batch points at
        int stored = 0;
        int n_seq = 0;

        // Decode the inputs in the batch, one sequence each, and store their embeddings
        auto flush = [&]() {
            if (n_seq == 0) {
                return true;
            }
            if (llama_process(wrapper->ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                g_last_error = "Failed to decode media embeddings batch";
                return false;
            }
            for (int seq = 0; seq < n_seq; seq++) {
                const float* embd = llama_get_embeddings_seq(wrapper->ctx, seq);
                if (!embd) {
                    g_last_error = "Failed to get embeddings for input " + std::to_string(stored);
                    return false;
                }
                memcpy(embeddings + (size_t)stored * n_embd, embd, n_embd * sizeof(float));
                stored++;
                llama_memory_seq_rm(mem, seq, -1, -1);
            }
            n_seq = 0;
            batch.clear();
            media_embd.clear();
            return true;
        };

        for (int k = 0; k < n_inputs; k++) {
            const prompt_input & input = inputs[k];
            const int n_tokens = (int)input.size();
            if (n_tokens > n_batch) {
                g_last_error = "Input " + std::to_string(k) + " needs " + std::to_string(n_tokens) +
                               " tokens in one batch, more than the context's " + std::to_string(n_batch) +
                               (causal ? "; increase WithBatch" : "; increase WithBatch and WithUBatch");
                return -1;
            }
            if (batch.size() + n_tokens > n_batch || n_seq >= n_seq_max) {
                if (!flush()) {
                    return -1;
                }
            }
            for (int i = 0; i < n_tokens;) {
                size_t start = 0;
                if (const mtmd_input_chunk * chunk = input.chunk_at(i, start)) {
                    if (!add_media_embd(wrapper, chunk, input.pos_at(i), true, batch, media_embd, n_seq)) {
                        g_last_error = "Failed to encode media in input " + std::to_string(k);
                        return -1;
                    }
                    i += (int)mtmd_input_chunk_get_n_tokens(chunk);
                    continue;
                }
                batch.add(input.tokens[i], input.pos_at(i), n_seq, true);
                i++;
            }
            n_seq++;
        }
        if (!flush()) {
            return -1;
        }

        if (stored != n_inputs) {
            g_last_error = "Embedding count mismatch: expected " + std::to_string(n_inputs) + ", got " +
                           std::to_string(stored);
            return -1;
        }
        return stored;
    } catch (const std::exception& e) {
        g_last_error = "Exception during media embedding generation: " + std::string(e.what());
        return -1;
    }
}

int llama_wrapper_get_cached_token_count(void* ctx) {
    if (!ctx) {
        g_last_error = "Context cannot be null";
        return -1;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    return static_cast<int>(wrapper->cached.size());
}

int llama_wrapper_n_seq_max(void* ctx) {
    if (!ctx) {
        g_last_error = "Context cannot be null";
        return -1;
    }

    auto wrapper = static_cast<llama_wrapper_context_t*>(ctx);
    return static_cast<int>(llama_n_seq_max(wrapper->ctx));
}

// Get the chat template from model metadata
// Returns nullptr if no template is available
const char* llama_wrapper_get_chat_template(void* model) {
    if (!model) {
        return nullptr;
    }

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);

    // Get default chat template (name = nullptr)
    const char* tmpl = llama_model_chat_template(model_wrapper->model, nullptr);

    return tmpl;  // May be nullptr if model has no template
}

void llama_wrapper_free_parsed_message(llama_wrapper_parsed_message* msg) {
    if (!msg) return;

    if (msg->content) {
        free(const_cast<char*>(msg->content));
    }
    if (msg->reasoning_content) {
        free(const_cast<char*>(msg->reasoning_content));
    }
    delete msg;
}

void* llama_wrapper_chat_templates_init(void* model, const char* template_override) {
    if (!model) return nullptr;

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);
    std::string tmpl_override = template_override ? template_override : "";

    try {
        auto templates = common_chat_templates_init(model_wrapper->model, tmpl_override);
        return templates.release();  // Transfer ownership
    } catch (const std::exception& e) {
        g_last_error = "Failed to load chat template: " + std::string(e.what());
        return nullptr;
    }
}

void llama_wrapper_chat_templates_free(void* templates) {
    if (!templates) return;
    common_chat_templates_free(static_cast<common_chat_templates*>(templates));
}

int llama_wrapper_chat_templates_support_thinking(void* templates) {
    if (!templates) {
        g_last_error = "Templates cannot be null";
        return -1;
    }
    try {
        return common_chat_templates_support_enable_thinking(static_cast<common_chat_templates*>(templates)) ? 1 : 0;
    } catch (const std::exception& e) {
        g_last_error = "Failed to apply chat template: " + std::string(e.what());
        return -1;
    }
}

void* llama_wrapper_chat_session_new(void* model, void* templates, const char** roles, const char** contents,
                                     int n_messages, llama_wrapper_reasoning_format format,
                                     int enable_thinking) {
    if (!model || !templates || !roles || !contents || n_messages <= 0) {
        g_last_error = "Invalid parameters for chat session";
        return nullptr;
    }

    try {
        common_chat_templates_inputs inputs;
        inputs.use_jinja = true;
        inputs.add_generation_prompt = true;
        inputs.reasoning_format = static_cast<common_reasoning_format>(format);
        if (enable_thinking >= 0) {
            inputs.enable_thinking = enable_thinking != 0;
        }
        for (int i = 0; i < n_messages; i++) {
            if (!roles[i] || !contents[i]) {
                g_last_error = "Role or content cannot be null";
                return nullptr;
            }
            common_chat_msg msg;
            msg.role = roles[i];
            msg.content = contents[i];
            inputs.messages.push_back(std::move(msg));
        }

        // The vocab lets the session tokenise its grammar triggers and
        // preserved tokens. Generated text is fed back with its tokens,
        // recorded as it's sampled (see llama_wrapper_chat_session_t).
        const llama_vocab* vocab = llama_model_get_vocab(static_cast<llama_wrapper_model_t*>(model)->model);
        auto* wrapper = new llama_wrapper_chat_session_t(
            common_chat_session(static_cast<common_chat_templates*>(templates), vocab, inputs));
        return wrapper;
    } catch (const std::exception& e) {
        g_last_error = "Failed to apply chat template: " + std::string(e.what());
        return nullptr;
    }
}

void llama_wrapper_chat_session_free(void* session) {
    delete static_cast<llama_wrapper_chat_session_t*>(session);
}

const char* llama_wrapper_chat_session_prompt(void* session) {
    if (!session) return nullptr;
    return static_cast<llama_wrapper_chat_session_t*>(session)->prompt.c_str();
}

llama_wrapper_parsed_message* llama_wrapper_chat_session_feed(void* session, const char* text, bool final) {
    if (!session || !text) {
        g_last_error = "Invalid parameters for chat session feed";
        return nullptr;
    }

    try {
        auto* wrapper = static_cast<llama_wrapper_chat_session_t*>(session);
        auto& chat = wrapper->session;

        // Take the text with its tokens from what generation recorded, or as
        // plain text when it wasn't generated here
        const std::string fed(text);
        common_chat_input chunk;
        {
            std::lock_guard<std::mutex> lock(wrapper->generated_mutex);
            if (wrapper->generated.size() >= fed.size() && wrapper->generated.text.compare(0, fed.size(), fed) == 0) {
                chunk = wrapper->generated.substr(0, fed.size());
                wrapper->generated = wrapper->generated.substr(fed.size());
            } else {
                chunk = common_chat_input(fed);
                wrapper->generated = {};
            }
        }
        const common_chat_msg& msg = final ? chat.finish(chunk) : chat.feed(chunk);

        auto* result = new llama_wrapper_parsed_message;
        result->content = strdup(msg.content.c_str());
        result->reasoning_content = msg.reasoning_content.empty()
            ? nullptr
            : strdup(msg.reasoning_content.c_str());
        return result;
    } catch (const std::exception& e) {
        g_last_error = "Failed to parse chat output: " + std::string(e.what());
        return nullptr;
    }
}

// Get model metadata string value by key
const char* llama_wrapper_model_meta_string(void* model, const char* key) {
    if (!model || !key) return nullptr;

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);

    // Use llama.cpp's metadata API with buffer
    static char buffer[2048];  // Static buffer for metadata strings
    int32_t result = llama_model_meta_val_str(model_wrapper->model, key, buffer, sizeof(buffer));

    if (result < 0) {
        return nullptr;  // Key doesn't exist
    }

    return buffer;
}

// Get count of metadata key-value pairs
int llama_wrapper_model_meta_count(void* model) {
    if (!model) return 0;

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);
    return llama_model_meta_count(model_wrapper->model);
}

// Get number of CUDA devices
int llama_wrapper_get_gpu_count() {
#ifdef GGML_USE_CUDA
    return ggml_backend_cuda_get_device_count();
#else
    return 0;
#endif
}

// Get GPU device information
bool llama_wrapper_get_gpu_info(int device_id, llama_wrapper_gpu_info* info) {
    if (!info) return false;

#ifdef GGML_USE_CUDA
    int count = ggml_backend_cuda_get_device_count();
    if (device_id < 0 || device_id >= count) return false;

    // Get device description
    ggml_backend_cuda_get_device_description(device_id, info->device_name, sizeof(info->device_name));
    info->device_id = device_id;

    // Get memory info
    size_t free_mem, total_mem;
    ggml_backend_cuda_get_device_memory(device_id, &free_mem, &total_mem);
    info->free_memory_mb = free_mem / (1024 * 1024);
    info->total_memory_mb = total_mem / (1024 * 1024);

    return true;
#else
    return false;
#endif
}

int llama_wrapper_device_count() {
    return (int)ggml_backend_dev_count();
}

bool llama_wrapper_device_info_get(int index, llama_wrapper_device_info* info) {
    if (!info || index < 0 || (size_t)index >= ggml_backend_dev_count()) return false;

    ggml_backend_dev_t dev = ggml_backend_dev_get(index);
    snprintf(info->name, sizeof(info->name), "%s", ggml_backend_dev_name(dev));
    snprintf(info->description, sizeof(info->description), "%s", ggml_backend_dev_description(dev));
    info->type = (int)ggml_backend_dev_type(dev);
    info->has_buffer = ggml_backend_dev_buffer_type(dev) != nullptr;
    size_t free_mem = 0, total_mem = 0;
    ggml_backend_dev_memory(dev, &free_mem, &total_mem);
    info->free_memory = free_mem;
    info->total_memory = total_mem;
    return true;
}

const char* llama_wrapper_ffn_exps_regex() {
    return LLM_FFN_EXPS_REGEX;
}

// Get runtime information about model and context
void llama_wrapper_get_runtime_info(void* model, void* ctx, const char* kv_cache_type, llama_wrapper_runtime_info* info) {
    if (!model || !info) return;

    auto model_wrapper = static_cast<llama_wrapper_model_t*>(model);

    // Get layer counts (llama.cpp uses singular "layer" not "layers")
    info->total_layers = llama_model_n_layer(model_wrapper->model);
    // GPU layers loaded is minimum of requested and total layers
    // (can't load more layers than the model has)
    info->gpu_layers = std::min(model_wrapper->n_gpu_layers, info->total_layers);

    if (ctx) {
        auto ctx_wrapper = static_cast<llama_wrapper_context_t*>(ctx);
        info->n_ctx = llama_n_ctx(ctx_wrapper->ctx);
        info->n_batch = llama_n_batch(ctx_wrapper->ctx);

        // Calculate KV cache size properly accounting for GQA/MQA
        // Formula: 2 * n_ctx * (head_dim * n_head_kv) * n_layers * bytes_per_element
        int n_embd = llama_model_n_embd(model_wrapper->model);
        int n_head = llama_model_n_head(model_wrapper->model);
        int n_head_kv = llama_model_n_head_kv(model_wrapper->model);
        int head_dim = n_embd / n_head;

        // Determine element size based on quantization type
        float bytes_per_element = 2.0f;  // Default f16

        if (kv_cache_type) {
            std::string cache_type(kv_cache_type);
            if (cache_type == "f16") {
                bytes_per_element = 2.0f;
            } else if (cache_type == "q8_0") {
                bytes_per_element = 1.125f;  // ~1 byte + overhead
            } else if (cache_type == "q4_0") {
                bytes_per_element = 0.625f;  // ~0.5 bytes + overhead
            }
        }

        // K and V cache: n_ctx * head_dim * n_head_kv * 2 (K+V) * n_layers * element_size
        long long cache_bytes = (long long)info->n_ctx * head_dim * n_head_kv * 2LL * info->total_layers * bytes_per_element;
        info->kv_cache_size_mb = cache_bytes / (1024 * 1024);
    } else {
        // No context - use defaults or zeros
        info->n_ctx = 0;
        info->n_batch = 0;
        info->kv_cache_size_mb = 0;
    }
}

} // extern "C"
