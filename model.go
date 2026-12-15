package llama

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

/*
#cgo CFLAGS: -I./llama.cpp -I./ -I./llama.cpp/ggml/include -I./llama.cpp/include -I./llama.cpp/common -I./llama.cpp/vendor
#cgo CPPFLAGS: -I./llama.cpp -I./ -I./llama.cpp/ggml/include -I./llama.cpp/include -I./llama.cpp/common -I./llama.cpp/vendor
#include "wrapper.h"
#include <stdlib.h>

// Helper function to get the address of the Go progress callback
extern bool goProgressCallback(float progress, void* user_data);

static inline llama_progress_callback_wrapper get_go_progress_callback() {
	return (llama_progress_callback_wrapper)goProgressCallback;
}
*/
import "C"

func init() {
	// Initialise llama.cpp logging based on LLAMA_LOG environment variable
	C.llama_wrapper_init_logging()
}

// Progress callback registry for Go callbacks
var (
	progressCallbackRegistry sync.Map
	progressCallbackCounter  uintptr
	progressCallbackMutex    sync.Mutex
)

// InitLogging (re)initializes llama.cpp logging system based on LLAMA_LOG environment variable.
//
// This function is called automatically when the package loads, but can be called again
// to reconfigure logging after changing the LLAMA_LOG environment variable.
//
// Supported LLAMA_LOG values:
//   - "none" - No logging
//   - "error" - Only errors
//   - "warn" - Warnings and errors (recommended for production)
//   - "info" - Informational messages (default)
//   - "debug" - Verbose debug output
//
// Example:
//
//	os.Setenv("LLAMA_LOG", "warn")  // Quiet mode
//	llama.InitLogging()             // Apply the change
func InitLogging() {
	C.llama_wrapper_init_logging()
}

// Model represents loaded model weights.
//
// Model instances are thread-safe and can be used to create multiple execution
// contexts with different configurations. The model owns the weights in memory
// but doesn't perform inference directly - use NewContext() to create execution
// contexts.
//
// Resources are automatically freed via finaliser, but explicit Close() is
// recommended for deterministic cleanup:
//
//	model, _ := llama.LoadModel("model.gguf")
//	defer model.Close()
//
// Note: Calling methods after Close() returns an error.
type Model struct {
	modelPtr           unsafe.Pointer // llama_wrapper_model_t* (weights only)
	mu                 sync.RWMutex
	closed             bool
	chatTemplates      unsafe.Pointer // cached common_chat_templates*
	ProgressCallbackID uintptr        // Internal ID for progress callback cleanup (for testing)
}

// Config types are defined in types.go

// LoadModel loads a GGUF model from the specified path.
//
// The path must point to a valid GGUF format model file. Legacy GGML formats
// are not supported. The function applies the provided options using the
// functional options pattern, with sensible defaults if none are specified.
//
// Resources are managed automatically via finaliser, but explicit cleanup with
// Close() is recommended for deterministic resource management:
//
//	model, err := llama.LoadModel("model.gguf")
//	if err != nil {
//	    return err
//	}
//	defer model.Close()
//
// Returns an error if the file doesn't exist, is not a valid GGUF model, or
// if model loading fails.
//
// Examples:
//
//	// Load with defaults
//	model, err := llama.LoadModel("model.gguf")
//
//	// Load with custom GPU configuration
//	model, err := llama.LoadModel("model.gguf",
//	    llama.WithGPULayers(35),
//	)
func LoadModel(path string, opts ...ModelOption) (*Model, error) {
	if path == "" {
		return nil, fmt.Errorf("Model path cannot be null")
	}

	// Start with defaults
	config := defaultModelConfig

	// Apply all options
	for _, opt := range opts {
		opt(&config)
	}

	// Convert Go config to C struct for model loading
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var cMainGPU *C.char
	if config.mainGPU != "" {
		cMainGPU = C.CString(config.mainGPU)
		defer C.free(unsafe.Pointer(cMainGPU))
	}

	var cMMProj *C.char
	if config.mmproj != "" {
		cMMProj = C.CString(config.mmproj)
		defer C.free(unsafe.Pointer(cMMProj))
	}

	var cTensorSplit *C.char
	if config.tensorSplit != "" {
		cTensorSplit = C.CString(config.tensorSplit)
		defer C.free(unsafe.Pointer(cTensorSplit))
	}

	// Expand the expert overrides into patterns, keeping the order the options were given
	var patterns, devices []string
	for _, o := range config.tensorOverrides {
		switch {
		case o.expertLayers < 0:
			patterns = append(patterns, C.GoString(C.llama_wrapper_ffn_exps_regex()))
			devices = append(devices, "CPU")
		case o.expertLayers > 0:
			for layer := range o.expertLayers {
				patterns = append(patterns, fmt.Sprintf(`blk\.%d%s`, layer, C.GoString(C.llama_wrapper_ffn_exps_regex())))
				devices = append(devices, "CPU")
			}
		default:
			patterns = append(patterns, o.pattern)
			devices = append(devices, o.device)
		}
	}
	var cPatterns, cDevices **C.char
	if len(patterns) > 0 {
		cPatternsArray := make([]*C.char, len(patterns))
		cDevicesArray := make([]*C.char, len(devices))
		for i := range patterns {
			cPatternsArray[i] = C.CString(patterns[i])
			cDevicesArray[i] = C.CString(devices[i])
		}
		defer func() {
			for i := range cPatternsArray {
				C.free(unsafe.Pointer(cPatternsArray[i]))
				C.free(unsafe.Pointer(cDevicesArray[i]))
			}
		}()
		cPatterns = (**C.char)(unsafe.Pointer(&cPatternsArray[0]))
		cDevices = (**C.char)(unsafe.Pointer(&cDevicesArray[0]))
	}

	params := C.llama_wrapper_model_params{
		n_ctx:                    0, // Not used for model loading
		n_batch:                  0, // Not used for model loading
		n_ubatch:                 0, // Not used for model loading
		n_gpu_layers:             C.int(config.gpuLayers),
		n_threads:                0, // Not used for model loading
		n_threads_batch:          0, // Not used for model loading
		n_parallel:               0, // Not used for model loading
		f16_memory:               false,
		mlock:                    C.bool(config.mlock),
		mmap:                     C.bool(config.mmap),
		load_mtp:                 C.bool(config.mtpHead),
		mmproj:                   cMMProj,
		image_min_tokens:         C.int(config.imageMinTokens),
		image_max_tokens:         C.int(config.imageMaxTokens),
		embeddings:               false,
		main_gpu:                 cMainGPU,
		tensor_split:             cTensorSplit,
		tensor_override_patterns: cPatterns,
		tensor_override_devices:  cDevices,
		n_tensor_overrides:       C.int(len(patterns)),
		kv_cache_type:            nil,
		flash_attn:               nil,
	}

	// Configure progress callback if requested
	var callbackID uintptr
	var idPtr *uintptr
	if config.progressCallback != nil {
		progressCallbackMutex.Lock()
		progressCallbackCounter++
		callbackID = progressCallbackCounter
		progressCallbackMutex.Unlock()

		progressCallbackRegistry.Store(callbackID, config.progressCallback)

		// Set C callback (using helper function to get the function pointer)
		params.progress_callback = C.get_go_progress_callback()
		// Allocate the ID on the heap so the pointer is valid for checkptr.
		// The C side passes this back as-is; we dereference in goProgressCallback.
		idPtr = new(uintptr)
		*idPtr = callbackID
		params.progress_callback_user_data = unsafe.Pointer(idPtr)
	} else if config.disableProgressCallback {
		params.disable_progress_callback = C.bool(true)
	}

	// Load model (weights only)
	modelPtr, errMsg := withLastError(func() unsafe.Pointer {
		return C.llama_wrapper_model_load(cPath, params)
	})
	runtime.KeepAlive(idPtr)
	if modelPtr == nil {
		// Clean up callback registry on failure
		if callbackID != 0 {
			progressCallbackRegistry.Delete(callbackID)
		}
		return nil, fmt.Errorf("failed to load model: %s", errMsg)
	}

	model := &Model{
		modelPtr:           modelPtr,
		ProgressCallbackID: callbackID,
	}

	// Set finaliser to ensure cleanup
	runtime.SetFinalizer(model, (*Model).Close)

	return model, nil
}

// NewContext creates a new execution context from this model.
//
// This method creates an execution context with the specified configuration.
// Multiple contexts can be created from the same model to handle different
// use cases (e.g., small context for tokenization, large context for generation).
//
// Each context maintains its own KV cache and state. For concurrent inference,
// create multiple contexts from the same model - this is VRAM efficient since
// contexts share the model weights (e.g., 7GB model + 100MB per context).
//
// Thread safety: Model is thread-safe, but each Context is not. Use one context
// per goroutine for concurrent inference.
//
// See also: Context.Generate, Context.Chat for inference operations.
//
// Example:
//
//	// Load model once
//	model, _ := llama.LoadModel("model.gguf", llama.WithGPULayers(-1))
//	defer model.Close()
//
//	// Create context for tokenization
//	tokCtx, _ := model.NewContext(
//	    llama.WithContext(512),
//	    llama.WithKVCacheType("f16"),
//	)
//	defer tokCtx.Close()
//
//	// Create context for generation
//	genCtx, _ := model.NewContext(
//	    llama.WithContext(8192),
//	    llama.WithKVCacheType("q8_0"),
//	)
//	defer genCtx.Close()
func (m *Model) NewContext(opts ...ContextOption) (*Context, error) {
	m.mu.RLock()
	if m.closed {
		m.mu.RUnlock()
		return nil, fmt.Errorf("model is closed")
	}
	modelPtr := m.modelPtr
	m.mu.RUnlock()

	// Start with default context config
	config := defaultContextConfig

	// Apply all options
	for _, opt := range opts {
		opt(&config)
	}
	if config.err != nil {
		return nil, config.err
	}

	// Embedding contexts default to 8 sequences for batch embeddings, unless
	// WithParallel set a value
	nParallel := 1
	if config.nParallel != nil {
		nParallel = *config.nParallel
	} else if config.embeddings {
		nParallel = 8
	}

	// Query model's native context if user didn't specify
	if config.contextSize == 0 {
		nativeContext := int(C.llama_wrapper_get_model_context_length(modelPtr))
		config.contextSize = nativeContext
	}

	// Optimisation: clamp batch size to context size
	if config.batchSize > config.contextSize {
		config.batchSize = config.contextSize
	}

	drafters := 0
	for _, set := range []bool{config.draftModel != nil, config.mtp, config.mtpModel != nil} {
		if set {
			drafters++
		}
	}
	if drafters > 1 {
		return nil, fmt.Errorf("use only one of WithDraft, WithMTP and WithMTPModel")
	}

	// A separate MTP head runs as the draft model, in an MTP context
	if config.mtpModel != nil {
		config.draftModel = config.mtpModel
		config.mtp = true
	}

	// The draft model is held open by the caller; check it now so a closed
	// one fails here rather than inside llama.cpp
	var draftPtr unsafe.Pointer
	if config.draftModel != nil {
		config.draftModel.mu.RLock()
		draftClosed := config.draftModel.closed
		draftPtr = config.draftModel.modelPtr
		config.draftModel.mu.RUnlock()
		if draftClosed {
			return nil, fmt.Errorf("draft model is closed")
		}
	}

	// Convert Go config to C struct for context creation
	var cKVCacheType *C.char
	if config.kvCacheType != "" {
		cKVCacheType = C.CString(config.kvCacheType)
		defer C.free(unsafe.Pointer(cKVCacheType))
	}

	var cFlashAttn *C.char
	if config.flashAttn != "" {
		cFlashAttn = C.CString(config.flashAttn)
		defer C.free(unsafe.Pointer(cFlashAttn))
	}

	var cRopeScaling *C.char
	if config.ropeScaling != "" {
		cRopeScaling = C.CString(config.ropeScaling)
		defer C.free(unsafe.Pointer(cRopeScaling))
	}

	params := C.llama_wrapper_model_params{
		n_ctx:              C.int(config.contextSize),
		n_batch:            C.int(config.batchSize),
		n_ubatch:           C.int(config.uBatchSize),
		n_gpu_layers:       0, // Not used for context creation (model already loaded)
		n_threads:          C.int(config.threads),
		n_threads_batch:    C.int(config.threadsBatch),
		n_parallel:         C.int(nParallel),
		f16_memory:         C.bool(config.f16Memory),
		mlock:              false, // Not used for context creation
		mmap:               false, // Not used for context creation
		embeddings:         C.bool(config.embeddings),
		swa_full:           C.bool(config.swaFull),
		draft_model:        draftPtr,
		mtp:                C.bool(config.mtp),
		n_spec_synth_rates: C.int(len(config.specSynthRates)),
		n_draft:            C.int(config.draftTokens),
		main_gpu:           nil, // Not used for context creation
		tensor_split:       nil, // Not used for context creation
		kv_cache_type:      cKVCacheType,
		flash_attn:         cFlashAttn,

		rope_scaling_type: cRopeScaling,
	}
	setRopeOverrides(&params, &config)
	if len(config.specSynthRates) > 0 {
		cRates := make([]C.double, len(config.specSynthRates))
		for i, rate := range config.specSynthRates {
			cRates[i] = C.double(rate)
		}
		params.spec_synth_rates = &cRates[0]
	}

	// Create context
	ctxPtr, errMsg := withLastError(func() unsafe.Pointer {
		return C.llama_wrapper_context_create(modelPtr, params)
	})
	if ctxPtr == nil {
		return nil, fmt.Errorf("failed to create context: %s", errMsg)
	}

	ctx := &Context{
		contextPtr: ctxPtr,
		model:      m,
		config:     config,
	}

	// Set finaliser to ensure cleanup
	runtime.SetFinalizer(ctx, (*Context).Close)

	return ctx, nil
}

// Close frees the model and its associated resources.
//
// This method is idempotent - multiple calls are safe and subsequent calls
// return immediately without error.
//
// After Close() is called, all other methods return an error. The method uses
// a write lock to prevent concurrent operations during cleanup.
//
// Example:
//
//	model, _ := llama.LoadModel("model.gguf")
//	defer model.Close()
func (m *Model) Close() error {
	m.mu.Lock() // Write lock to block all operations
	defer m.mu.Unlock()

	if m.closed {
		return nil
	}

	// Remove finaliser FIRST to prevent race with GC
	runtime.SetFinalizer(m, nil)

	// Clean up progress callback registry
	if m.ProgressCallbackID != 0 {
		progressCallbackRegistry.Delete(m.ProgressCallbackID)
		m.ProgressCallbackID = 0
	}

	// Free chat templates if cached
	if m.chatTemplates != nil {
		C.llama_wrapper_chat_templates_free(m.chatTemplates)
		m.chatTemplates = nil
	}

	// Free model
	if m.modelPtr != nil {
		C.llama_wrapper_model_free(m.modelPtr)
		m.modelPtr = nil
	}

	m.closed = true
	return nil
}

// ChatTemplate returns the chat template from the model's GGUF metadata.
//
// Returns an empty string if the model has no embedded chat template.
// Most modern instruction-tuned models include a template in their GGUF metadata
// that specifies how to format messages for that specific model.
//
// Example:
//
//	template := model.ChatTemplate()
//	if template == "" {
//	    // Model has no template - user must provide one
//	}
func (m *Model) ChatTemplate() string {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if m.closed {
		return ""
	}

	// Call C function to get template from model metadata
	cTemplate := C.llama_wrapper_get_chat_template(m.modelPtr)
	if cTemplate == nil {
		return ""
	}

	return C.GoString(cTemplate)
}

// FormatChatPrompt formats chat messages using the model's chat template.
//
// This method applies the chat template to the provided messages and returns
// the resulting prompt string without performing generation. Useful for:
//   - Debugging what will be sent to the model
//   - Pre-computing prompts for caching
//   - Understanding how the template formats conversations
//
// The template priority is: opts.ChatTemplate > model's GGUF template > error.
//
// See also: Context.Chat for performing chat completion with generation.
//
// Example:
//
//	messages := []llama.ChatMessage{
//	    {Role: "system", Content: "You are helpful."},
//	    {Role: "user", Content: "Hello"},
//	}
//	prompt, err := model.FormatChatPrompt(messages, llama.ChatOptions{})
//	fmt.Println("Formatted prompt:", prompt)
func (m *Model) FormatChatPrompt(messages []ChatMessage, opts ChatOptions) (string, error) {
	m.mu.RLock()
	closed := m.closed
	m.mu.RUnlock()
	if closed {
		return "", fmt.Errorf("model is closed")
	}

	// Render the same way as Chat/ChatStream
	session, err := newChatSession(m, messages, opts, opts.ReasoningFormat)
	if err != nil {
		return "", err
	}
	defer session.close()

	return session.prompt(), nil
}

// SupportsVision reports whether the model was loaded with a multimodal
// projector (WithMMProj) that reads images.
func (m *Model) SupportsVision() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return !m.closed && bool(C.llama_wrapper_model_supports_vision(m.modelPtr))
}

// SupportsAudio reports whether the model was loaded with a multimodal
// projector (WithMMProj) that reads audio.
func (m *Model) SupportsAudio() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return !m.closed && bool(C.llama_wrapper_model_supports_audio(m.modelPtr))
}

// MediaMarker returns the text that places a media item in a prompt for this
// model, or "" without a multimodal projector. As in llama.cpp's server, it's
// random for each process, so text from users can't place media, unless the
// LLAMA_MEDIA_MARKER environment variable pins it.
//
// Example:
//
//	prompt := "Compare " + model.MediaMarker() + " with " + model.MediaMarker()
//	text, err := ctx.Generate(prompt, llama.WithMedia(first, second))
func (m *Model) MediaMarker() string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.closed {
		return ""
	}
	if marker := C.llama_wrapper_model_media_marker(m.modelPtr); marker != nil {
		return C.GoString(marker)
	}
	return ""
}

// HasMTPHead reports whether the model file holds a built-in multi-token
// prediction (MTP) head, which WithMTPHead loads and WithMTP speculates with.
func (m *Model) HasMTPHead() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.closed {
		return false
	}
	return bool(C.llama_wrapper_model_has_mtp_head(m.modelPtr))
}

// SupportsThinking reports whether the model's chat template supports
// reasoning, so that ChatOptions.EnableThinking switches it on and off and
// thinking can be separated into ReasoningContent.
//
// Example:
//
//	if ok, _ := model.SupportsThinking(); ok {
//	    opts.EnableThinking = llama.Bool(true)
//	}
func (m *Model) SupportsThinking() (bool, error) {
	templates, err := m.getChatTemplates()
	if err != nil {
		return false, err
	}

	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.closed {
		return false, fmt.Errorf("model is closed")
	}

	support, errMsg := withLastError(func() C.int {
		return C.llama_wrapper_chat_templates_support_thinking(templates)
	})
	switch support {
	case 1:
		return true, nil
	case 0:
		return false, nil
	default:
		return false, fmt.Errorf("%s", errMsg)
	}
}

// getChatTemplates returns the model's chat templates, loading them on first use.
func (m *Model) getChatTemplates() (unsafe.Pointer, error) {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.closed {
		return nil, fmt.Errorf("model is closed")
	}
	if m.chatTemplates == nil {
		templates, errMsg := withLastError(func() unsafe.Pointer {
			return C.llama_wrapper_chat_templates_init(m.modelPtr, nil)
		})
		if templates == nil {
			return nil, fmt.Errorf("failed to load chat template: %s", errMsg)
		}
		m.chatTemplates = templates
	}

	return m.chatTemplates, nil
}

// setRopeOverrides copies the numeric RoPE/YaRN options that were set into
// params, flagging each in rope_overrides so the wrapper leaves the rest at the
// model's values.
func setRopeOverrides(params *C.llama_wrapper_model_params, config *contextConfig) {
	floats := []struct {
		value *float32
		dst   *C.float
		bit   C.uint
	}{
		{config.ropeFreqBase, &params.rope_freq_base, C.LLAMA_WRAPPER_ROPE_FREQ_BASE},
		{config.ropeFreqScale, &params.rope_freq_scale, C.LLAMA_WRAPPER_ROPE_FREQ_SCALE},
		{config.yarnExtFactor, &params.yarn_ext_factor, C.LLAMA_WRAPPER_YARN_EXT_FACTOR},
		{config.yarnAttnFactor, &params.yarn_attn_factor, C.LLAMA_WRAPPER_YARN_ATTN_FACTOR},
		{config.yarnBetaFast, &params.yarn_beta_fast, C.LLAMA_WRAPPER_YARN_BETA_FAST},
		{config.yarnBetaSlow, &params.yarn_beta_slow, C.LLAMA_WRAPPER_YARN_BETA_SLOW},
	}
	for _, f := range floats {
		if f.value != nil {
			*f.dst = C.float(*f.value)
			params.rope_overrides |= f.bit
		}
	}
	if config.yarnOrigCtx != nil {
		params.yarn_orig_ctx = C.uint(*config.yarnOrigCtx)
		params.rope_overrides |= C.LLAMA_WRAPPER_YARN_ORIG_CTX
	}
}
