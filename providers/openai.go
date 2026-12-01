// Package providers implements LLM provider interfaces and implementations.
package providers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"strings"

	"github.com/teilomillet/gollm/config"
	"github.com/teilomillet/gollm/types"
	"github.com/teilomillet/gollm/utils"
)

// OpenAIProvider implements the Provider interface for OpenAI's API.
// It supports GPT models and provides access to OpenAI's language model capabilities,
// including function calling, JSON mode, and structured output validation.
type OpenAIProvider struct {
	apiKey       string                 // API key for authentication
	model        string                 // Model identifier (e.g., "gpt-4", "gpt-4o-mini")
	extraHeaders map[string]string      // Additional HTTP headers
	options      map[string]interface{} // Model-specific options
	logger       utils.Logger           // Logger instance
	// systemRole is the role for the system prompt message: "developer" for
	// OpenAI; compat endpoints that reject it (Google, DeepSeek) set "system".
	systemRole string
	// samplingParams bounds which sampling parameters reach the wire, and is set only
	// by the compat endpoints embedding this provider: filterToOpenAIChatParams skips
	// their models, so nothing else stops a parameter their API rejects.
	samplingParams map[string]bool
	// samplingScope labels samplingParams in debug output; method promotion would
	// otherwise report "openai" from inside an embedding provider.
	samplingScope string
	// schemaKeywords bounds which JSON Schema keywords a strict schema keeps, and is set only by
	// the compat endpoints embedding this provider. Nil means OpenAI's (strictSchemaKeywords).
	schemaKeywords map[string]bool
}

// applyCompatSamplingLimits drops sampling parameters an embedding compat endpoint
// does not accept. A no-op on OpenAI itself, which filterToOpenAIChatParams covers.
func (p *OpenAIProvider) applyCompatSamplingLimits(request map[string]interface{}) {
	if p.samplingParams == nil {
		return
	}
	stripUnsupportedSampling(request, p.samplingParams, p.samplingScope, p.logger)
}

// systemMessageRole returns the role to use for the system prompt message,
// defaulting to "developer" when unset.
func (p *OpenAIProvider) systemMessageRole() string {
	if p.systemRole == "" {
		return "developer"
	}
	return p.systemRole
}

// NewOpenAIProvider creates a new OpenAI provider instance.
// It initializes the provider with the given API key, model, and optional headers.
//
// Parameters:
//   - apiKey: OpenAI API key for authentication
//   - model: The model to use (e.g., "gpt-4", "gpt-3.5-turbo")
//   - extraHeaders: Additional HTTP headers for requests
//
// Returns:
//   - A configured OpenAI Provider instance
func NewOpenAIProvider(apiKey, model string, extraHeaders map[string]string) Provider {
	if extraHeaders == nil {
		extraHeaders = make(map[string]string)
	}
	return &OpenAIProvider{
		apiKey:       apiKey,
		model:        model,
		extraHeaders: extraHeaders,
		options:      make(map[string]interface{}),
		logger:       utils.NewLogger(utils.LogLevelInfo),
		systemRole:   "developer",
	}
}

// SetLogger configures the logger for the OpenAI provider.
// This is used for debugging and monitoring API interactions.
func (p *OpenAIProvider) SetLogger(logger utils.Logger) {
	p.logger = logger
}

// needsMaxCompletionTokens checks if the model requires max_completion_tokens instead of max_tokens.
//
// It delegates to the shared predicate rather than matching substrings. The substring form this
// replaced classified by "o" prefix and "-o"/"-5" anywhere in the id, which is true of model names
// that have nothing to do with the o-series or GPT-5 — and the two predicates disagreeing about the
// same model is how a request ends up with both max_tokens and max_completion_tokens, or neither.
func (p *OpenAIProvider) needsMaxCompletionTokens() bool {
	return modelNeedsMaxCompletionTokens(p.model)
}

// needsReasoningEffort reports whether the model accepts reasoning_effort: the o-series (except
// o1-mini), codex-mini, and the GPT-5 family do; GPT-4o/4.1 and the non-reasoning gpt-5-chat
// variants do not. See modelNeedsReasoningEffort for the authoritative rule.
func (p *OpenAIProvider) needsReasoningEffort() bool {
	return modelNeedsReasoningEffort(p.model)
}

// needsVerbosity reports whether the model accepts the verbosity parameter (GPT-5 only).
func (p *OpenAIProvider) needsVerbosity() bool {
	return modelSupportsVerbosity(p.model)
}

func (p *OpenAIProvider) needsNoTemperature() bool {
	return modelNeedsNoTemperature(p.model)
}

// modelNeedsNoTemperature checks if a given model doesn't support temperature.
// All o-series reasoning models (o1, o3, o4-mini, etc.) reject temperature.
// GPT-5 and GPT-6 family models also don't support temperature.
func modelNeedsNoTemperature(model string) bool {
	return isOSeriesModel(model) || isGPT5Model(model) || isGPT6OrLaterModel(model)
}

func (p *OpenAIProvider) needsNoToolChoice() bool {
	return modelNeedsNoToolChoice(p.model)
}

// modelNeedsNoToolChoice checks if a given model doesn't support tool_choice.
//
// Only the first-generation o1 preview models lack it. Every current reasoning model — o3,
// o3-mini, o4-mini, codex-mini and the whole GPT-5 family — supports tools and tool_choice,
// and GPT-5 extends it further (several tools may be named under one tool_choice). Treating
// them as unsupported silently downgraded tool_choice:"required" to auto, which produces a
// plausible response instead of an error and so goes unnoticed.
//
// What the o-series genuinely lacks is parallel tool calls; see modelNeedsNoParallelToolCalls.
func modelNeedsNoToolChoice(model string) bool {
	return strings.HasPrefix(model, "o1-preview") || strings.HasPrefix(model, "o1-mini")
}

// modelNeedsNoParallelToolCalls reports whether parallel_tool_calls must be withheld. No
// o-series model and not codex-mini support it. GPT-5 does, except when reasoning_effort is
// "minimal", so the effort in play is part of the question.
func modelNeedsNoParallelToolCalls(model string, opts map[string]interface{}) bool {
	if isOSeriesModel(model) || isCodexMiniModel(model) {
		return true
	}
	if effort, ok := optionString(opts["reasoning_effort"]); ok && effort == string(types.ReasoningEffortMinimal) {
		return isGPT5Model(model)
	}
	return false
}

// SetOption sets a specific option for the OpenAI provider.
// Supported options include:
//   - temperature: Controls randomness (0.0 to 2.0)
//   - max_tokens: Maximum tokens in the response (automatically converted to max_completion_tokens for "o" models)
//   - top_p: Nucleus sampling parameter
//   - frequency_penalty: Repetition reduction
//   - presence_penalty: Topic steering
//   - seed: Deterministic sampling seed
func (p *OpenAIProvider) SetOption(key string, value interface{}) {
	// Handle max_tokens conversion for "o" models
	if key == "max_tokens" {
		if p.needsMaxCompletionTokens() {
			// For models requiring max_completion_tokens, use that instead
			key = "max_completion_tokens"
			// Delete max_tokens if it was previously set
			delete(p.options, "max_tokens")
		} else {
			// For models using max_tokens, make sure max_completion_tokens is not set
			delete(p.options, "max_completion_tokens")
		}
	} else if key == "max_completion_tokens" {
		// If explicitly setting max_completion_tokens, remove max_tokens to avoid conflicts
		delete(p.options, "max_tokens")
	}

	// reasoning_effort: drop it for models that don't take the parameter, and clamp the level
	// for those that do — the accepted set varies by GPT-5 minor version.
	if key == "reasoning_effort" {
		str, ok := optionString(value)
		if !ok {
			delete(p.options, "reasoning_effort")
			return
		}
		normalized, ok := normalizeOpenAIReasoningEffort(p.model, str)
		if !ok {
			delete(p.options, "reasoning_effort")
			return
		}
		value = normalized
	}

	// verbosity is GPT-5-only, and only accepts low/medium/high. Anything else would be
	// rejected for the whole request, so drop it here rather than send it.
	if key == "verbosity" {
		staged := map[string]interface{}{"verbosity": value}
		applyOpenAIVerbosity(p.model, staged)
		kept, ok := staged["verbosity"]
		if !ok {
			delete(p.options, "verbosity")
			return
		}
		value = kept
	}

	// Reasoning models reject the whole sampling family; refuse to store any of it rather
	// than let it reach a request.
	if isOpenAIFamilyModel(p.model) && p.needsNoTemperature() {
		for _, unsupported := range reasoningUnsupportedParams {
			if key == unsupported {
				delete(p.options, key)
				return
			}
		}
	}

	p.options[key] = value
	p.logger.Debug("Option set", "key", key, "value", value)
}

// SetDefaultOptions configures standard options from the global configuration.
//
// Forwards the sampling parameters /v1/chat/completions accepts; see
// openAIChatSamplingParams. MinP, TopK, RepeatPenalty, RepeatLastN, Mirostat,
// MirostatEta, MirostatTau and TfsZ are deliberately absent: OpenAI takes none of
// them on either endpoint. SetOption drops the whole sampling family for reasoning
// models.
func (p *OpenAIProvider) SetDefaultOptions(config *config.Config) {
	applySamplingDefaults(p, config, openAIChatSamplingParams)
	p.logger.Debug("Default options set", "temperature", config.Temperature, "max_tokens", config.MaxTokens, "top_p", config.TopP, "seed", config.Seed)
}

// Name returns "openai" as the provider identifier.
func (p *OpenAIProvider) Name() string {
	return "openai"
}

// Endpoint returns the OpenAI API endpoint URL.
// For API version 1, this is "https://api.openai.com/v1/chat/completions".
func (p *OpenAIProvider) Endpoint() string {
	return "https://api.openai.com/v1/chat/completions"
}

// SupportsJSONSchema indicates that OpenAI supports native JSON schema validation
// through its function calling and JSON mode capabilities.
func (p *OpenAIProvider) SupportsJSONSchema() bool {
	return true
}

// Headers returns the required HTTP headers for OpenAI API requests.
// This includes:
//   - Authorization: Bearer token using the API key
//   - Content-Type: application/json
//   - Any additional headers specified via SetExtraHeaders
func (p *OpenAIProvider) Headers() map[string]string {
	headers := map[string]string{
		"Content-Type":  "application/json",
		"Authorization": "Bearer " + p.apiKey,
	}

	for key, value := range p.extraHeaders {
		headers[key] = value
	}

	p.logger.Debug("Headers prepared", "headers", utils.RedactHeaders(headers))
	return headers
}

// PrepareRequest creates the request body for an OpenAI API call.
// It handles:
//   - Message formatting
//   - System messages
//   - Function/tool definitions
//   - Model-specific options
//   - Web search tool handling (automatically switches to search models and filters tools)
//
// Note: When web_search tools are detected, this function:
//  1. Automatically switches to an appropriate search model variant (e.g., gpt-4o-search-preview)
//  2. Filters out web_search tools from the tools array (they are NOT passed to the API)
//  3. Search models have built-in search capabilities and don't accept web_search as a tool type
//
// Parameters:
//   - prompt: The input text or conversation
//   - options: Additional parameters for the request
//
// Returns:
//   - Serialized JSON request body
//   - Any error encountered during preparation
func (p *OpenAIProvider) PrepareRequest(prompt string, options map[string]interface{}) ([]byte, error) {
	// Most GPT-6 models take function tools on /v1/responses only; see openai_shared.go.
	if err := checkOpenAIChatToolSupport(p.model, options); err != nil {
		return nil, err
	}
	request := map[string]interface{}{
		"model":    p.model,
		"messages": []map[string]interface{}{},
	}

	// Handle system prompt as developer message
	if systemPrompt, ok := options["system_prompt"].(string); ok && systemPrompt != "" {
		request["messages"] = append(request["messages"].([]map[string]interface{}), map[string]interface{}{
			"role":    p.systemMessageRole(),
			"content": systemPrompt,
		})
	}

	// Check if we have images to include
	images, hasImages := options["images"].([]types.ContentPart)

	// Add user message (with or without images)
	if hasImages && len(images) > 0 {
		// Build multimodal content array using shared helper
		content := []map[string]interface{}{
			{"type": "text", "text": prompt},
		}
		content = append(content, ConvertImagesToOpenAIContent(images)...)
		request["messages"] = append(request["messages"].([]map[string]interface{}), map[string]interface{}{
			"role":    "user",
			"content": content,
		})
	} else {
		// Simple text-only message
		request["messages"] = append(request["messages"].([]map[string]interface{}), map[string]interface{}{
			"role":    "user",
			"content": prompt,
		})
	}

	// Handle tools
	if tools, ok := options["tools"].([]utils.Tool); ok && len(tools) > 0 {
		// Filter out web_search tools - OpenAI doesn't support them
		openAITools := []map[string]interface{}{}
		for _, tool := range tools {
			// Skip web_search tools - OpenAI doesn't support them
			if tool.Type == "web_search" {
				p.logger.Debug("Skipping web_search tool - OpenAI doesn't support web_search")
				continue
			}

			// Handle regular function tools
			if strictTools, _ := options["strict_tools"].(bool); !strictTools {
				openAITools = append(openAITools, map[string]interface{}{
					"type": "function",
					"function": map[string]interface{}{
						"name":        tool.Function.Name,
						"description": tool.Function.Description,
						"parameters":  tool.Function.Parameters,
					},
				})
			} else {
				openAITools = append(openAITools, map[string]interface{}{
					"type": "function",
					"function": map[string]interface{}{
						"name":        tool.Function.Name,
						"description": tool.Function.Description,
						"parameters":  tool.Function.Parameters,
						"strict":      true, // Chat Completions reads it here; beside "function" it's silently ignored
					},
				})
			}
		}

		// Only add tools to request if we have any non-web_search tools
		if len(openAITools) > 0 {
			request["tools"] = openAITools

			// Handle tool_choice (only if model supports it and we have tools)
			if toolChoice, ok := options["tool_choice"].(string); ok && !p.needsNoToolChoice() {
				request["tool_choice"] = toolChoice
			}
		}
	}

	// Create a merged copy of options to handle token parameters properly
	mergedOptions := make(map[string]interface{})

	// First add options from provider (p.options). Exclude the same control/meta
	// keys as the per-call loop below so provider-level defaults can't leak them
	// into the body (e.g. a top-level strict_tools or images 400s the request).
	for k, v := range p.options {
		if k != "tools" && k != "tool_choice" && k != "strict_tools" && k != "system_prompt" && k != "images" {
			mergedOptions[k] = v
		}
	}

	// Then add options from the function parameters (may override provider options)
	for k, v := range options {
		if k != "tools" && k != "tool_choice" && k != "strict_tools" && k != "system_prompt" && k != "images" {
			mergedOptions[k] = v
		}
	}

	// Handle max_tokens/max_completion_tokens conflict
	// For models that need max_completion_tokens, ensure we use that and not max_tokens
	if p.needsMaxCompletionTokens() {
		if _, hasMaxTokens := mergedOptions["max_tokens"]; hasMaxTokens {
			// Move max_tokens value to max_completion_tokens
			mergedOptions["max_completion_tokens"] = mergedOptions["max_tokens"]
			delete(mergedOptions, "max_tokens")
		}
	} else {
		// For other models, ensure we use max_tokens and not max_completion_tokens
		if _, hasMaxCompletionTokens := mergedOptions["max_completion_tokens"]; hasMaxCompletionTokens {
			// Move max_completion_tokens value to max_tokens
			mergedOptions["max_tokens"] = mergedOptions["max_completion_tokens"]
			delete(mergedOptions, "max_completion_tokens")
		}
	}

	// Handle reasoning_effort: dropped for models that don't take it, and clamped to a level
	// the rest actually accept — "xhigh" and "max" exist only on the newest GPT-5 models.
	applyOpenAIReasoningEffort(p.model, mergedOptions)
	// gpt-5.4+ reject function tools combined with reasoning here; see openai_shared.go.
	applyOpenAIToolReasoningCarveOut(p.model, mergedOptions, options, p.logger)
	// Only parameters this endpoint accepts; see openai_params.go.
	filterToOpenAIChatParams(p.model, mergedOptions, p.logger)
	// And, for an embedding compat endpoint, its own sampling set.
	p.applyCompatSamplingLimits(mergedOptions)

	// Chat Completions takes verbosity at the top level (unlike the Responses API, which
	// nests it under text), but only GPT-5 reasoning models accept it at all.
	applyOpenAIVerbosity(p.model, mergedOptions)

	// parallel_tool_calls is unsupported on the o-series, and on GPT-5 at minimal effort.
	if modelNeedsNoParallelToolCalls(p.model, mergedOptions) {
		delete(mergedOptions, "parallel_tool_calls")
	}

	// Reasoning models reject top_p, the penalties and the logprobs family as well as
	// temperature; any one of them fails the whole request.
	stripUnsupportedReasoningParams(p.model, mergedOptions)

	// Remove tool_choice from request if model doesn't support it
	if p.needsNoToolChoice() {
		delete(request, "tool_choice")
	}

	// Add merged options to the request
	for k, v := range mergedOptions {
		request[k] = v
	}

	return json.Marshal(request)
}

// PrepareRequestWithSchema creates a request that includes JSON schema validation.
// This uses OpenAI's function calling feature to enforce response structure.
//
// Parameters:
//   - prompt: The input text or conversation
//   - options: Additional request parameters
//   - schema: JSON schema for response validation
//
// Returns:
//   - Serialized JSON request body
//   - Any error encountered during preparation
func (p *OpenAIProvider) PrepareRequestWithSchema(prompt string, options map[string]interface{}, schema interface{}) ([]byte, error) {
	// Most GPT-6 models take function tools on /v1/responses only; see openai_shared.go.
	if err := checkOpenAIChatToolSupport(p.model, options); err != nil {
		return nil, err
	}
	p.logger.Debug("Preparing request with schema", "prompt", prompt, "schema", schema)

	// Normalize the schema to handle different input types (string, []byte, struct)
	schemaObj, err := normalizeSchema(schema)
	if err != nil {
		return nil, fmt.Errorf("failed to normalize schema: %w", err)
	}

	// Clean the schema for OpenAI by removing unsupported validation rules
	cleanSchema := cleanSchemaForOpenAI(schemaObj, strictSchemaKeywords(p.schemaKeywords, p.model))

	// Debug log the cleaned schema
	cleanSchemaJSON, _ := json.MarshalIndent(cleanSchema, "", "  ")
	p.logger.Debug("Cleaned schema for OpenAI", "schema", string(cleanSchemaJSON))

	request := map[string]interface{}{
		"model": p.model,
		"messages": []map[string]interface{}{
			{"role": "user", "content": prompt},
		},
		"response_format": map[string]interface{}{
			"type": "json_schema",
			"json_schema": map[string]interface{}{
				"name":   "structured_response",
				"schema": cleanSchema,
				"strict": true,
			},
		},
	}

	// Handle system prompt as system message
	if systemPrompt, ok := options["system_prompt"].(string); ok && systemPrompt != "" {
		request["messages"] = append([]map[string]interface{}{
			{"role": p.systemMessageRole(), "content": systemPrompt},
		}, request["messages"].([]map[string]interface{})...)
	}

	// Create a merged copy of options to handle token parameters properly
	mergedOptions := make(map[string]interface{})

	// First add options from provider (p.options)
	for k, v := range p.options {
		if k != "system_prompt" && k != "strict_tools" {
			mergedOptions[k] = v
		}
	}

	// Then add options from the function parameters (may override provider options)
	for k, v := range options {
		if k != "system_prompt" && k != "strict_tools" {
			mergedOptions[k] = v
		}
	}

	// This builder copies every merged option into the body, so tools set on the
	// provider reach the API as well as per-call ones; check those too.
	if err := checkOpenAIChatToolSupport(p.model, mergedOptions); err != nil {
		return nil, err
	}

	// Handle max_tokens/max_completion_tokens conflict
	// For models that need max_completion_tokens, ensure we use that and not max_tokens
	if p.needsMaxCompletionTokens() {
		if _, hasMaxTokens := mergedOptions["max_tokens"]; hasMaxTokens {
			// Move max_tokens value to max_completion_tokens
			mergedOptions["max_completion_tokens"] = mergedOptions["max_tokens"]
			delete(mergedOptions, "max_tokens")
		}
	} else {
		// For other models, ensure we use max_tokens and not max_completion_tokens
		if _, hasMaxCompletionTokens := mergedOptions["max_completion_tokens"]; hasMaxCompletionTokens {
			// Move max_completion_tokens value to max_tokens
			mergedOptions["max_tokens"] = mergedOptions["max_completion_tokens"]
			delete(mergedOptions, "max_completion_tokens")
		}
	}

	// Handle reasoning_effort: dropped for models that don't take it, and clamped to a level
	// the rest actually accept — "xhigh" and "max" exist only on the newest GPT-5 models.
	applyOpenAIReasoningEffort(p.model, mergedOptions)
	// gpt-5.4+ reject function tools combined with reasoning here; see openai_shared.go.
	applyOpenAIToolReasoningCarveOut(p.model, mergedOptions, options, p.logger)
	// Only parameters this endpoint accepts; see openai_params.go.
	filterToOpenAIChatParams(p.model, mergedOptions, p.logger)
	// And, for an embedding compat endpoint, its own sampling set.
	p.applyCompatSamplingLimits(mergedOptions)

	// Chat Completions takes verbosity at the top level (unlike the Responses API, which
	// nests it under text), but only GPT-5 reasoning models accept it at all.
	applyOpenAIVerbosity(p.model, mergedOptions)

	// parallel_tool_calls is unsupported on the o-series, and on GPT-5 at minimal effort.
	if modelNeedsNoParallelToolCalls(p.model, mergedOptions) {
		delete(mergedOptions, "parallel_tool_calls")
	}

	// Reasoning models reject top_p, the penalties and the logprobs family as well as
	// temperature; any one of them fails the whole request.
	stripUnsupportedReasoningParams(p.model, mergedOptions)

	// Add merged options to the request
	for k, v := range mergedOptions {
		request[k] = v
	}

	reqJSON, err := json.Marshal(request)
	if err != nil {
		p.logger.Error("Failed to marshal request with schema", "error", err)
		return nil, err
	}

	p.logger.Debug("Full request to OpenAI", "request", string(reqJSON))
	return reqJSON, nil
}

// baseSchemaKeywords are kept for any endpoint whose support for more is not documented: the
// structure, "enum", which strict mode enforces, and "description", which guides the model.
// "properties" and "items" are always kept and cleaned recursively. Fine-tuned OpenAI models and
// Gemini's OpenAI-compatible endpoint get these: Gemini enforces numeric bounds, but a value pushed
// past one can hang the request for minutes (tested 2026-11-10), so no value limit is sent to it.
var baseSchemaKeywords = map[string]bool{
	"type": true, "required": true, "enum": true, "description": true,
}

// openAISchemaKeywords adds the value limits OpenAI's strict mode enforces on its own models, per
// https://developers.openai.com/api/docs/guides/structured-outputs (2026-11-10). OpenAI rejects a
// strict schema carrying a keyword it does not support, and lists these as unsupported on fine-tuned
// models, so those get baseSchemaKeywords. Left out although documented: "pattern", because which
// regex features are accepted is not documented, so a given pattern cannot be known to be accepted;
// and anyOf and $defs/$ref, which the response validator cannot read. keywordApplies further limits
// each value keyword to the field types it constrains, and "format" to strictFormats.
var openAISchemaKeywords = map[string]bool{
	"type": true, "required": true, "enum": true, "description": true,
	"minimum": true, "maximum": true, "exclusiveMinimum": true, "exclusiveMaximum": true, "multipleOf": true,
	"format":   true,
	"minItems": true, "maxItems": true,
}

// ruleTypes are the field types each constraint keyword constrains. Sent on any other type it is
// dropped rather than risk a rejection, and not described, since it does not apply there.
var ruleTypes = map[string][]string{
	"minimum": {"number", "integer"}, "maximum": {"number", "integer"},
	"exclusiveMinimum": {"number", "integer"}, "exclusiveMaximum": {"number", "integer"},
	"multipleOf": {"number", "integer"},
	"format":     {"string"}, "pattern": {"string"}, "minLength": {"string"}, "maxLength": {"string"},
	"minItems": {"array"}, "maxItems": {"array"}, "uniqueItems": {"array"},
	"minProperties": {"object"}, "maxProperties": {"object"},
}

// ruleFitsType reports whether a constraint keyword applies to this field's type. A keyword with no
// entry in ruleTypes, such as enum, applies to any type.
func ruleFitsType(schema map[string]interface{}, keyword string) bool {
	types, limited := ruleTypes[keyword]
	if !limited {
		return true
	}
	for _, t := range types {
		if schemaHasType(schema, t) {
			return true
		}
	}
	return false
}

// strictFormats are the "format" values both OpenAI and xAI document for strict schemas. Any other
// value, such as GenerateJSONSchema's "uri", is dropped.
var strictFormats = map[string]bool{
	"date-time": true, "date": true, "time": true, "email": true, "uuid": true, "ipv4": true, "ipv6": true,
}

// keywordApplies reports whether a kept keyword's value can be sent on this schema node.
func keywordApplies(schema map[string]interface{}, keyword string, value interface{}) bool {
	if !ruleFitsType(schema, keyword) {
		return false
	}
	if keyword == "format" {
		format, _ := value.(string)
		return strictFormats[format]
	}
	return true
}

// strictSchemaKeywords picks the keywords a schema keeps for a model. compat is what an endpoint
// embedding an OpenAI provider supports; nil means OpenAI itself.
func strictSchemaKeywords(compat map[string]bool, model string) map[string]bool {
	if compat != nil {
		return compat
	}
	if strings.HasPrefix(model, "ft:") {
		return baseSchemaKeywords
	}
	return openAISchemaKeywords
}

// cleanSchemaForOpenAI keeps the keywords a strict json_schema endpoint accepts and drops the rest,
// recursing into "properties" and "items". A dropped constraint that gollm's validator enforces is
// written into the field's description, so the model is told about a rule its response is checked
// against; "const" becomes a one-value "enum", which every strict endpoint enforces.
func cleanSchemaForOpenAI(schema interface{}, keywords map[string]bool) interface{} {
	if schemaMap, ok := schema.(map[string]interface{}); ok {
		schemaMap = utils.NormalizeExclusiveBounds(schemaMap)
		result := make(map[string]interface{})
		var dropped []string
		for k, v := range schemaMap {
			switch {
			case k == "properties":
				props := make(map[string]interface{})
				if propsMap, ok := v.(map[string]interface{}); ok {
					for propName, propSchema := range propsMap {
						props[propName] = cleanSchemaForOpenAI(propSchema, keywords)
					}
				}
				result[k] = props
			case k == "items":
				result[k] = cleanSchemaForOpenAI(v, keywords)
			case keywords[k] && keywordApplies(schemaMap, k, v):
				result[k] = v
			case k == "const" && keywords["enum"] && schemaMap["enum"] == nil:
				result["enum"] = []interface{}{v}
			default:
				dropped = append(dropped, k)
			}
		}
		describeDroppedRules(result, schemaMap, dropped)
		// Add additionalProperties: false at each object level that lists its properties. An object
		// with no "properties" means any keys; strict mode cannot express that, and closing it would
		// force the model to return {}, so it is left open and OpenAI rejects the schema up front.
		if _, hasProps := schemaMap["properties"]; hasProps && schemaHasType(schemaMap, "object") {
			result["additionalProperties"] = false
		}
		return result
	}
	return schema
}

// describeDroppedRules appends a sentence to result's description for each dropped keyword that
// constrains this field's type, in keyword order so the request is stable.
func describeDroppedRules(result, schema map[string]interface{}, dropped []string) {
	sort.Strings(dropped)
	var sentences []string
	for _, k := range dropped {
		if !ruleFitsType(schema, k) {
			continue
		}
		if sentence, ok := utils.DescribeSchemaRule(k, schema[k]); ok {
			sentences = append(sentences, sentence)
		}
	}
	if len(sentences) == 0 {
		return
	}
	text := strings.Join(sentences, " ")
	if existing, ok := result["description"].(string); ok && existing != "" {
		text = existing + " " + text
	}
	result["description"] = text
}

// schemaHasType reports whether a schema's "type" names typeName, either alone or in a list
// such as ["object", "null"], which is how a nullable field is written.
func schemaHasType(schema map[string]interface{}, typeName string) bool {
	types, _ := utils.SchemaTypes(schema["type"])
	for _, t := range types {
		if t == typeName {
			return true
		}
	}
	return false
}

// ParseResponse extracts the generated text from the OpenAI API response.
// It handles various response formats and error cases.
//
// Parameters:
//   - body: Raw API response body
//
// Returns:
//   - Generated text content
//   - Any error encountered during parsing
func (p *OpenAIProvider) ParseResponse(body []byte) (string, error) {
	var response struct {
		Choices []struct {
			Message struct {
				Content   string `json:"content"`
				Refusal   string `json:"refusal"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Type     string `json:"type"`
					Function struct {
						Name      string          `json:"name"`
						Arguments json.RawMessage `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage struct {
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}

	if err := json.Unmarshal(body, &response); err != nil {
		return "", err
	}

	if len(response.Choices) == 0 {
		return "", fmt.Errorf("empty response from API")
	}

	message := response.Choices[0].Message

	// See ParseResponseWithUsage: a refusal carries its reason outside content.
	if message.Refusal != "" && message.Content == "" && len(message.ToolCalls) == 0 {
		return "", fmt.Errorf("%w: %s", types.ErrRefusal, message.Refusal)
	}

	var parts []string
	if message.Content != "" {
		parts = append(parts, message.Content)
	}

	if len(message.ToolCalls) > 0 {
		for _, call := range message.ToolCalls {
			// Parse arguments as raw JSON to preserve the exact format
			var args interface{}
			if err := json.Unmarshal(call.Function.Arguments, &args); err != nil {
				return "", fmt.Errorf("error parsing function arguments: %w", err)
			}

			functionCall, err := utils.FormatFunctionCall(call.Function.Name, args)
			if err != nil {
				return "", fmt.Errorf("error formatting function call: %w", err)
			}
			parts = append(parts, functionCall)
		}
	}

	if len(parts) == 0 {
		return "", fmt.Errorf("no content or tool calls in response (finish_reason: %q, completion_tokens: %d)",
			response.Choices[0].FinishReason, response.Usage.CompletionTokens)
	}

	return strings.Join(parts, "\n"), nil
}

// ParseResponseWithUsage extracts both the generated text and response details from the OpenAI API response.
// It handles provider-specific response formats and normalizes data to a common structure.
// For web_search responses, it extracts web_search_call items, annotations, and citations.
//
// Parameters:
//   - body: Raw API response body
//
// Returns:
//   - Generated text content
//   - Response details (or nil if not available)
//   - Any error encountered during parsing
func (p *OpenAIProvider) ParseResponseWithUsage(body []byte) (string, *types.ResponseDetails, error) {
	var response struct {
		ID      string `json:"id"`
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Content string `json:"content"`
				// Set instead of content when the model declines. Without it a refusal
				// parses as an empty completion and reads as success.
				Refusal   string `json:"refusal"`
				ToolCalls []struct {
					ID       string `json:"id"`
					Type     string `json:"type"`
					Function struct {
						Name      string          `json:"name"`
						Arguments json.RawMessage `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"message"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		// Shared shape: carries the cached/cache-write, reasoning, prediction and audio
		// breakdowns, each billed at a different rate than the headline count it sits in.
		Usage openAICompatUsage `json:"usage"`
		// The tier the request was actually served on, which scales every count above.
		ServiceTier string `json:"service_tier"`
		// Web search specific fields (from Responses API format)
		Output []struct {
			Type   string `json:"type"`
			ID     string `json:"id,omitempty"`
			Status string `json:"status,omitempty"`
			Action *struct {
				Type    string   `json:"type,omitempty"`
				Query   string   `json:"query,omitempty"`
				Domains []string `json:"domains,omitempty"`
				Sources []struct {
					URL   string `json:"url"`
					Title string `json:"title,omitempty"`
					Type  string `json:"type,omitempty"`
				} `json:"sources,omitempty"`
			} `json:"action,omitempty"`
			Role    string `json:"role,omitempty"`
			Content []struct {
				Type        string `json:"type"`
				Text        string `json:"text,omitempty"`
				Annotations []struct {
					Type       string `json:"type"`
					StartIndex int    `json:"start_index,omitempty"`
					EndIndex   int    `json:"end_index,omitempty"`
					URL        string `json:"url,omitempty"`
					Title      string `json:"title,omitempty"`
				} `json:"annotations,omitempty"`
			} `json:"content,omitempty"`
		} `json:"output,omitempty"`
	}

	if err := json.Unmarshal(body, &response); err != nil {
		return "", nil, fmt.Errorf("error parsing response: %w", err)
	}

	// Extract response details including ID and usage information
	details := &types.ResponseDetails{
		ID:          response.ID,
		Model:       response.Model,
		TokenUsage:  *response.Usage.normalize(),
		ServiceTier: response.ServiceTier,
	}

	// Check for web search response format (Responses API with output array)
	if len(response.Output) > 0 {
		// Convert structured output to interface{} slice for parsing
		outputInterfaces := make([]interface{}, len(response.Output))
		for i := range response.Output {
			item := response.Output[i]
			itemMap := map[string]interface{}{
				"type":   item.Type,
				"id":     item.ID,
				"status": item.Status,
			}

			if item.Action != nil {
				actionMap := map[string]interface{}{
					"type": item.Action.Type,
				}
				if item.Action.Query != "" {
					actionMap["query"] = item.Action.Query
				}
				if len(item.Action.Domains) > 0 {
					actionMap["domains"] = item.Action.Domains
				}
				if len(item.Action.Sources) > 0 {
					sources := make([]map[string]interface{}, len(item.Action.Sources))
					for j, src := range item.Action.Sources {
						sources[j] = map[string]interface{}{
							"url":   src.URL,
							"title": src.Title,
							"type":  src.Type,
						}
					}
					actionMap["sources"] = sources
				}
				itemMap["action"] = actionMap
			}

			if item.Role != "" {
				itemMap["role"] = item.Role
			}

			if len(item.Content) > 0 {
				contentMaps := make([]map[string]interface{}, len(item.Content))
				for j, c := range item.Content {
					contentMap := map[string]interface{}{
						"type": c.Type,
					}
					if c.Text != "" {
						contentMap["text"] = c.Text
					}
					if len(c.Annotations) > 0 {
						annMaps := make([]map[string]interface{}, len(c.Annotations))
						for k, ann := range c.Annotations {
							annMaps[k] = map[string]interface{}{
								"type":        ann.Type,
								"start_index": ann.StartIndex,
								"end_index":   ann.EndIndex,
								"url":         ann.URL,
								"title":       ann.Title,
							}
						}
						contentMap["annotations"] = annMaps
					}
					contentMaps[j] = contentMap
				}
				itemMap["content"] = contentMaps
			}

			outputInterfaces[i] = itemMap
		}
		return p.parseWebSearchResponse(outputInterfaces, details)
	}

	// Standard Chat Completions API format
	if len(response.Choices) == 0 {
		return "", nil, fmt.Errorf("empty response from API")
	}

	message := response.Choices[0].Message

	// A refusal is a completed call with no completion: the model declined. It
	// arrives with content empty, so without this it falls through to the generic
	// "no content" error and loses the reason the caller needs.
	if message.Refusal != "" && message.Content == "" && len(message.ToolCalls) == 0 {
		return "", details, fmt.Errorf("%w: %s", types.ErrRefusal, message.Refusal)
	}

	var parts []string
	if message.Content != "" {
		parts = append(parts, message.Content)
	}

	if len(message.ToolCalls) > 0 {
		for _, call := range message.ToolCalls {
			// Preserve structured tool call data on ResponseDetails
			details.ToolCalls = append(details.ToolCalls, types.NewToolCall(call.ID, call.Function.Name, unquoteToolArguments(call.Function.Arguments)))

			// Parse arguments as raw JSON to preserve the exact format
			var args interface{}
			if err := json.Unmarshal(call.Function.Arguments, &args); err != nil {
				return "", nil, fmt.Errorf("error parsing function arguments: %w", err)
			}

			functionCall, err := utils.FormatFunctionCall(call.Function.Name, args)
			if err != nil {
				return "", nil, fmt.Errorf("error formatting function call: %w", err)
			}
			parts = append(parts, functionCall)
		}
	}

	if len(parts) == 0 {
		return "", nil, fmt.Errorf("no content or tool calls in response (finish_reason: %q, completion_tokens: %d)",
			response.Choices[0].FinishReason, response.Usage.CompletionTokens)
	}

	return strings.Join(parts, "\n"), details, nil
}

// parseWebSearchResponse handles the Responses API format which includes web_search_call items.
func (p *OpenAIProvider) parseWebSearchResponse(output []interface{}, details *types.ResponseDetails) (string, *types.ResponseDetails, error) {
	var webSearchCalls []types.WebSearchCall
	var annotations []types.Annotation
	var citations []types.URLCitation
	var content strings.Builder

	for _, item := range output {
		itemMap, ok := item.(map[string]interface{})
		if !ok {
			continue
		}

		itemType, _ := itemMap["type"].(string)

		switch itemType {
		case "web_search_call":
			// Extract web search call
			call := types.WebSearchCall{
				ID:     itemMap["id"].(string),
				Type:   itemType,
				Status: itemMap["status"].(string),
			}

			if actionData, ok := itemMap["action"].(map[string]interface{}); ok {
				action := &types.WebSearchAction{
					Type: actionData["type"].(string),
				}

				if query, ok := actionData["query"].(string); ok {
					action.Query = query
				}

				if domains, ok := actionData["domains"].([]interface{}); ok {
					for _, d := range domains {
						if domain, ok := d.(string); ok {
							action.Domains = append(action.Domains, domain)
						}
					}
				}

				if sources, ok := actionData["sources"].([]interface{}); ok {
					for _, s := range sources {
						if srcMap, ok := s.(map[string]interface{}); ok {
							source := types.Source{
								URL: srcMap["url"].(string),
							}
							if title, ok := srcMap["title"].(string); ok {
								source.Title = title
							}
							if srcType, ok := srcMap["type"].(string); ok {
								source.Type = srcType
							}
							action.Sources = append(action.Sources, source)
						}
					}
				}

				call.Action = action
			}

			webSearchCalls = append(webSearchCalls, call)

		case "message":
			// Extract message content and annotations
			if contentArray, ok := itemMap["content"].([]interface{}); ok {
				for _, c := range contentArray {
					if contentItem, ok := c.(map[string]interface{}); ok {
						if text, ok := contentItem["text"].(string); ok {
							content.WriteString(text)
						}

						if annArray, ok := contentItem["annotations"].([]interface{}); ok {
							for _, a := range annArray {
								if annMap, ok := a.(map[string]interface{}); ok {
									ann := types.Annotation{
										Type: annMap["type"].(string),
									}

									if startIdx, ok := annMap["start_index"].(float64); ok {
										ann.StartIndex = int(startIdx)
									}
									if endIdx, ok := annMap["end_index"].(float64); ok {
										ann.EndIndex = int(endIdx)
									}
									if url, ok := annMap["url"].(string); ok {
										ann.URL = url
									}
									if title, ok := annMap["title"].(string); ok {
										ann.Title = title
									}

									annotations = append(annotations, ann)

									// Also add to citations for convenience
									if ann.Type == "url_citation" {
										citations = append(citations, types.URLCitation{
											Type:       ann.Type,
											StartIndex: ann.StartIndex,
											EndIndex:   ann.EndIndex,
											URL:        ann.URL,
											Title:      ann.Title,
										})
									}
								}
							}
						}
					}
				}
			}
		}
	}

	// Store web search specific data in metadata
	if details.Metadata == nil {
		details.Metadata = make(map[string]interface{})
	}
	details.Metadata["web_search_calls"] = webSearchCalls
	details.Metadata["annotations"] = annotations
	details.Metadata["citations"] = citations

	return content.String(), details, nil
}

// HandleFunctionCalls processes function calling in the response.
// This supports OpenAI's function calling and JSON mode features.
func (p *OpenAIProvider) HandleFunctionCalls(body []byte) ([]byte, error) {
	response := string(body)
	functionCalls, err := utils.ExtractFunctionCalls(response)
	if err != nil {
		return nil, fmt.Errorf("error extracting function calls: %w", err)
	}

	if len(functionCalls) == 0 {
		return nil, fmt.Errorf("no function calls found in response")
	}

	p.logger.Debug("Function calls to handle", "calls", functionCalls)
	return json.Marshal(functionCalls)
}

// SetExtraHeaders configures additional HTTP headers for API requests.
// This allows for custom headers needed for specific features or requirements.
func (p *OpenAIProvider) SetExtraHeaders(extraHeaders map[string]string) {
	p.extraHeaders = extraHeaders
	p.logger.Debug("Extra headers set", "headers", utils.RedactHeaders(extraHeaders))
}

// SupportsStreaming indicates whether streaming is supported
func (p *OpenAIProvider) SupportsStreaming() bool {
	return true
}

// PrepareStreamRequest creates a request body for streaming API calls.
//
// It reuses PrepareRequest (the non-stream flattened builder) so the two paths
// stay in lockstep: tools are transformed into OpenAI shape with per-tool strict
// mode, web_search tools are filtered, images are folded into multimodal
// content, and tool_choice is stripped for models that reject it. Building the
// body inline here instead would drift — an earlier version copied options
// verbatim and leaked control keys (strict_tools, images) into the body, 400ing
// tool-bearing single-turn streams. Mirrors PrepareStreamRequestWithMessages.
func (p *OpenAIProvider) PrepareStreamRequest(prompt string, options map[string]interface{}) ([]byte, error) {
	// Honor stream_usage from the per-call options, falling back to a
	// provider-level default set via SetOption (mirrors the structured path).
	_, perCall := options["stream_usage"]
	includeUsage := streamIncludeUsage(options) // reads the per-call key (non-mutating)
	if !perCall {
		if v, ok := p.options["stream_usage"].(bool); ok {
			includeUsage = v
		}
	}
	body, err := p.PrepareRequest(prompt, options)
	if err != nil {
		return nil, err
	}
	var requestBody map[string]interface{}
	if err := json.Unmarshal(body, &requestBody); err != nil {
		return nil, err
	}
	delete(requestBody, "stream_usage") // strip in case it leaked via provider defaults
	requestBody["stream"] = true
	if includeUsage {
		// Final usage chunk (choices:[] + usage), parsed by ParseStreamResponseRich.
		requestBody["stream_options"] = map[string]interface{}{"include_usage": true}
	}
	return json.Marshal(requestBody)
}

// streamIncludeUsage reports whether to request a trailing usage chunk
// (stream_options.include_usage). Defaults true; set the "stream_usage" option
// false for compat gateways that reject stream_options. Non-mutating: it only
// reads the flag and leaves the caller's options map untouched. Callers strip
// stream_usage from the marshaled body (it must never reach the wire).
func streamIncludeUsage(options map[string]interface{}) bool {
	include := true
	if v, ok := options["stream_usage"].(bool); ok {
		include = v
	}
	return include
}

// PrepareStreamRequestWithMessages preserves structured (system + multi-turn)
// messages instead of flattening to one user turn: it reuses
// PrepareRequestWithMessages for parity and enables streaming + usage. Inherited
// by Google and DeepSeek via embedding.
func (p *OpenAIProvider) PrepareStreamRequestWithMessages(messages []types.MemoryMessage, options map[string]interface{}) ([]byte, error) {
	// Honor stream_usage from the per-call options, falling back to a
	// provider-level default set via SetOption (mirrors the flattened path).
	_, perCall := options["stream_usage"]
	includeUsage := streamIncludeUsage(options) // reads the per-call key (non-mutating)
	if !perCall {
		if v, ok := p.options["stream_usage"].(bool); ok {
			includeUsage = v
		}
	}
	body, err := p.PrepareRequestWithMessages(messages, options)
	if err != nil {
		return nil, err
	}
	var requestBody map[string]interface{}
	if err := json.Unmarshal(body, &requestBody); err != nil {
		return nil, err
	}
	delete(requestBody, "stream_usage") // strip in case it leaked via provider defaults
	requestBody["stream"] = true
	if includeUsage {
		requestBody["stream_options"] = map[string]interface{}{"include_usage": true}
	}
	return json.Marshal(requestBody)
}

// ParseStreamResponse processes a single chunk from a streaming response
func (p *OpenAIProvider) ParseStreamResponse(chunk []byte) (string, error) {
	// Skip empty lines
	if len(bytes.TrimSpace(chunk)) == 0 {
		return "", types.ErrStreamSkip
	}

	// Check for [DONE] marker
	if bytes.Equal(bytes.TrimSpace(chunk), []byte("[DONE]")) {
		return "", io.EOF
	}

	// Parse the chunk
	var response struct {
		Choices []struct {
			Delta struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"delta"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
	}

	if err := json.Unmarshal(chunk, &response); err != nil {
		return "", fmt.Errorf("malformed response: %w", err)
	}

	if len(response.Choices) == 0 {
		return "", fmt.Errorf("no choices in response")
	}

	// Handle finish reason
	if response.Choices[0].FinishReason != "" {
		return "", io.EOF
	}

	// Skip role-only messages
	if response.Choices[0].Delta.Role != "" && response.Choices[0].Delta.Content == "" {
		return "", types.ErrStreamSkip
	}

	return response.Choices[0].Delta.Content, nil
}

// ParseStreamResponseRich adds usage + finish reason. Unlike the text path it
// does NOT end the stream on finish_reason — OpenAI sends a trailing usage chunk
// (choices:[] + usage), then [DONE]. Inherited by Google/DeepSeek via embedding.
func (p *OpenAIProvider) ParseStreamResponseRich(chunk []byte) (types.StreamChunk, error) {
	return parseOpenAICompatStreamChunk(chunk)
}

// buildOpenAIMessages converts MemoryMessage objects to the OpenAI messages format,
// including an optional system prompt from options. This is shared by
// PrepareRequestWithMessages and PrepareRequestWithMessagesAndSchema.
func (p *OpenAIProvider) buildOpenAIMessages(messages []types.MemoryMessage, options map[string]interface{}) []map[string]interface{} {
	var result []map[string]interface{}

	// Handle system prompt as system message
	if systemPrompt, ok := options["system_prompt"].(string); ok && systemPrompt != "" {
		result = append(result, map[string]interface{}{
			"role":    p.systemMessageRole(),
			"content": systemPrompt,
		})
	}

	// Convert MemoryMessage objects to OpenAI messages format
	for _, msg := range messages {
		// A system-role history message takes the same role as the system prompt
		// above, so one request cannot carry both "system" and "developer".
		role := msg.Role
		if role == "system" {
			role = p.systemMessageRole()
		}
		message := map[string]interface{}{
			"role": role,
		}

		// Handle tool result messages (role=tool)
		if msg.Role == "tool" && msg.ToolCallID != "" {
			message["tool_call_id"] = msg.ToolCallID
			message["content"] = msg.Content
		} else if len(msg.ToolCalls) > 0 {
			// Handle assistant messages with tool calls
			// OpenAI expects tool_calls array for assistant messages
			toolCalls := make([]map[string]interface{}, len(msg.ToolCalls))
			for i, tc := range msg.ToolCalls {
				tcType := tc.Type
				if tcType == "" {
					tcType = "function"
				}
				toolCalls[i] = map[string]interface{}{
					"id":   tc.ID,
					"type": tcType,
					"function": map[string]interface{}{
						"name":      tc.Function.Name,
						"arguments": string(tc.Function.Arguments),
					},
				}
			}
			message["tool_calls"] = toolCalls
			// Content can be empty or contain text alongside tool calls
			if msg.Content != "" {
				message["content"] = msg.Content
			}
		} else if msg.HasMultiContent() {
			// Handle multimodal content (text + images)
			message["content"] = BuildOpenAIContentFromParts(msg.MultiContent)
		} else {
			// Regular text message
			message["content"] = msg.Content
		}

		// Add metadata if present (excluding tool-related fields already handled)
		if len(msg.Metadata) > 0 {
			for k, v := range msg.Metadata {
				if k != "tool_calls" && k != "tool_call_id" {
					message[k] = v
				}
			}
		}

		result = append(result, message)
	}

	return result
}

// PrepareRequestWithMessages creates a request body using structured message objects
// rather than a flattened prompt string. This enables more efficient caching and
// better preserves conversation structure for the OpenAI API.
//
// Parameters:
//   - messages: Slice of MemoryMessage objects representing the conversation
//   - options: Additional options for the request
//
// Returns:
//   - Serialized JSON request body
//   - Any error encountered during preparation
func (p *OpenAIProvider) PrepareRequestWithMessages(messages []types.MemoryMessage, options map[string]interface{}) ([]byte, error) {
	// Most GPT-6 models take function tools on /v1/responses only; see openai_shared.go.
	if err := checkOpenAIChatToolSupport(p.model, options); err != nil {
		return nil, err
	}
	request := map[string]interface{}{
		"model":    p.model,
		"messages": p.buildOpenAIMessages(messages, options),
	}

	// Handle tools
	if tools, ok := options["tools"].([]utils.Tool); ok && len(tools) > 0 {
		// Filter out web_search tools - OpenAI doesn't support them
		openAITools := []map[string]interface{}{}
		for _, tool := range tools {
			// Skip web_search tools - OpenAI doesn't support them
			if tool.Type == "web_search" {
				p.logger.Debug("Skipping web_search tool - OpenAI doesn't support web_search")
				continue
			}

			// Handle regular function tools
			if strictTools, _ := options["strict_tools"].(bool); !strictTools {
				openAITools = append(openAITools, map[string]interface{}{
					"type": "function",
					"function": map[string]interface{}{
						"name":        tool.Function.Name,
						"description": tool.Function.Description,
						"parameters":  tool.Function.Parameters,
					},
				})
			} else {
				openAITools = append(openAITools, map[string]interface{}{
					"type": "function",
					"function": map[string]interface{}{
						"name":        tool.Function.Name,
						"description": tool.Function.Description,
						"parameters":  tool.Function.Parameters,
						"strict":      true, // Chat Completions reads it here; beside "function" it's silently ignored
					},
				})
			}
		}

		// Only add tools to request if we have any non-web_search tools
		if len(openAITools) > 0 {
			request["tools"] = openAITools

			// Handle tool_choice (only if model supports it and we have tools)
			if toolChoice, ok := options["tool_choice"].(string); ok && !p.needsNoToolChoice() {
				request["tool_choice"] = toolChoice
			}
		}
	}

	// Create a merged copy of options to handle token parameters properly
	mergedOptions := make(map[string]interface{})

	// First add options from provider (p.options). Exclude the same control/meta
	// keys as the per-call loop below so provider-level defaults can't leak them
	// into the body (e.g. a top-level strict_tools or images 400s the request).
	for k, v := range p.options {
		if k != "tools" && k != "tool_choice" && k != "strict_tools" && k != "system_prompt" && k != "structured_messages" && k != "images" {
			mergedOptions[k] = v
		}
	}

	// Then add options from the function parameters (may override provider options)
	for k, v := range options {
		if k != "tools" && k != "tool_choice" && k != "strict_tools" && k != "system_prompt" && k != "structured_messages" && k != "images" {
			mergedOptions[k] = v
		}
	}

	// Handle max_tokens/max_completion_tokens conflict
	// For models that need max_completion_tokens, ensure we use that and not max_tokens
	if p.needsMaxCompletionTokens() {
		if _, hasMaxTokens := mergedOptions["max_tokens"]; hasMaxTokens {
			// Move max_tokens value to max_completion_tokens
			mergedOptions["max_completion_tokens"] = mergedOptions["max_tokens"]
			delete(mergedOptions, "max_tokens")
		}
	} else {
		// For other models, ensure we use max_tokens and not max_completion_tokens
		if _, hasMaxCompletionTokens := mergedOptions["max_completion_tokens"]; hasMaxCompletionTokens {
			// Move max_completion_tokens value to max_tokens
			mergedOptions["max_tokens"] = mergedOptions["max_completion_tokens"]
			delete(mergedOptions, "max_completion_tokens")
		}
	}

	// Handle reasoning_effort: dropped for models that don't take it, and clamped to a level
	// the rest actually accept — "xhigh" and "max" exist only on the newest GPT-5 models.
	applyOpenAIReasoningEffort(p.model, mergedOptions)
	// gpt-5.4+ reject function tools combined with reasoning here; see openai_shared.go.
	applyOpenAIToolReasoningCarveOut(p.model, mergedOptions, options, p.logger)
	// Only parameters this endpoint accepts; see openai_params.go.
	filterToOpenAIChatParams(p.model, mergedOptions, p.logger)
	// And, for an embedding compat endpoint, its own sampling set.
	p.applyCompatSamplingLimits(mergedOptions)

	// Chat Completions takes verbosity at the top level (unlike the Responses API, which
	// nests it under text), but only GPT-5 reasoning models accept it at all.
	applyOpenAIVerbosity(p.model, mergedOptions)

	// parallel_tool_calls is unsupported on the o-series, and on GPT-5 at minimal effort.
	if modelNeedsNoParallelToolCalls(p.model, mergedOptions) {
		delete(mergedOptions, "parallel_tool_calls")
	}

	// Reasoning models reject top_p, the penalties and the logprobs family as well as
	// temperature; any one of them fails the whole request.
	stripUnsupportedReasoningParams(p.model, mergedOptions)

	// Remove tool_choice from request if model doesn't support it
	if p.needsNoToolChoice() {
		delete(request, "tool_choice")
	}

	// Add merged options to the request
	for k, v := range mergedOptions {
		request[k] = v
	}

	return json.Marshal(request)
}

// PrepareRequestWithMessagesAndSchema creates a request that includes both
// conversation messages and JSON schema validation for structured output.
// It combines the message-building logic from PrepareRequestWithMessages
// with the response_format schema block from PrepareRequestWithSchema.
//
// Parameters:
//   - messages: Slice of MemoryMessage objects representing the conversation
//   - options: Additional options for the request
//   - schema: JSON schema for response validation
//
// Returns:
//   - Serialized JSON request body
//   - Any error encountered during preparation
func (p *OpenAIProvider) PrepareRequestWithMessagesAndSchema(messages []types.MemoryMessage, options map[string]interface{}, schema interface{}) ([]byte, error) {
	// Most GPT-6 models take function tools on /v1/responses only; see openai_shared.go.
	if err := checkOpenAIChatToolSupport(p.model, options); err != nil {
		return nil, err
	}
	p.logger.Debug("Preparing request with messages and schema", "schema", schema)

	// Normalize the schema
	var schemaObj interface{}
	switch s := schema.(type) {
	case string:
		if err := json.Unmarshal([]byte(s), &schemaObj); err != nil {
			return nil, fmt.Errorf("failed to unmarshal schema string: %w", err)
		}
	case []byte:
		if err := json.Unmarshal(s, &schemaObj); err != nil {
			return nil, fmt.Errorf("failed to unmarshal schema bytes: %w", err)
		}
	case map[string]interface{}:
		schemaObj = s
	default:
		// Try to marshal and unmarshal to ensure we have a proper object
		schemaBytes, err := json.Marshal(schema)
		if err != nil {
			return nil, fmt.Errorf("failed to marshal schema: %w", err)
		}
		if err := json.Unmarshal(schemaBytes, &schemaObj); err != nil {
			return nil, fmt.Errorf("failed to unmarshal schema: %w", err)
		}
	}

	// Clean the schema for OpenAI by removing unsupported validation rules
	cleanSchema := cleanSchemaForOpenAI(schemaObj, strictSchemaKeywords(p.schemaKeywords, p.model))

	// Debug log the cleaned schema
	cleanSchemaJSON, _ := json.MarshalIndent(cleanSchema, "", "  ")
	p.logger.Debug("Cleaned schema for OpenAI", "schema", string(cleanSchemaJSON))

	request := map[string]interface{}{
		"model":    p.model,
		"messages": []map[string]interface{}{},
		"response_format": map[string]interface{}{
			"type": "json_schema",
			"json_schema": map[string]interface{}{
				"name":   "structured_response",
				"schema": cleanSchema,
				"strict": true,
			},
		},
	}

	request["messages"] = p.buildOpenAIMessages(messages, options)

	// Handle tools
	if tools, ok := options["tools"].([]utils.Tool); ok && len(tools) > 0 {
		// Filter out web_search tools - OpenAI doesn't support them
		openAITools := []map[string]interface{}{}
		for _, tool := range tools {
			// Skip web_search tools - OpenAI doesn't support them
			if tool.Type == "web_search" {
				p.logger.Debug("Skipping web_search tool - OpenAI doesn't support web_search")
				continue
			}

			// Handle regular function tools
			function := map[string]interface{}{
				"name":        tool.Function.Name,
				"description": tool.Function.Description,
				"parameters":  tool.Function.Parameters,
			}
			if strictTools, ok := options["strict_tools"].(bool); ok && strictTools {
				function["strict"] = true // Chat Completions reads it here; beside "function" it's silently ignored
			}
			openAITools = append(openAITools, map[string]interface{}{"type": "function", "function": function})
		}

		// Only add tools to request if we have any non-web_search tools
		if len(openAITools) > 0 {
			request["tools"] = openAITools

			// Handle tool_choice (only if model supports it and we have tools)
			if toolChoice, ok := options["tool_choice"].(string); ok && !p.needsNoToolChoice() {
				request["tool_choice"] = toolChoice
			}
		}
	}

	// Create a merged copy of options to handle token parameters properly
	mergedOptions := make(map[string]interface{})

	// First add options from provider (p.options). Exclude the same control/meta
	// keys as the per-call loop below so provider-level defaults can't leak them
	// into the body (e.g. a top-level strict_tools or images 400s the request).
	for k, v := range p.options {
		if k != "tools" && k != "tool_choice" && k != "strict_tools" && k != "system_prompt" && k != "structured_messages" && k != "images" {
			mergedOptions[k] = v
		}
	}

	// Then add options from the function parameters (may override provider options)
	for k, v := range options {
		if k != "tools" && k != "tool_choice" && k != "strict_tools" && k != "system_prompt" && k != "structured_messages" && k != "images" {
			mergedOptions[k] = v
		}
	}

	// Handle max_tokens/max_completion_tokens conflict
	if p.needsMaxCompletionTokens() {
		if _, hasMaxTokens := mergedOptions["max_tokens"]; hasMaxTokens {
			mergedOptions["max_completion_tokens"] = mergedOptions["max_tokens"]
			delete(mergedOptions, "max_tokens")
		}
	} else {
		if _, hasMaxCompletionTokens := mergedOptions["max_completion_tokens"]; hasMaxCompletionTokens {
			mergedOptions["max_tokens"] = mergedOptions["max_completion_tokens"]
			delete(mergedOptions, "max_completion_tokens")
		}
	}

	// Handle reasoning_effort: dropped for models that don't take it, and clamped to a level
	// the rest actually accept — "xhigh" and "max" exist only on the newest GPT-5 models.
	applyOpenAIReasoningEffort(p.model, mergedOptions)
	// gpt-5.4+ reject function tools combined with reasoning here; see openai_shared.go.
	applyOpenAIToolReasoningCarveOut(p.model, mergedOptions, options, p.logger)
	// Only parameters this endpoint accepts; see openai_params.go.
	filterToOpenAIChatParams(p.model, mergedOptions, p.logger)
	// And, for an embedding compat endpoint, its own sampling set.
	p.applyCompatSamplingLimits(mergedOptions)

	// Chat Completions takes verbosity at the top level (unlike the Responses API, which
	// nests it under text), but only GPT-5 reasoning models accept it at all.
	applyOpenAIVerbosity(p.model, mergedOptions)

	// parallel_tool_calls is unsupported on the o-series, and on GPT-5 at minimal effort.
	if modelNeedsNoParallelToolCalls(p.model, mergedOptions) {
		delete(mergedOptions, "parallel_tool_calls")
	}

	// Reasoning models reject top_p, the penalties and the logprobs family as well as
	// temperature; any one of them fails the whole request.
	stripUnsupportedReasoningParams(p.model, mergedOptions)

	// Remove tool_choice from request if model doesn't support it
	if p.needsNoToolChoice() {
		delete(request, "tool_choice")
	}

	// Add merged options to the request
	for k, v := range mergedOptions {
		request[k] = v
	}

	return json.Marshal(request)
}
