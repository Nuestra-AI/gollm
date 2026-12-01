package providers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/teilomillet/gollm/config"
	"github.com/teilomillet/gollm/types"
	"github.com/teilomillet/gollm/utils"
)

// OpenAIResponsesProvider implements the Provider interface for OpenAI's
// Responses API (/v1/responses). It is registered as "openai-responses" and
// lives in its own file to avoid merge conflicts with upstream openai.go.
type OpenAIResponsesProvider struct {
	apiKey       string
	model        string
	extraHeaders map[string]string
	options      map[string]interface{}
	logger       utils.Logger

	// Set by a provider that embeds this one to reuse the wire format against its own
	// catalogue (xAI). Nil means OpenAI's: responsesAllowedParams, no adaptation and
	// no built-in tools beyond OpenAI's.
	allowedParams map[string]bool
	adaptOptions  func(model string, request map[string]interface{})
	builtinTools  map[string]bool
	// schemaKeywords bounds which JSON Schema keywords a strict schema keeps. Nil means OpenAI's
	// (strictSchemaKeywords).
	schemaKeywords map[string]bool
}

// NewOpenAIResponsesProvider creates a new OpenAI Responses API provider.
func NewOpenAIResponsesProvider(apiKey, model string, extraHeaders map[string]string) Provider {
	if extraHeaders == nil {
		extraHeaders = make(map[string]string)
	}
	return &OpenAIResponsesProvider{
		apiKey:       apiKey,
		model:        model,
		extraHeaders: extraHeaders,
		options:      make(map[string]interface{}),
		logger:       utils.NewLogger(utils.LogLevelInfo),
	}
}

// ---------------------------------------------------------------------------
// Identity & config
// ---------------------------------------------------------------------------

func (p *OpenAIResponsesProvider) Name() string             { return "openai-responses" }
func (p *OpenAIResponsesProvider) Endpoint() string         { return "https://api.openai.com/v1/responses" }
func (p *OpenAIResponsesProvider) SupportsJSONSchema() bool { return true }
func (p *OpenAIResponsesProvider) SupportsStreaming() bool  { return true }

func (p *OpenAIResponsesProvider) Headers() map[string]string {
	headers := map[string]string{
		"Content-Type":  "application/json",
		"Authorization": "Bearer " + p.apiKey,
	}
	for k, v := range p.extraHeaders {
		headers[k] = v
	}
	return headers
}

func (p *OpenAIResponsesProvider) SetExtraHeaders(extraHeaders map[string]string) {
	p.extraHeaders = extraHeaders
}

func (p *OpenAIResponsesProvider) SetLogger(logger utils.Logger) {
	p.logger = logger
}

func (p *OpenAIResponsesProvider) SetOption(key string, value interface{}) {
	// Normalize max_tokens → max_output_tokens for the Responses API
	if key == "max_tokens" || key == "max_completion_tokens" {
		delete(p.options, "max_tokens")
		delete(p.options, "max_completion_tokens")
		key = "max_output_tokens"
	}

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

	// Reasoning models reject the whole sampling family, not temperature alone; any one of
	// them fails the request, so none is stored.
	if isOpenAIFamilyModel(p.model) && modelNeedsNoTemperature(p.model) {
		for _, unsupported := range reasoningUnsupportedParams {
			if key == unsupported {
				delete(p.options, key)
				return
			}
		}
	}

	p.options[key] = value
}

// SetDefaultOptions forwards the sampling parameters /v1/responses accepts.
//
// Narrower than the Chat Completions set: this API has no seed, frequency_penalty,
// presence_penalty or stop. Nor the Ollama family (MinP, RepeatPenalty, Mirostat*,
// TfsZ), which OpenAI takes on neither endpoint. See openAIResponsesSamplingParams.
func (p *OpenAIResponsesProvider) SetDefaultOptions(cfg *config.Config) {
	applySamplingDefaults(p, cfg, openAIResponsesSamplingParams)
}

// ---------------------------------------------------------------------------
// Request building helpers
// ---------------------------------------------------------------------------

// responsesExcludeKeys lists option keys that are handled specially and
// should not be blindly copied into the top-level request body.
var responsesExcludeKeys = []string{
	"tools", "tool_choice", "strict_tools", "system_prompt",
	"structured_messages", "images", "stream",
}

// buildTools converts utils.Tool slice into the Responses API tools format.
// Built-in tools (web_search, file_search, code_interpreter, computer_use, mcp)
// are passed through with their native shape. Function tools are wrapped.
func (p *OpenAIResponsesProvider) buildTools(tools []utils.Tool, strictTools bool) []map[string]interface{} {
	var result []map[string]interface{}
	for _, tool := range tools {
		// An embedding provider's own built-ins, which would otherwise fall through to
		// the function wrapper below and be sent as a nameless function.
		if p.builtinTools[tool.Type] {
			result = append(result, map[string]interface{}{"type": tool.Type})
			continue
		}
		switch tool.Type {
		case "web_search":
			t := map[string]interface{}{"type": "web_search"}
			if tool.SearchContextSize != "" {
				t["search_context_size"] = tool.SearchContextSize
			}
			if tool.UserLocation != nil {
				t["user_location"] = tool.UserLocation
			}
			result = append(result, t)

		case "file_search":
			t := map[string]interface{}{"type": "file_search"}
			if len(tool.VectorStoreIDs) > 0 {
				t["vector_store_ids"] = tool.VectorStoreIDs
			}
			if tool.Filters != nil {
				t["filters"] = tool.Filters
			}
			result = append(result, t)

		case "code_interpreter":
			t := map[string]interface{}{"type": "code_interpreter"}
			if tool.Container != nil {
				t["container"] = tool.Container
			}
			result = append(result, t)

		case "computer_use_preview": // OpenAI names this tool "computer_use_preview" (not "computer_use") while in preview
			t := map[string]interface{}{"type": "computer_use_preview"}
			if tool.DisplayWidth > 0 {
				t["display_width"] = tool.DisplayWidth
			}
			if tool.DisplayHeight > 0 {
				t["display_height"] = tool.DisplayHeight
			}
			if tool.Environment != "" {
				t["environment"] = tool.Environment
			}
			result = append(result, t)

		case "mcp":
			t := map[string]interface{}{"type": "mcp"}
			if tool.ServerLabel != "" {
				t["server_label"] = tool.ServerLabel
			}
			if tool.ServerURL != "" {
				t["server_url"] = tool.ServerURL
			}
			if len(tool.ServerHeaders) > 0 {
				t["headers"] = tool.ServerHeaders
			}
			result = append(result, t)

		default:
			// Function tool
			funcDef := map[string]interface{}{
				"type": "function",
				"name": tool.Function.Name,
			}
			if tool.Function.Description != "" {
				funcDef["description"] = tool.Function.Description
			}
			if tool.Function.Parameters != nil {
				funcDef["parameters"] = tool.Function.Parameters
			}
			if strictTools {
				funcDef["strict"] = true
			}
			result = append(result, funcDef)
		}
	}
	return result
}

// addToolsToRequest adds tools and tool_choice to the request map.
func (p *OpenAIResponsesProvider) addToolsToRequest(request map[string]interface{}, options map[string]interface{}) {
	tools, ok := options["tools"].([]utils.Tool)
	if !ok || len(tools) == 0 {
		return
	}

	strictTools, _ := options["strict_tools"].(bool)
	apiTools := p.buildTools(tools, strictTools)
	if len(apiTools) > 0 {
		request["tools"] = apiTools
		if toolChoice, ok := options["tool_choice"].(string); ok && !modelNeedsNoToolChoice(p.model) {
			request["tool_choice"] = toolChoice
		}
	}
}

// ---------------------------------------------------------------------------
// Content parts. This API takes input_image with a plain-string image_url, and
// input_text/output_text rather than text. The vision_helpers.go builders emit
// the Chat Completions shapes and are shared with OpenAIProvider, so the
// conversions below cannot reuse them.
// ---------------------------------------------------------------------------

// responsesImagePart converts one image ContentPart to the Responses shape.
func responsesImagePart(part types.ContentPart) (map[string]interface{}, bool) {
	switch part.Type {
	case types.ContentTypeImageURL:
		if part.ImageURL == nil || part.ImageURL.URL == "" {
			return nil, false
		}
		img := map[string]interface{}{
			"type":      "input_image",
			"image_url": part.ImageURL.URL,
		}
		if part.ImageURL.Detail != "" {
			img["detail"] = part.ImageURL.Detail
		}
		return img, true

	case types.ContentTypeImage:
		if part.Source == nil || part.Source.Data == "" {
			return nil, false
		}
		return map[string]interface{}{
			"type":      "input_image",
			"image_url": fmt.Sprintf("data:%s;base64,%s", part.Source.MediaType, part.Source.Data),
		}, true
	}
	return nil, false
}

// responsesImagesContent converts a slice of images to Responses content parts.
func responsesImagesContent(images []types.ContentPart) []map[string]interface{} {
	content := make([]map[string]interface{}, 0, len(images))
	for _, img := range images {
		if converted, ok := responsesImagePart(img); ok {
			content = append(content, converted)
		}
	}
	return content
}

// responsesTextType returns the text content type for a role: assistant turns
// replayed as input carry "output_text", everything else "input_text".
func responsesTextType(role string) string {
	if role == "assistant" {
		return "output_text"
	}
	return "input_text"
}

// buildResponsesContent converts mixed text/image parts for the given role.
func buildResponsesContent(parts []types.ContentPart, role string) []map[string]interface{} {
	content := make([]map[string]interface{}, 0, len(parts))
	for _, part := range parts {
		if part.Type == types.ContentTypeText {
			content = append(content, map[string]interface{}{
				"type": responsesTextType(role),
				"text": part.Text,
			})
			continue
		}
		if converted, ok := responsesImagePart(part); ok {
			content = append(content, converted)
		}
	}
	return content
}

// buildResponsesInput renders a prompt as an input value: a bare string, or a
// single user message when images are present.
func buildResponsesInput(prompt string, options map[string]interface{}) interface{} {
	images, ok := options["images"].([]types.ContentPart)
	if !ok || len(images) == 0 {
		return prompt
	}
	content := []map[string]interface{}{{"type": "input_text", "text": prompt}}
	content = append(content, responsesImagesContent(images)...)
	return []map[string]interface{}{{"role": "user", "content": content}}
}

// applyResponsesStore disables server-side retention unless the caller opts in.
//
// "store" is true when omitted here and retains the response for 30+ days, where
// Chat Completions retains nothing — so the transport must not decide it. An
// explicit store still wins, for previous_response_id and background mode.
func applyResponsesStore(request map[string]interface{}) {
	if _, ok := request["store"]; !ok {
		request["store"] = false
	}
}

// finishRequest applies the post-merge steps every request builder shares: an
// embedding provider's adaptations first, then nesting into the Responses shape,
// then the allowlist.
func (p *OpenAIResponsesProvider) finishRequest(request map[string]interface{}) {
	if p.adaptOptions != nil {
		p.adaptOptions(p.model, request)
	}
	applyResponsesVerbosity(request)
	applyResponsesReasoning(request)
	applyResponsesStore(request)
	applyResponsesEncryptedReasoning(p.model, request)
	applyResponsesInstructionsPlacement(p.model, request)
	translateResponseFormatToText(request)
	allowed := p.allowedParams
	if allowed == nil {
		allowed = responsesAllowedParams
	}
	filterToAllowedParams(request, allowed, "/v1/responses", p.logger)
}

// ---------------------------------------------------------------------------
// PrepareRequest — simple prompt → Responses API format
// ---------------------------------------------------------------------------

func (p *OpenAIResponsesProvider) PrepareRequest(prompt string, options map[string]interface{}) ([]byte, error) {
	request := map[string]interface{}{
		"model": p.model,
	}

	// System prompt → instructions
	if systemPrompt, ok := options["system_prompt"].(string); ok && systemPrompt != "" {
		request["instructions"] = systemPrompt
	}

	request["input"] = buildResponsesInput(prompt, options)

	// Tools
	p.addToolsToRequest(request, options)

	// Merge options
	merged := mergeOpenAIResponsesOptions(p.model, p.options, options, responsesExcludeKeys)
	for k, v := range merged {
		request[k] = v
	}
	p.finishRequest(request)

	return json.Marshal(request)
}

// ---------------------------------------------------------------------------
// PrepareRequestWithSchema — prompt + JSON schema
// ---------------------------------------------------------------------------

func (p *OpenAIResponsesProvider) PrepareRequestWithSchema(prompt string, options map[string]interface{}, schema interface{}) ([]byte, error) {
	schemaObj, err := normalizeSchema(schema)
	if err != nil {
		return nil, fmt.Errorf("failed to normalize schema: %w", err)
	}

	cleanSchema := cleanSchemaForOpenAI(schemaObj, strictSchemaKeywords(p.schemaKeywords, p.model)) // defined in openai.go

	request := map[string]interface{}{
		"model": p.model,
		"input": buildResponsesInput(prompt, options),
		"text": map[string]interface{}{
			"format": map[string]interface{}{
				"type":   "json_schema",
				"name":   "structured_response",
				"schema": cleanSchema,
				"strict": true,
			},
		},
	}

	if systemPrompt, ok := options["system_prompt"].(string); ok && systemPrompt != "" {
		request["instructions"] = systemPrompt
	}

	p.addToolsToRequest(request, options)

	merged := mergeOpenAIResponsesOptions(p.model, p.options, options, responsesExcludeKeys)
	for k, v := range merged {
		request[k] = v
	}
	p.finishRequest(request)

	return json.Marshal(request)
}

// ---------------------------------------------------------------------------
// PrepareRequestWithMessages — multi-turn conversation
// ---------------------------------------------------------------------------

func (p *OpenAIResponsesProvider) PrepareRequestWithMessages(messages []types.MemoryMessage, options map[string]interface{}) ([]byte, error) {
	request := map[string]interface{}{
		"model": p.model,
	}

	if systemPrompt, ok := options["system_prompt"].(string); ok && systemPrompt != "" {
		request["instructions"] = systemPrompt
	}

	input := p.convertMessagesToInput(messages)
	request["input"] = input

	p.addToolsToRequest(request, options)

	merged := mergeOpenAIResponsesOptions(p.model, p.options, options, responsesExcludeKeys)
	for k, v := range merged {
		request[k] = v
	}
	p.finishRequest(request)

	return json.Marshal(request)
}

// ---------------------------------------------------------------------------
// PrepareRequestWithMessagesAndSchema — multi-turn + schema
// ---------------------------------------------------------------------------

func (p *OpenAIResponsesProvider) PrepareRequestWithMessagesAndSchema(messages []types.MemoryMessage, options map[string]interface{}, schema interface{}) ([]byte, error) {
	schemaObj, err := normalizeSchema(schema)
	if err != nil {
		return nil, fmt.Errorf("failed to normalize schema: %w", err)
	}

	cleanSchema := cleanSchemaForOpenAI(schemaObj, strictSchemaKeywords(p.schemaKeywords, p.model)) // defined in openai.go

	request := map[string]interface{}{
		"model": p.model,
		"text": map[string]interface{}{
			"format": map[string]interface{}{
				"type":   "json_schema",
				"name":   "structured_response",
				"schema": cleanSchema,
				"strict": true,
			},
		},
	}

	if systemPrompt, ok := options["system_prompt"].(string); ok && systemPrompt != "" {
		request["instructions"] = systemPrompt
	}

	input := p.convertMessagesToInput(messages)
	request["input"] = input

	p.addToolsToRequest(request, options)

	merged := mergeOpenAIResponsesOptions(p.model, p.options, options, responsesExcludeKeys)
	for k, v := range merged {
		request[k] = v
	}
	p.finishRequest(request)

	return json.Marshal(request)
}

// convertMessagesToInput converts MemoryMessage slice to Responses API input items.
func (p *OpenAIResponsesProvider) convertMessagesToInput(messages []types.MemoryMessage) []map[string]interface{} {
	var input []map[string]interface{}

	for _, msg := range messages {
		item := map[string]interface{}{
			"role": msg.Role,
		}

		// Tool result messages
		if msg.Role == "tool" && msg.ToolCallID != "" {
			item["type"] = "function_call_output"
			item["call_id"] = msg.ToolCallID
			item["output"] = msg.Content
			delete(item, "role")
			input = append(input, item)
			continue
		}

		// A turn the provider asked to have back verbatim: a reasoning model's tool
		// calls together with the reasoning that produced them. Sent as received, in
		// place of the function_call items rebuilt below, which would drop the
		// reasoning.
		if msg.Role == "assistant" {
			if replayed, ok := replayItemsAsInput(msg.ReplayItems, p.model); ok {
				input = append(input, replayed...)
				continue
			}
		}

		// Assistant messages with tool calls
		if len(msg.ToolCalls) > 0 {
			// Each tool call becomes a separate function_call input item
			for _, tc := range msg.ToolCalls {
				callItem := map[string]interface{}{
					"type":      "function_call",
					"call_id":   tc.ID,
					"name":      tc.Function.Name,
					"arguments": string(tc.Function.Arguments),
				}
				input = append(input, callItem)
			}
			// If the assistant also had text content, add it as a message
			if msg.Content != "" {
				item["content"] = msg.Content
				input = append(input, item)
			}
			continue
		}

		// Multimodal content
		if msg.HasMultiContent() {
			item["content"] = buildResponsesContent(msg.MultiContent, msg.Role)
		} else {
			item["content"] = msg.Content
		}

		input = append(input, item)
	}

	return input
}

// ---------------------------------------------------------------------------
// Response parsing
// ---------------------------------------------------------------------------

func (p *OpenAIResponsesProvider) ParseResponse(body []byte) (string, error) {
	text, _, err := p.parseResponseInternal(body)
	return text, err
}

func (p *OpenAIResponsesProvider) ParseResponseWithUsage(body []byte) (string, *types.ResponseDetails, error) {
	return p.parseResponseInternal(body)
}

func (p *OpenAIResponsesProvider) parseResponseInternal(body []byte) (string, *types.ResponseDetails, error) {
	var response struct {
		ID     string `json:"id"`
		Status string `json:"status"`
		Model  string `json:"model"`
		Output []struct {
			Type   string `json:"type"`
			ID     string `json:"id,omitempty"`
			Status string `json:"status,omitempty"`
			Role   string `json:"role,omitempty"`

			// message content
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text,omitempty"`
				// Carried on a "refusal" part when the model declines; the part has
				// no output_text, so without this the response parses as empty.
				Refusal     string `json:"refusal,omitempty"`
				Annotations []struct {
					Type       string `json:"type"`
					StartIndex int    `json:"start_index,omitempty"`
					EndIndex   int    `json:"end_index,omitempty"`
					URL        string `json:"url,omitempty"`
					Title      string `json:"title,omitempty"`
				} `json:"annotations,omitempty"`
			} `json:"content,omitempty"`

			// function_call fields
			Name      string `json:"name,omitempty"`
			CallID    string `json:"call_id,omitempty"`
			Arguments string `json:"arguments,omitempty"`

			// web_search_call fields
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
		} `json:"output"`
		Usage struct {
			InputTokens        int `json:"input_tokens"`
			OutputTokens       int `json:"output_tokens"`
			TotalTokens        int `json:"total_tokens"`
			InputTokensDetails struct {
				CachedTokens     int `json:"cached_tokens"`
				CacheWriteTokens int `json:"cache_write_tokens"`
				AudioTokens      int `json:"audio_tokens"`
			} `json:"input_tokens_details"`
			OutputTokensDetails struct {
				ReasoningTokens int `json:"reasoning_tokens"`
				AudioTokens     int `json:"audio_tokens"`
			} `json:"output_tokens_details"`
		} `json:"usage"`
		// The tier the request was served on, which scales the price of every count above.
		ServiceTier string `json:"service_tier"`
		// Why a response with status "incomplete" stopped: "max_output_tokens",
		// "content_filter", and others the API adds over time.
		IncompleteDetails *struct {
			Reason string `json:"reason"`
		} `json:"incomplete_details"`
		// Set on status "failed".
		Error *struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
		// Echoed from the request; decides whether item ids can be resolved later.
		Store bool `json:"store"`
	}

	if err := json.Unmarshal(body, &response); err != nil {
		return "", nil, fmt.Errorf("error parsing response: %w", err)
	}

	details := &types.ResponseDetails{
		ID:    response.ID,
		Model: response.Model,
		TokenUsage: types.TokenUsage{
			PromptTokens:     response.Usage.InputTokens,
			CompletionTokens: response.Usage.OutputTokens,
			TotalTokens:      response.Usage.TotalTokens,
			// Reasoning models spend most of their output budget here; without this
			// split the cost of a reasoning call is indistinguishable from a chat one.
			CachedPromptTokens:     response.Usage.InputTokensDetails.CachedTokens,
			ReasoningTokens:        response.Usage.OutputTokensDetails.ReasoningTokens,
			CacheWritePromptTokens: response.Usage.InputTokensDetails.CacheWriteTokens,
			AudioPromptTokens:      response.Usage.InputTokensDetails.AudioTokens,
			AudioCompletionTokens:  response.Usage.OutputTokensDetails.AudioTokens,
		},
		ServiceTier: response.ServiceTier,
	}

	// A truncated response is still a 200 with whatever output it got to. Recording
	// why it stopped is the only way a caller can tell cut-off text from finished
	// text; this is the non-stream counterpart of the stream's finish_reason.
	incompleteReason := ""
	if response.Status == "incomplete" {
		if response.IncompleteDetails != nil {
			incompleteReason = response.IncompleteDetails.Reason
		}
		details.Metadata = map[string]interface{}{
			"status":            response.Status,
			"incomplete_reason": incompleteReason,
		}
	}

	// Collect text, function calls, and web search data
	var textContent strings.Builder
	var functionCalls []string
	var hasWebSearch bool
	var webSearchOutput []interface{}
	var refusal string

	for _, item := range response.Output {
		switch item.Type {
		case "message":
			for _, c := range item.Content {
				if c.Type == "output_text" && c.Text != "" {
					textContent.WriteString(c.Text)
				}
				if c.Type == "refusal" && c.Refusal != "" {
					refusal = c.Refusal
				}
			}

		case "function_call":
			// Preserve structured tool call data on ResponseDetails
			details.ToolCalls = append(details.ToolCalls, types.NewToolCall(item.CallID, item.Name, json.RawMessage(item.Arguments)))

			var args interface{}
			if item.Arguments != "" {
				if err := json.Unmarshal([]byte(item.Arguments), &args); err != nil {
					args = item.Arguments
				}
			}
			fc, err := utils.FormatFunctionCall(item.Name, args)
			if err != nil {
				return "", nil, fmt.Errorf("error formatting function call: %w", err)
			}
			functionCalls = append(functionCalls, fc)

		case "web_search_call":
			hasWebSearch = true
			itemMap := map[string]interface{}{
				"type":   item.Type,
				"id":     item.ID,
				"status": item.Status,
			}
			if item.Action != nil {
				actionMap := map[string]interface{}{"type": item.Action.Type}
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
			webSearchOutput = append(webSearchOutput, itemMap)
		}
	}

	// A response cut off mid-turn may end inside a function call, leaving arguments
	// that are not valid JSON, or after only some of the calls the model meant to
	// make. Neither is safe to run, so a truncated response keeps its text and loses
	// its calls; with no text it ends in types.ErrIncomplete below.
	droppedToolCalls := 0
	if response.Status == "incomplete" && len(details.ToolCalls) > 0 {
		droppedToolCalls = len(details.ToolCalls)
		details.ToolCalls = nil
		functionCalls = nil
		details.Metadata["dropped_tool_calls"] = droppedToolCalls
	}

	// A finished reasoning-model response with tool calls has to go back whole on the
	// next request of the loop; see responsesReplayItems. Decoded a second time, raw,
	// because the items are replayed as received rather than as parsed above.
	if len(details.ToolCalls) > 0 && response.Status != "incomplete" && response.Status != "failed" {
		var raw struct {
			Output []json.RawMessage `json:"output"`
		}
		if err := json.Unmarshal(body, &raw); err == nil {
			details.ReplayItems = responsesReplayItems(p.model, raw.Output, response.Store)
		}
	}

	// If we had web search output, also add the message items for parseWebSearchResponse
	if hasWebSearch {
		for _, item := range response.Output {
			if item.Type == "message" {
				itemMap := map[string]interface{}{
					"type": "message",
					"role": item.Role,
				}
				if len(item.Content) > 0 {
					contentSlice := make([]interface{}, len(item.Content))
					for j, c := range item.Content {
						cm := map[string]interface{}{"type": c.Type}
						if c.Text != "" {
							cm["text"] = c.Text
						}
						if len(c.Annotations) > 0 {
							annSlice := make([]interface{}, len(c.Annotations))
							for k, ann := range c.Annotations {
								annSlice[k] = map[string]interface{}{
									"type":        ann.Type,
									"start_index": ann.StartIndex,
									"end_index":   ann.EndIndex,
									"url":         ann.URL,
									"title":       ann.Title,
								}
							}
							cm["annotations"] = annSlice
						}
						contentSlice[j] = cm
					}
					itemMap["content"] = contentSlice
				}
				webSearchOutput = append(webSearchOutput, itemMap)
			}
		}
		text, details, err := parseResponsesWebSearchOutput(webSearchOutput, details)
		// Same rule as below: a refusal alongside real output never suppresses it,
		// but a search that produced nothing is explained by the refusal.
		if err == nil && text == "" && refusal != "" {
			return "", details, fmt.Errorf("%w: %s", types.ErrRefusal, refusal)
		}
		return text, details, err
	}

	if textContent.Len() > 0 {
		return textContent.String(), details, nil
	}

	if len(functionCalls) > 0 {
		return strings.Join(functionCalls, "\n"), details, nil
	}

	// Checked after text and tool calls so a refusal accompanying real output
	// never suppresses it; alone, it is the reason this response is empty.
	if refusal != "" {
		return "", details, fmt.Errorf("%w: %s", types.ErrRefusal, refusal)
	}

	// A reasoning model spends max_output_tokens on reasoning before it writes
	// anything, so a budget that is too small ends here: status "incomplete", no
	// message item, every output token a reasoning token. Say so — "no content"
	// alone reads as a model or parser fault when the fix is a larger budget.
	switch response.Status {
	case "incomplete":
		return "", details, fmt.Errorf("%w: no content in response (status: incomplete, reason: %q, output_tokens: %d, reasoning_tokens: %d, tool_calls_dropped: %d)",
			types.ErrIncomplete, incompleteReason, response.Usage.OutputTokens, response.Usage.OutputTokensDetails.ReasoningTokens, droppedToolCalls)
	case "failed":
		if response.Error != nil && response.Error.Message != "" {
			return "", details, fmt.Errorf("no content in response (status: failed, error: %s)", response.Error.Message)
		}
		return "", details, fmt.Errorf("no content in response (status: failed)")
	}

	return "", details, fmt.Errorf("no content in response")
}

// parseResponsesWebSearchOutput handles parsing output[] items containing
// web_search_call and message items from the Responses API format.
// This is separate from OpenAIProvider.parseWebSearchResponse (which handles
// the same format within Chat Completions) to avoid touching openai.go.
func parseResponsesWebSearchOutput(output []interface{}, details *types.ResponseDetails) (string, *types.ResponseDetails, error) {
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
			call := types.WebSearchCall{
				Type: itemType,
			}
			if id, ok := itemMap["id"].(string); ok {
				call.ID = id
			}
			if status, ok := itemMap["status"].(string); ok {
				call.Status = status
			}

			if actionData, ok := itemMap["action"].(map[string]interface{}); ok {
				action := &types.WebSearchAction{}
				if t, ok := actionData["type"].(string); ok {
					action.Type = t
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
							source := types.Source{}
							if u, ok := srcMap["url"].(string); ok {
								source.URL = u
							}
							if t, ok := srcMap["title"].(string); ok {
								source.Title = t
							}
							if st, ok := srcMap["type"].(string); ok {
								source.Type = st
							}
							action.Sources = append(action.Sources, source)
						}
					}
				}
				call.Action = action
			}
			webSearchCalls = append(webSearchCalls, call)

		case "message":
			if contentArray, ok := itemMap["content"].([]interface{}); ok {
				for _, c := range contentArray {
					if contentItem, ok := c.(map[string]interface{}); ok {
						if text, ok := contentItem["text"].(string); ok {
							content.WriteString(text)
						}
						if annArray, ok := contentItem["annotations"].([]interface{}); ok {
							for _, a := range annArray {
								if annMap, ok := a.(map[string]interface{}); ok {
									ann := types.Annotation{}
									if t, ok := annMap["type"].(string); ok {
										ann.Type = t
									}
									ann.StartIndex = toInt(annMap["start_index"])
									ann.EndIndex = toInt(annMap["end_index"])
									if u, ok := annMap["url"].(string); ok {
										ann.URL = u
									}
									if t, ok := annMap["title"].(string); ok {
										ann.Title = t
									}
									annotations = append(annotations, ann)
									if ann.Type == "url_citation" {
										citations = append(citations, types.URLCitation(ann))
									}
								}
							}
						}
					}
				}
			}
		}
	}

	if details.Metadata == nil {
		details.Metadata = make(map[string]interface{})
	}
	details.Metadata["web_search_calls"] = webSearchCalls
	details.Metadata["annotations"] = annotations
	details.Metadata["citations"] = citations

	return content.String(), details, nil
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

func (p *OpenAIResponsesProvider) PrepareStreamRequest(prompt string, options map[string]interface{}) ([]byte, error) {
	// Built from PrepareRequest, not assembled separately: a second copy of this
	// logic silently dropped images once already.
	body, err := p.PrepareRequest(prompt, options)
	if err != nil {
		return nil, err
	}
	var request map[string]interface{}
	if err := json.Unmarshal(body, &request); err != nil {
		return nil, err
	}
	request["stream"] = true
	return json.Marshal(request)
}

// PrepareStreamRequestWithMessages preserves structured (system + multi-turn)
// input instead of a flat string: it reuses PrepareRequestWithMessages and enables
// streaming. The Responses API reports usage in its terminal event, so no
// stream_options is needed.
func (p *OpenAIResponsesProvider) PrepareStreamRequestWithMessages(messages []types.MemoryMessage, options map[string]interface{}) ([]byte, error) {
	body, err := p.PrepareRequestWithMessages(messages, options)
	if err != nil {
		return nil, err
	}
	var request map[string]interface{}
	if err := json.Unmarshal(body, &request); err != nil {
		return nil, err
	}
	request["stream"] = true
	return json.Marshal(request)
}

func (p *OpenAIResponsesProvider) ParseStreamResponse(chunk []byte) (string, error) {
	trimmed := bytes.TrimSpace(chunk)
	if len(trimmed) == 0 {
		return "", types.ErrStreamSkip
	}

	// Check for [DONE] marker
	if bytes.Equal(trimmed, []byte("[DONE]")) {
		return "", io.EOF
	}

	// The Responses API uses typed SSE events. The chunk we receive is the
	// JSON data payload. We look for response.output_text.delta events.
	var event struct {
		Type  string `json:"type"`
		Delta string `json:"delta"`
	}

	if err := json.Unmarshal(trimmed, &event); err != nil {
		return "", fmt.Errorf("malformed response: %w", err)
	}

	switch event.Type {
	case "response.output_text.delta":
		return event.Delta, nil
	case "response.completed", "response.incomplete", "response.done":
		return "", io.EOF
	case "":
		// Some events don't have a type at top level — try delta directly
		if event.Delta != "" {
			return event.Delta, nil
		}
		return "", types.ErrStreamSkip
	default:
		// Other event types (response.created, response.in_progress, etc.)
		return "", types.ErrStreamSkip
	}
}

// ParseStreamResponseRich adds usage + finish status. Usage rides the terminal
// event (response.completed/.incomplete/.failed); there is no [DONE] sentinel, so
// the stream ends when the SSE source closes after it.
func (p *OpenAIResponsesProvider) ParseStreamResponseRich(chunk []byte) (types.StreamChunk, error) {
	trimmed := bytes.TrimSpace(chunk)
	if len(trimmed) == 0 {
		return types.StreamChunk{}, types.ErrStreamSkip
	}
	if bytes.Equal(trimmed, []byte("[DONE]")) {
		return types.StreamChunk{}, io.EOF
	}

	var event struct {
		Type        string `json:"type"`
		Delta       string `json:"delta"`
		Message     string `json:"message"` // top-level "error" event
		OutputIndex int    `json:"output_index"`
		Item        struct {
			Type      string `json:"type"`
			ID        string `json:"id"`
			CallID    string `json:"call_id"`
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"item"`
		Response struct {
			Status string `json:"status"`
			// The completed event names the model that served the response.
			Model string `json:"model"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
			ServiceTier string `json:"service_tier"`
			// The terminal event repeats the whole response, output included.
			Output []json.RawMessage `json:"output"`
			Store  bool              `json:"store"`
			Usage  struct {
				InputTokens        int `json:"input_tokens"`
				OutputTokens       int `json:"output_tokens"`
				TotalTokens        int `json:"total_tokens"`
				InputTokensDetails struct {
					CachedTokens     int `json:"cached_tokens"`
					CacheWriteTokens int `json:"cache_write_tokens"`
					AudioTokens      int `json:"audio_tokens"`
				} `json:"input_tokens_details"`
				OutputTokensDetails struct {
					ReasoningTokens int `json:"reasoning_tokens"`
					AudioTokens     int `json:"audio_tokens"`
				} `json:"output_tokens_details"`
			} `json:"usage"`
		} `json:"response"`
	}
	if err := json.Unmarshal(trimmed, &event); err != nil {
		return types.StreamChunk{}, fmt.Errorf("malformed response: %w", err)
	}

	switch event.Type {
	case "response.output_text.delta":
		if event.Delta == "" {
			return types.StreamChunk{}, types.ErrStreamSkip
		}
		return types.StreamChunk{Kind: "text", Text: event.Delta}, nil
	case "response.output_item.added":
		// A function_call output item opens with its call id + name; arguments
		// stream in afterward as response.function_call_arguments.delta events.
		if event.Item.Type == "function_call" {
			id := event.Item.CallID
			if id == "" {
				id = event.Item.ID
			}
			return types.StreamChunk{Kind: "tool_call_delta", ToolCallDelta: &types.ToolCallDelta{
				Index:        event.OutputIndex,
				ID:           id,
				Name:         event.Item.Name,
				ArgsFragment: event.Item.Arguments,
			}}, nil
		}
		return types.StreamChunk{}, types.ErrStreamSkip
	case "response.function_call_arguments.delta":
		return types.StreamChunk{Kind: "tool_call_delta", ToolCallDelta: &types.ToolCallDelta{
			Index:        event.OutputIndex,
			ArgsFragment: event.Delta,
		}}, nil
	case "response.completed", "response.incomplete":
		// Terminal success events carry status + usage together. "incomplete"
		// (e.g. max_output_tokens) is a truncated-but-valid response, the analog of
		// chat finish_reason "length", so it finishes rather than errors.
		u := event.Response.Usage
		// Only a completed response is replayed; a truncated one may end mid-call.
		var replay *types.ReplayItems
		if event.Type == "response.completed" {
			replay = responsesReplayItems(p.model, event.Response.Output, event.Response.Store)
		}
		return types.StreamChunk{
			Kind:         "finish",
			FinishReason: event.Response.Status,
			Model:        event.Response.Model,
			ServiceTier:  event.Response.ServiceTier,
			ReplayItems:  replay,
			Usage: &types.TokenUsage{
				PromptTokens:           u.InputTokens,
				CompletionTokens:       u.OutputTokens,
				TotalTokens:            u.TotalTokens,
				CachedPromptTokens:     u.InputTokensDetails.CachedTokens,
				ReasoningTokens:        u.OutputTokensDetails.ReasoningTokens,
				CacheWritePromptTokens: u.InputTokensDetails.CacheWriteTokens,
				AudioPromptTokens:      u.InputTokensDetails.AudioTokens,
				AudioCompletionTokens:  u.OutputTokensDetails.AudioTokens,
			},
		}, nil
	case "response.failed":
		// The model run failed; surface as an error so a caller treating any
		// finish as success doesn't silently miss it.
		msg := "response failed"
		if event.Response.Error != nil && event.Response.Error.Message != "" {
			msg = event.Response.Error.Message
		}
		return types.StreamChunk{}, fmt.Errorf("responses stream failed: %s", msg)
	case "error":
		// Top-level streaming error event (otherwise swallowed by the default skip).
		msg := event.Message
		if msg == "" {
			msg = "stream error"
		}
		return types.StreamChunk{}, fmt.Errorf("responses stream error: %s", msg)
	case "":
		if event.Delta != "" {
			return types.StreamChunk{Kind: "text", Text: event.Delta}, nil
		}
		return types.StreamChunk{}, types.ErrStreamSkip
	default:
		return types.StreamChunk{}, types.ErrStreamSkip
	}
}

// ---------------------------------------------------------------------------
// Function calling
// ---------------------------------------------------------------------------

func (p *OpenAIResponsesProvider) HandleFunctionCalls(body []byte) ([]byte, error) {
	response := string(body)
	functionCalls, err := utils.ExtractFunctionCalls(response)
	if err != nil {
		return nil, fmt.Errorf("error extracting function calls: %w", err)
	}
	if len(functionCalls) == 0 {
		return nil, fmt.Errorf("no function calls found in response")
	}
	return json.Marshal(functionCalls)
}
