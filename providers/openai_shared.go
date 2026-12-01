package providers

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"github.com/teilomillet/gollm/types"
	"github.com/teilomillet/gollm/utils"
)

// parseOpenAICompatStreamChunk parses one SSE data payload from an OpenAI-shaped chat completions
// stream into a normalized chunk carrying text, tool-call fragments, finish reason, and usage.
//
// Every OpenAI-compatible backend in this package (OpenAI, Groq, Mistral, vLLM, Lambda, Google and
// DeepSeek via embedding, and the generic OpenAI-type provider) streams this same shape, so they
// share one parser rather than each reimplementing it — and, more to the point, rather than each
// silently omitting usage. Unlike the text-only path it does NOT end the stream on finish_reason:
// the usage chunk (choices:[] + usage) arrives after it, followed by [DONE].
func parseOpenAICompatStreamChunk(chunk []byte) (types.StreamChunk, error) {
	trimmed := bytes.TrimSpace(chunk)
	if len(trimmed) == 0 {
		return types.StreamChunk{}, types.ErrStreamSkip
	}
	if bytes.Equal(trimmed, []byte("[DONE]")) {
		return types.StreamChunk{}, io.EOF
	}

	var response struct {
		Choices []struct {
			Delta struct {
				Role      string `json:"role"`
				Content   string `json:"content"`
				ToolCalls []struct {
					Index    int    `json:"index"`
					ID       string `json:"id"`
					Type     string `json:"type"`
					Function struct {
						Name      string `json:"name"`
						Arguments string `json:"arguments"`
					} `json:"function"`
				} `json:"tool_calls"`
			} `json:"delta"`
			FinishReason string `json:"finish_reason"`
		} `json:"choices"`
		Usage *openAICompatUsage `json:"usage"`
		// Every chunk repeats the model that served it, which is the resolved one — a
		// gateway or a moving alias answers with something other than what was asked for.
		Model string `json:"model"`
		// The tier the request was served on, which scales the price of every token.
		ServiceTier string `json:"service_tier"`
	}
	if err := json.Unmarshal(trimmed, &response); err != nil {
		return types.StreamChunk{}, fmt.Errorf("malformed response: %w", err)
	}

	// Final usage-only chunk (choices empty, usage populated).
	if len(response.Choices) == 0 {
		if response.Usage != nil {
			return types.StreamChunk{Kind: "usage", Usage: response.Usage.normalize(), Model: response.Model, ServiceTier: response.ServiceTier}, nil
		}
		return types.StreamChunk{}, types.ErrStreamSkip
	}

	choice := response.Choices[0]
	// Tool-call fragment: the opening delta carries id+name, later deltas carry
	// partial-JSON argument pieces. OpenAI typically streams one tool_calls entry
	// per chunk (each with its own index), but a chunk may carry several; the
	// extras beyond the first are returned as ExtraToolCallDeltas.
	if len(choice.Delta.ToolCalls) > 0 {
		deltas := make([]*types.ToolCallDelta, len(choice.Delta.ToolCalls))
		for i, tc := range choice.Delta.ToolCalls {
			deltas[i] = &types.ToolCallDelta{
				Index:        tc.Index,
				ID:           tc.ID,
				Name:         tc.Function.Name,
				ArgsFragment: tc.Function.Arguments,
			}
		}
		return types.StreamChunk{Kind: "tool_call_delta", ToolCallDelta: deltas[0], ExtraToolCallDeltas: deltas[1:], Model: response.Model, ServiceTier: response.ServiceTier}, nil
	}
	if choice.FinishReason != "" {
		// Some gateways co-locate usage on the finish chunk instead of a separate
		// trailing chunk; capture it here so it isn't dropped.
		finish := types.StreamChunk{Kind: "finish", FinishReason: choice.FinishReason, Model: response.Model, ServiceTier: response.ServiceTier}
		if response.Usage != nil {
			finish.Usage = response.Usage.normalize()
		}
		return finish, nil
	}
	if choice.Delta.Content == "" {
		return types.StreamChunk{}, types.ErrStreamSkip
	}
	return types.StreamChunk{Kind: "text", Text: choice.Delta.Content, Model: response.Model, ServiceTier: response.ServiceTier}, nil
}

// openAICompatUsage is the usage object shared by the OpenAI-shaped APIs, including the cached-input
// and reasoning-output breakdowns that are billed differently from the totals containing them.
type openAICompatUsage struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	TotalTokens         int `json:"total_tokens"`
	PromptTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
		// Cache writes bill at 1.25x the uncached input rate on GPT-5.6 and later
		// families; on earlier ones they were free, so this is a cost that only
		// becomes visible by reading it.
		CacheWriteTokens int `json:"cache_write_tokens"`
		AudioTokens      int `json:"audio_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
		AudioTokens     int `json:"audio_tokens"`
		// Predicted-output accounting. Rejected predictions never appear in the
		// response and are billed at the full output rate anyway, which makes them
		// the easiest tokens in the API to pay for without noticing.
		AcceptedPredictionTokens int `json:"accepted_prediction_tokens"`
		RejectedPredictionTokens int `json:"rejected_prediction_tokens"`
	} `json:"completion_tokens_details"`
}

func (u *openAICompatUsage) normalize() *types.TokenUsage {
	if u == nil {
		return nil
	}
	return &types.TokenUsage{
		PromptTokens:             u.PromptTokens,
		CompletionTokens:         u.CompletionTokens,
		TotalTokens:              u.TotalTokens,
		CachedPromptTokens:       u.PromptTokensDetails.CachedTokens,
		ReasoningTokens:          u.CompletionTokensDetails.ReasoningTokens,
		CacheWritePromptTokens:   u.PromptTokensDetails.CacheWriteTokens,
		AudioPromptTokens:        u.PromptTokensDetails.AudioTokens,
		AudioCompletionTokens:    u.CompletionTokensDetails.AudioTokens,
		AcceptedPredictionTokens: u.CompletionTokensDetails.AcceptedPredictionTokens,
		RejectedPredictionTokens: u.CompletionTokensDetails.RejectedPredictionTokens,
	}
}

// prepareOpenAICompatStreamRequest turns a prepared non-stream request body into a streaming one,
// optionally asking for the trailing usage chunk via stream_options.include_usage.
//
// defaultInclude sets the behaviour when the caller expresses no preference. It is false for the
// providers that gained usage streaming here (Groq, Mistral, vLLM, Lambda, and the generic
// OpenAI-type provider): stream_options is a comparatively recent addition to the OpenAI API, and
// self-hosted backends and compat gateways that predate it reject unknown fields outright, which
// would turn every stream into a 400. Those providers opt in with the "stream_usage" option.
// Providers already known to accept it — OpenAI and OpenRouter — request it by default in their own
// PrepareStreamRequest implementations.
// applySinglePromptMessages fills in the messages array for a one-prompt request and
// consumes the system_prompt key, which providers otherwise copied to the wire
// verbatim — where an OpenAI-shaped endpoint ignores or rejects it, so the system
// prompt never took effect.
//
// Reads the merged body, not the per-request options, so a provider-level prompt
// counts too. A messages array the caller assembled is left alone.
func applySinglePromptMessages(requestBody map[string]interface{}, prompt, role string) {
	system, _ := requestBody["system_prompt"].(string)
	delete(requestBody, "system_prompt")

	if existing, ok := requestBody["messages"]; ok && existing != nil {
		return
	}

	messages := make([]map[string]interface{}, 0, 2)
	if system != "" {
		messages = append(messages, map[string]interface{}{"role": role, "content": system})
	}
	requestBody["messages"] = append(messages, map[string]interface{}{"role": "user", "content": prompt})
}

// applyAnthropicSystemPrompt is the Messages API counterpart: Anthropic takes the
// system prompt in a top-level field and accepts only user and assistant roles in
// messages, so prepending a "system"-role message would be rejected.
func applyAnthropicSystemPrompt(requestBody map[string]interface{}) {
	system, _ := requestBody["system_prompt"].(string)
	delete(requestBody, "system_prompt")
	if system == "" {
		return
	}
	if _, ok := requestBody["system"]; !ok {
		requestBody["system"] = system
	}
}

func prepareOpenAICompatStreamRequest(body []byte, options map[string]interface{}, defaultInclude bool) ([]byte, error) {
	var requestBody map[string]interface{}
	if err := json.Unmarshal(body, &requestBody); err != nil {
		return nil, err
	}
	delete(requestBody, "stream_usage") // control key: must never reach the wire
	requestBody["stream"] = true

	include := defaultInclude
	if v, ok := options["stream_usage"].(bool); ok {
		include = v
	}
	if include {
		requestBody["stream_options"] = map[string]interface{}{"include_usage": true}
	}
	return json.Marshal(requestBody)
}

// optionString extracts a string from an option value, accepting either a plain
// string or a types.ReasoningEffort (the published cross-provider effort enum),
// so callers can pass either form to SetOption("reasoning_effort", ...).
func optionString(v interface{}) (string, bool) {
	switch s := v.(type) {
	case string:
		return s, true
	case types.ReasoningEffort:
		return string(s), true
	}
	return "", false
}

// mergeOpenAIResponsesOptions combines provider defaults with per-request options
// for the Responses API, using max_output_tokens instead of max_completion_tokens.
// max_output_tokens (Responses API naming) instead of max_completion_tokens.
func mergeOpenAIResponsesOptions(model string, providerOpts, requestOpts map[string]interface{}, excludeKeys []string) map[string]interface{} {
	excluded := make(map[string]bool, len(excludeKeys))
	for _, k := range excludeKeys {
		excluded[k] = true
	}

	merged := make(map[string]interface{})

	// Provider defaults first
	for k, v := range providerOpts {
		if !excluded[k] {
			merged[k] = v
		}
	}

	// Request options override
	for k, v := range requestOpts {
		if !excluded[k] {
			merged[k] = v
		}
	}

	// Responses API uses max_output_tokens — convert from max_tokens or max_completion_tokens
	if v, has := merged["max_tokens"]; has {
		merged["max_output_tokens"] = v
		delete(merged, "max_tokens")
	}
	if v, has := merged["max_completion_tokens"]; has {
		merged["max_output_tokens"] = v
		delete(merged, "max_completion_tokens")
	}

	// reasoning_effort: dropped for models that don't take it, clamped to a level the rest
	// actually accept. Nesting under reasoning.effort happens in applyResponsesReasoning.
	applyOpenAIReasoningEffort(model, merged)

	// verbosity: GPT-5 only. Normalized to a plain string here; nesting it under text — where
	// this API expects it — happens in applyResponsesVerbosity once the request body exists.
	applyOpenAIVerbosity(model, merged)

	// Reasoning models reject the whole sampling family, not just temperature.
	stripUnsupportedReasoningParams(model, merged)

	// parallel_tool_calls is unsupported on the o-series and on GPT-5 at minimal effort. This
	// matters more here than on Chat Completions: o3-pro and codex-mini are Responses-only.
	if modelNeedsNoParallelToolCalls(model, merged) {
		delete(merged, "parallel_tool_calls")
	}

	return merged
}

// toInt converts an interface{} value to int, handling both int and float64
// (the latter is what json.Unmarshal produces for numbers in interface{}).
func toInt(v interface{}) int {
	switch n := v.(type) {
	case int:
		return n
	case float64:
		return int(n)
	case int64:
		return int(n)
	default:
		return 0
	}
}

// isOSeriesModel returns true for OpenAI o-series reasoning models (o1, o3, o4-mini, etc.).
// It requires "o" followed by a digit to avoid false positives on unrelated models
// like "ollama-model", "opus-3", or "omni-moderation-latest".
func isOSeriesModel(model string) bool {
	return len(model) >= 2 && model[0] == 'o' && model[1] >= '0' && model[1] <= '9'
}

// isGPT4oOrNewerNonReasoning returns true for GPT-4o variants, GPT-4.1, and GPT-4.5
// — modern non-reasoning models that use max_completion_tokens but support temperature
// and tool_choice. This includes chatgpt-4o-latest.
//
// Known model IDs (as of 2026-03):
//
//	gpt-4o, gpt-4o-mini, gpt-4o-audio-preview, gpt-4o-search-preview, chatgpt-4o-latest
//	gpt-4.1, gpt-4.1-mini, gpt-4.1-nano
//	gpt-4.5-preview
func isGPT4oOrNewerNonReasoning(model string) bool {
	return strings.HasPrefix(model, "gpt-4o") ||
		strings.HasPrefix(model, "gpt-4.1") ||
		strings.HasPrefix(model, "gpt-4.5") ||
		strings.HasPrefix(model, "chatgpt-4o")
}

// isGPT5ChatModel returns true for the non-reasoning chat variants gpt-5-chat and
// gpt-5-chat-latest. They are GPT-5 models that reject reasoning_effort outright
// ("Invalid 'reasoning_effort' for non-reasoning model: gpt-5-chat-latest"), so every
// reasoning-only parameter has to be withheld from them.
//
// Deliberately anchored to the "gpt-5-chat" prefix rather than "chat" anywhere: gpt-5.1-chat
// and later chat variants DO support reasoning effort, so a looser match would strip a
// parameter those models accept.
func isGPT5ChatModel(model string) bool {
	return strings.HasPrefix(model, "gpt-5-chat")
}

// isCodexMiniModel returns true for the codex-mini reasoning model, which supports
// reasoning_effort but matches none of the naming patterns above — it is neither o<digit>
// nor gpt-prefixed.
func isCodexMiniModel(model string) bool {
	return strings.HasPrefix(model, "codex-mini")
}

// isO1MiniModel returns true for o1-mini, the one reasoning model that does not accept
// reasoning_effort at all.
func isO1MiniModel(model string) bool {
	return strings.HasPrefix(model, "o1-mini")
}

// gpt5MinorVersion returns the minor version of a GPT-5 model id — 0 for "gpt-5" and
// "gpt-5-mini", 1 for "gpt-5.1-codex", 6 for "gpt-5.6-sol" — and whether the model is a
// GPT-5 at all. Which reasoning_effort values a model accepts depends on this number, not
// on the family alone.
func gpt5MinorVersion(model string) (int, bool) {
	if !isGPT5Model(model) {
		return 0, false
	}
	rest := model[len("gpt-5"):]
	if !strings.HasPrefix(rest, ".") {
		return 0, true // "gpt-5", "gpt-5-mini", "gpt-5-pro", …
	}
	minor := 0
	digits := 0
	for _, c := range rest[1:] {
		if c < '0' || c > '9' {
			break
		}
		minor = minor*10 + int(c-'0')
		digits++
	}
	if digits == 0 {
		return 0, true
	}
	return minor, true
}

// isGPT5Model returns true for GPT-5 family models (gpt-5, gpt-5.1, gpt-5.4, etc.).
// Most are reasoning-capable; see isGPT5ChatModel for the exception.
//
// Known model IDs (as of 2026-12):
//
//	gpt-5, gpt-5-mini, gpt-5-nano, gpt-5-pro, gpt-5-codex, gpt-5-chat-latest
//	gpt-5.1, gpt-5.1-codex, gpt-5.2, gpt-5.2-pro, gpt-5.3-codex
//	gpt-5.4, gpt-5.4-pro, gpt-5.4-mini, gpt-5.4-nano, gpt-5.5
//	gpt-5.6-luna, gpt-5.6-terra, gpt-5.6-sol
//
// GPT-6 ids are deliberately not matched here; see isGPT6OrLaterModel.
func isGPT5Model(model string) bool {
	return strings.HasPrefix(model, "gpt-5")
}

// openAIGPTVersion parses the version out of a "gpt-<major>[.<minor>]…" id: (5, 4) for
// "gpt-5.4-mini", (6, 0) for "gpt-6-luna", (6, 1) for "gpt-6.1-terra-2026-09-10". It
// reports false for ids whose version is not a plain number — "gpt-4o", "gpt-image-2",
// "gpt-realtime-2.1" — because those name a product line, not a point on this scale.
//
// gpt5MinorVersion stays the source of truth for GPT-5: its rules are bounds on the
// GPT-5 minor version, and the GPT-6 lineup does not continue them (see
// supportsEffortNone and ModelRequiresResponsesForTools).
func openAIGPTVersion(model string) (major, minor int, ok bool) {
	if !strings.HasPrefix(model, "gpt-") {
		return 0, 0, false
	}
	rest := model[len("gpt-"):]
	major, n := leadingDigits(rest)
	if n == 0 {
		return 0, 0, false
	}
	rest = rest[n:]
	switch {
	case n == 2 && (rest == "" || rest[0] == '-'):
		// Azure deployment names drop the dot: "gpt-35-turbo" is gpt-3.5-turbo and
		// "gpt-41-mini" is gpt-4.1-mini. They reach this provider through proxies and
		// custom endpoints. Read as majors 35 and 41 they would count as models newer
		// than GPT-6 and lose max_tokens, sampling and tools on Chat Completions.
		return major / 10, major % 10, true
	case n > 2:
		return 0, 0, false // no numbered family is this far out; not a version
	case rest == "" || rest[0] == '-':
		return major, 0, true // "gpt-6", "gpt-6-luna"
	case rest[0] != '.':
		return 0, 0, false // "gpt-4o": the digit is part of a name
	}
	minor, _ = leadingDigits(rest[1:])
	return major, minor, true
}

// leadingDigits reads the decimal number s starts with and how many bytes it spans.
func leadingDigits(s string) (value, n int) {
	for n < len(s) && s[n] >= '0' && s[n] <= '9' {
		value = value*10 + int(s[n]-'0')
		n++
	}
	return value, n
}

// openAIGPTTier returns the tier named in a GPT id — "luna", "terra", "sol" or "astra",
// smallest to largest — or "" when the id names none ("gpt-6", "gpt-5.4-mini",
// "gpt-6-cyber"). From GPT-5.6 on the tier, not a -mini/-nano suffix, is what separates
// the models of one version, and within GPT-6 it decides rules the version alone does
// not: see supportsEffortNone and ModelRequiresResponsesForTools.
//
// Matched as a whole segment, so a dated snapshot ("gpt-6-luna-2026-09-10") or a
// configuration suffix ("gpt-6.2-sol-healthcare") reports the same tier as its alias.
func openAIGPTTier(model string) string {
	if _, _, ok := openAIGPTVersion(model); !ok {
		return ""
	}
	for _, segment := range strings.Split(model, "-")[2:] {
		switch segment {
		case "luna", "terra", "sol", "astra":
			return segment
		}
	}
	return ""
}

// isGPT6OrLaterModel returns true for GPT-6 and every later numbered family. All of them
// are reasoning models, so they take the reasoning-model parameter set: max_completion_tokens,
// reasoning_effort, and none of the sampling family.
//
// A lower bound rather than a "gpt-6" prefix so the next major does not fall back to
// the legacy parameter set, which is how GPT-6 itself was first mishandled: the checks
// keyed on "gpt-5", and a GPT-6 request went out with max_tokens and temperature.
//
// Known model IDs (as of 2026-12):
//
//	gpt-6-luna, gpt-6-sol, gpt-6-astra
//	gpt-6.1-terra, gpt-6.1-sol
//	gpt-6.2-sol, gpt-6.2-astra
func isGPT6OrLaterModel(model string) bool {
	major, _, ok := openAIGPTVersion(model)
	return ok && major >= 6
}

// isOpenAIFamilyModel reports whether a model id belongs to OpenAI's own catalogue.
//
// It exists because GoogleProvider and DeepSeekProvider embed OpenAIProvider to reuse the
// OpenAI-shaped wire format, and therefore inherit its SetOption. Their model ids
// ("gemini-2.5-flash", "deepseek-reasoner") must not be run through OpenAI's per-model
// parameter rules, which would strip parameters those providers accept.
func isOpenAIFamilyModel(model string) bool {
	return strings.HasPrefix(model, "gpt-") ||
		strings.HasPrefix(model, "chatgpt-") ||
		isOSeriesModel(model) ||
		isCodexMiniModel(model)
}

// modelNeedsMaxCompletionTokens checks if the model requires max_completion_tokens
// instead of max_tokens. All modern models (o-series, GPT-4o+, GPT-5, GPT-6) use this.
func modelNeedsMaxCompletionTokens(model string) bool {
	return isOSeriesModel(model) || isGPT4oOrNewerNonReasoning(model) || isGPT5Model(model) ||
		isGPT6OrLaterModel(model)
}

// modelNeedsReasoningEffort checks if a given model supports the reasoning_effort parameter.
// The o-series (except o1-mini), codex-mini, and the GPT-5 and GPT-6 families support it;
// GPT-4o/4.1 and the non-reasoning gpt-5-chat variants do not.
func modelNeedsReasoningEffort(model string) bool {
	if isO1MiniModel(model) || isGPT5ChatModel(model) {
		return false
	}
	return isOSeriesModel(model) || isCodexMiniModel(model) || isGPT5Model(model) ||
		isGPT6OrLaterModel(model)
}

// modelSupportsVerbosity reports whether the model accepts the verbosity parameter, which hints
// how expansive the prose should be ("low", "medium", "high"). It is a GPT-5 and GPT-6 reasoning
// feature: the o-series, every earlier family, and the non-reasoning gpt-5-chat variants reject
// it, so it must be stripped rather than passed through.
//
// OpenAI does not document it for GPT-6, but all seven published GPT-6 ids accept it on both
// endpoints (live API, 2026-12-01). A later major is not assumed to: dropping the parameter
// never fails a request, and sending it to a model that lacks it does.
func modelSupportsVerbosity(model string) bool {
	if isGPT5Model(model) {
		return !isGPT5ChatModel(model)
	}
	major, _, ok := openAIGPTVersion(model)
	return ok && major == 6
}

// applyOpenAIVerbosity drops a verbosity option the model cannot take, leaving a valid one in
// place. Like applyOpenAIReasoningEffort it is a no-op for non-OpenAI catalogues: Google and
// DeepSeek embed OpenAIProvider for its wire format, and OpenAI's per-model rules say nothing
// about their model ids, so judging their options by those rules would delete a caller's setting
// on a provider OpenAI has no say over.
func applyOpenAIVerbosity(model string, opts map[string]interface{}) {
	if !isOpenAIFamilyModel(model) {
		return
	}
	v, has := opts["verbosity"]
	if !has {
		return
	}
	// Only GPT-5 reasoning models accept it, and only at low/medium/high — an out-of-range
	// value is a 400 for the whole request, so it is dropped rather than sent.
	str, ok := optionString(v)
	if !modelSupportsVerbosity(model) || !ok || !validVerbosity(str) {
		delete(opts, "verbosity")
		return
	}
	opts["verbosity"] = str
}

// validVerbosity reports whether v is one of the values the API accepts. Anything else is dropped
// rather than sent, since an unknown value is a 400 for the whole request.
func validVerbosity(v string) bool {
	return v == "low" || v == "medium" || v == "high"
}

// applyResponsesVerbosity moves a flat verbosity option into text.verbosity, which is where the
// Responses API expects it — sent at the top level it is an unknown parameter and rejects the whole
// request. It merges into an existing text object rather than replacing it, because that object may
// already carry the structured-output format.
func applyResponsesVerbosity(request map[string]interface{}) {
	v, has := request["verbosity"]
	if !has {
		return
	}
	delete(request, "verbosity")
	str, ok := v.(string)
	if !ok || str == "" {
		return
	}
	text, _ := request["text"].(map[string]interface{})
	if text == nil {
		text = map[string]interface{}{}
	}
	text["verbosity"] = str
	request["text"] = text
}

// Which reasoning_effort values a model actually accepts, per the published support matrix.
// Sending an unsupported level is a 400 for the whole request, so callers pass the canonical
// cross-provider level (types.ReasoningEffort) and it is clamped here to something the model
// takes — the enum has always documented this clamping; these predicates are what implement it.

// supportsEffortNone reports whether "none" is accepted, i.e. reasoning can be switched off.
// GPT-5.1 through 5.6, then exactly three GPT-6 models: gpt-6-luna, gpt-6-sol and
// gpt-6.1-terra.
//
// A list past GPT-5, not a bound: no rule on version or tier describes it. gpt-6-astra
// rejects "none" while its 6.0 siblings accept it, gpt-6.1-sol rejects it while
// gpt-6.1-terra accepts it, and the whole 6.2 line rejects it. Any other GPT-6 — a
// later release, or a gated variant such as gpt-6-cyber — is assumed to always reason:
// "none" then clamps to "low", which every reasoning model accepts, where a wrongly
// sent "none" fails the whole request.
func supportsEffortNone(model string) bool {
	if minor, ok := gpt5MinorVersion(model); ok {
		return minor >= 1
	}
	major, minor, ok := openAIGPTVersion(model)
	if !ok || major != 6 {
		return false
	}
	tier := openAIGPTTier(model)
	switch minor {
	case 0:
		return tier == "luna" || tier == "sol"
	case 1:
		return tier == "terra"
	}
	return false
}

// gpt6TakesToolsOnChatAtEffortNone reports the GPT-6 models whose function tools
// /v1/chat/completions still accepts, on the same condition as gpt-5.6: reasoning
// switched off. They are exactly the ones that have a "none" level — gpt-6-luna,
// gpt-6-sol and gpt-6.1-terra.
//
// The endpoint applies one rule to every GPT-6: "Function tools with reasoning_effort
// are not supported for <model> in /v1/chat/completions. To use function tools, use
// /v1/responses or set reasoning_effort to 'none'". A model that rejects "none" has
// no way to satisfy it. Verified against the live API on 2026-12-01: with tools and
// "none", these three return a tool call and the other four return 400.
//
// OpenAI's model page for gpt-6.1-terra says "tool calling requires the Responses
// API". The API does not enforce that today. If it starts to, this is the function to
// narrow, and TestOpenAIGPT6Live's raw "tools, effort=none" row is what will show it.
func gpt6TakesToolsOnChatAtEffortNone(model string) bool {
	major, _, ok := openAIGPTVersion(model)
	return ok && major == 6 && supportsEffortNone(model)
}

// supportsEffortMinimal reports whether "minimal" is accepted. It exists only on the original
// GPT-5 reasoning models and was dropped from gpt-5.1 onward; gpt-5-codex never had it.
func supportsEffortMinimal(model string) bool {
	minor, ok := gpt5MinorVersion(model)
	return ok && minor == 0 && !strings.HasPrefix(model, "gpt-5-codex")
}

// supportsEffortXHigh reports whether "xhigh" is accepted: gpt-5.4 and later, plus
// gpt-5.1-codex-max which introduced the level, and every GPT-6.
func supportsEffortXHigh(model string) bool {
	if strings.HasPrefix(model, "gpt-5.1-codex-max") || isGPT6OrLaterModel(model) {
		return true
	}
	minor, ok := gpt5MinorVersion(model)
	return ok && minor >= 4
}

// supportsEffortMax reports whether "max" is accepted: gpt-5.6 and later, and every GPT-6.
func supportsEffortMax(model string) bool {
	if isGPT6OrLaterModel(model) {
		return true
	}
	minor, ok := gpt5MinorVersion(model)
	return ok && minor >= 6
}

// normalizeOpenAIReasoningEffort maps a canonical effort level onto one the model accepts,
// clamping the ends of the scale inward rather than rejecting them. It reports false when the
// value cannot be used at all, in which case the caller drops the parameter.
//
// gpt-5-pro is the one model with a fixed level: it only runs at "high", and passing anything
// else is an error, so every level resolves there.
func normalizeOpenAIReasoningEffort(model, effort string) (string, bool) {
	// Not an OpenAI model: an embedded provider (Google, DeepSeek) is using the OpenAI wire
	// format with its own catalogue, and OpenAI's per-model rules say nothing about it.
	if !isOpenAIFamilyModel(model) {
		return effort, true
	}
	if !modelNeedsReasoningEffort(model) {
		return "", false
	}

	resolved, ok := resolveEffortLevel(model, effort)
	if !ok {
		return "", false
	}
	// A pinned model overrides the resolution, but only once the level is known to be a level
	// at all — an unrecognized value is dropped here exactly as it is everywhere else, rather
	// than silently honored as the pinned level.
	if pinned, isPinned := pinnedEffortModel(model); isPinned {
		return pinned, true
	}
	return resolved, true
}

// resolveEffortLevel clamps a canonical level to the nearest one the model accepts, reporting
// false for anything that is not a level.
func resolveEffortLevel(model, effort string) (string, bool) {
	switch effort {
	case string(types.ReasoningEffortMax):
		if supportsEffortMax(model) {
			return "max", true
		}
		if supportsEffortXHigh(model) {
			return "xhigh", true
		}
		return "high", true
	case string(types.ReasoningEffortXHigh):
		if supportsEffortXHigh(model) {
			return "xhigh", true
		}
		return "high", true
	case string(types.ReasoningEffortHigh), string(types.ReasoningEffortMedium), string(types.ReasoningEffortLow):
		// Accepted by every model that takes the parameter at all.
		return effort, true
	case string(types.ReasoningEffortMinimal):
		if supportsEffortMinimal(model) {
			return "minimal", true
		}
		// The nearest level that still runs: "none" would change the semantics more.
		return "low", true
	case string(types.ReasoningEffortNone):
		if supportsEffortNone(model) {
			return "none", true
		}
		if supportsEffortMinimal(model) {
			return "minimal", true
		}
		return "low", true
	default:
		// Unrecognized value: dropping it beats sending a 400 for the whole request.
		return "", false
	}
}

// pinnedEffortModel returns the single level a model is locked to, if it has one. gpt-5-pro only
// runs at "high" and rejects anything else, default included.
func pinnedEffortModel(model string) (string, bool) {
	if strings.HasPrefix(model, "gpt-5-pro") {
		return "high", true
	}
	return "", false
}

// ModelRejectsToolsOnChatCompletions reports whether a model returns 400 on
// /v1/chat/completions when function tools are combined with reasoning:
//
//	Function tools with reasoning_effort are not supported for gpt-5.6-sol in
//	/v1/chat/completions. To use function tools, use /v1/responses or set
//	reasoning_effort to 'none'
//
// This contradicts the endpoint table, which lists Chat Completions as supported —
// and it is, for plain text. gpt-5.4 and gpt-5.5 fail only on an explicit
// reasoning_effort; the gpt-5.6 line reasons by default and fails without one. A
// bound, not an id list, so later releases inherit it.
//
// Shared by applyOpenAIToolReasoningCarveOut and the caller-selected transport
// policy; it does not drive automatic routing.
//
// OpenAI has not documented this. Reproduced 2026-08-25 across litellm (#33221),
// LibreChat (#14231, #14355), pipecat (#4043) and ruby_llm (#785) — re-check
// before removing.
//
// Every GPT-6 is affected too, in one of two strengths. The ones with a "none" level
// (gpt-6-luna, gpt-6-sol, gpt-6.1-terra) behave like gpt-5.6: tools are accepted once
// reasoning_effort is "none". The rest have no such way out; see
// ModelRequiresResponsesForTools, which is the stricter subset.
func ModelRejectsToolsOnChatCompletions(model string) bool {
	// The non-reasoning chat variants have no reasoning to conflict with tools.
	// Matched on a "chat" segment rather than isGPT5ChatModel, which is anchored
	// to the "gpt-5-chat" prefix and so can only ever match minor 0 — below this
	// bound already. A future "gpt-5.6-chat-latest" needs this to exclude it.
	if hasModelSegment(model, "chat") {
		return false
	}
	if isGPT6OrLaterModel(model) {
		return true
	}
	minor, isGPT5 := gpt5MinorVersion(model)
	return isGPT5 && minor >= 4
}

// ModelRequiresResponsesForTools reports whether function tools on this model are
// served by /v1/responses alone: the GPT-6 models that always reason — gpt-6-astra,
// gpt-6.1-sol and the 6.2 line. /v1/chat/completions still answers plain text for
// them, but accepts function tools only at reasoning_effort "none", a level these
// models reject, so pinning the effort, the escape applyOpenAIToolReasoningCarveOut
// uses for gpt-5.4 through gpt-6.1-terra, does not exist here.
//
// A caller that picks the transport per request (one client per request, tools known
// up front) should send such a request through "openai-responses" whenever this is
// true, whatever its tool-reasoning policy says: there is no speed-preferring
// alternative to fall back on. The Chat Completions builders refuse the combination
// with ErrToolsRequireResponsesAPI instead of sending a request that cannot succeed.
//
// The default for GPT-6 and later, with the exceptions listed rather than the other
// way round: a release or variant this code has not seen inherits it. Guessing
// wrong in this direction costs a slower transport that still works; the other
// direction is a 400.
func ModelRequiresResponsesForTools(model string) bool {
	if !isGPT6OrLaterModel(model) || hasModelSegment(model, "chat") {
		return false
	}
	return !gpt6TakesToolsOnChatAtEffortNone(model)
}

// ErrToolsRequireResponsesAPI is returned by the Chat Completions request builders when
// a request carries function tools for a model that only accepts them on /v1/responses
// (see ModelRequiresResponsesForTools). Match it with errors.Is to retry the request on
// the "openai-responses" provider.
var ErrToolsRequireResponsesAPI = errors.New("function tools require the Responses API for this model")

// checkOpenAIChatToolSupport fails a Chat Completions request that OpenAI would reject
// for combining function tools with a Responses-only-for-tools model. Failing here names
// the fix; the API's 400 names only the symptom.
func checkOpenAIChatToolSupport(model string, options map[string]interface{}) error {
	if !ModelRequiresResponsesForTools(model) || !hasOpenAIFunctionTools(options) {
		return nil
	}
	return fmt.Errorf("%w: %s takes function tools on /v1/responses only; "+
		"send tool-carrying requests through the \"openai-responses\" provider", ErrToolsRequireResponsesAPI, model)
}

// hasOpenAIFunctionTools reports whether any tool will actually reach the Chat
// Completions body. web_search is filtered out before the body is built, so a
// request carrying only that one sends no tools and is not restricted.
func hasOpenAIFunctionTools(options map[string]interface{}) bool {
	tools, ok := options["tools"].([]utils.Tool)
	if !ok {
		return false
	}
	for _, tool := range tools {
		if tool.Type != "web_search" {
			return true
		}
	}
	return false
}

// applyOpenAIToolReasoningCarveOut keeps a tool-carrying request from being rejected
// by pinning reasoning_effort to "none"; see ModelRejectsToolsOnChatCompletions.
//
// Scope differs by model, because the two failure shapes need different handling:
//
//   - gpt-5.4 and gpt-5.5 fail only on an explicit reasoning_effort, so with none
//     supplied there is nothing to fix and the model keeps its default reasoning.
//     Pinning "none" there would disable reasoning to avoid an error that would
//     not have occurred.
//   - The gpt-5.6 line reasons by default and fails regardless, so the parameter
//     must be sent — omitting it is not equivalent to "none".
//
// Every model handled here accepts "none". Losing reasoning is a real capability
// reduction, so it logs whenever it happens, including the gpt-5.6 case where the
// caller set nothing and the model's default reasoning is what gets turned off.
// Callers wanting both should select the Responses transport.
//
// Models that take tools on /v1/responses only are left alone: "none" does not make
// their tools acceptable here, and most reject the level itself. checkOpenAIChatToolSupport has already refused such a
// request by the time a builder gets here.
//
// Runs after applyOpenAIReasoningEffort to override the level it normalized, and
// takes the raw options because the merged map excludes "tools".
func applyOpenAIToolReasoningCarveOut(model string, merged, options map[string]interface{}, logger utils.Logger) {
	if !ModelRejectsToolsOnChatCompletions(model) || ModelRequiresResponsesForTools(model) ||
		!hasOpenAIFunctionTools(options) {
		return
	}

	previous, had := merged["reasoning_effort"]
	if !had && !modelReasonsByDefaultWithTools(model) {
		return
	}
	merged["reasoning_effort"] = string(types.ReasoningEffortNone)

	if logger == nil {
		return
	}
	if !had {
		logger.Warn("Reasoning disabled: this model reasons by default and rejects function tools "+
			"combined with reasoning on /v1/chat/completions. Use the openai-responses provider "+
			"to keep reasoning with tools.", "model", model)
		return
	}
	if effort, ok := optionString(previous); ok && effort != string(types.ReasoningEffortNone) {
		logger.Warn("Reasoning disabled: this model rejects function tools combined with reasoning "+
			"on /v1/chat/completions. Use the openai-responses provider to keep reasoning with tools.",
			"model", model, "requested_reasoning_effort", effort)
	}
}

// modelReasonsByDefaultWithTools reports whether a model reasons without being
// asked, so a tool-carrying request fails even with reasoning_effort omitted. True
// from gpt-5.6 on, GPT-6 included; earlier affected models fail only on an explicit
// level.
func modelReasonsByDefaultWithTools(model string) bool {
	if isGPT6OrLaterModel(model) {
		return true
	}
	minor, ok := gpt5MinorVersion(model)
	return ok && minor >= 6
}

// applyOpenAIReasoningEffort normalizes or removes the reasoning_effort entry in a prepared
// option map, so every request-building path gates the parameter the same way.
func applyOpenAIReasoningEffort(model string, opts map[string]interface{}) {
	v, has := opts["reasoning_effort"]
	if !has {
		return
	}
	str, ok := optionString(v)
	if !ok {
		delete(opts, "reasoning_effort")
		return
	}
	normalized, ok := normalizeOpenAIReasoningEffort(model, str)
	if !ok {
		delete(opts, "reasoning_effort")
		return
	}
	opts["reasoning_effort"] = normalized
}

// reasoningUnsupportedParams are the sampling controls reasoning models reject outright. Sending
// any of them fails the whole request, and they arrive by way of generic per-request options, so
// they are stripped rather than forwarded. (max_tokens is handled separately, by conversion to
// max_completion_tokens/max_output_tokens rather than removal.)
var reasoningUnsupportedParams = []string{
	"temperature", "top_p", "presence_penalty", "frequency_penalty",
	"logprobs", "top_logprobs", "logit_bias",
}

// stripUnsupportedReasoningParams removes the sampling controls a reasoning model rejects.
func stripUnsupportedReasoningParams(model string, opts map[string]interface{}) {
	if !isOpenAIFamilyModel(model) || !modelNeedsNoTemperature(model) {
		return
	}
	for _, key := range reasoningUnsupportedParams {
		delete(opts, key)
	}
}

// applyResponsesReasoning moves a flat reasoning_effort option into reasoning.effort, which is
// where the Responses API expects it — sent flat it is an unknown parameter and rejects the whole
// request. It merges into an existing reasoning object rather than replacing it, so a caller's
// reasoning.summary survives.
func applyResponsesReasoning(request map[string]interface{}) {
	v, has := request["reasoning_effort"]
	if !has {
		return
	}
	delete(request, "reasoning_effort")
	str, ok := v.(string)
	if !ok || str == "" {
		return
	}
	reasoning, _ := request["reasoning"].(map[string]interface{})
	if reasoning == nil {
		reasoning = map[string]interface{}{}
	}
	reasoning["effort"] = str
	request["reasoning"] = reasoning
}

// modelAppendsInstructionsAfterInput reports whether the Responses API places the
// top-level instructions field after input for this model instead of before it:
// gpt-6.2 and later. Prompt caching matches on a prefix, so instructions placed last
// are never part of one — a system prompt sent that way is billed uncached on every
// request, however stable it is. OpenAI's migration guidance for these models is to
// send reusable instructions as a developer message at the head of input and keep
// instructions for guidance that applies to one request only.
func modelAppendsInstructionsAfterInput(model string) bool {
	major, minor, ok := openAIGPTVersion(model)
	return ok && (major > 6 || (major == 6 && minor >= 2))
}

// applyResponsesInstructionsPlacement moves instructions to a developer message at
// the head of input for the models where the top-level field defeats prompt caching;
// see modelAppendsInstructionsAfterInput. gollm's system prompt is the stable part of
// a request by construction, so it always belongs in the cacheable prefix.
//
// An input it does not recognize — one a caller supplied whole through the options —
// is left as it was, instructions included: a slower request beats a rewritten one.
//
// Left alone as well when the server holds the conversation (previous_response_id or
// conversation) or may come to (store true, which is how the first turn of a chain
// looks). Instructions apply to one request and are not stored; an input message is,
// so moving the prompt there would put a copy of it in the stored history, and every
// later turn of the chain would send the prompt on top of that copy.
func applyResponsesInstructionsPlacement(model string, request map[string]interface{}) {
	if !modelAppendsInstructionsAfterInput(model) {
		return
	}
	if stored, _ := request["store"].(bool); stored {
		return
	}
	for _, key := range []string{"previous_response_id", "conversation"} {
		if v, ok := request[key]; ok && v != nil && v != "" {
			return
		}
	}
	instructions, ok := request["instructions"].(string)
	if !ok || instructions == "" {
		return
	}
	developer := map[string]interface{}{"role": "developer", "content": instructions}

	switch input := request["input"].(type) {
	case string:
		request["input"] = []map[string]interface{}{developer, {"role": "user", "content": input}}
	case []map[string]interface{}:
		request["input"] = append([]map[string]interface{}{developer}, input...)
	default:
		return
	}
	delete(request, "instructions")
}

// responsesReplayItems picks out of a response's output the items a tool loop has to
// send back on its next request: when a reasoning model returns function calls, its
// reasoning items belong to those calls, and the documented stateless flow is to
// return every output item in its original order ahead of the tool results. Without
// them the model starts its reasoning over on each step of the loop.
//
// Returns nil unless the output holds both a reasoning item and a function call —
// for every other response the items the provider rebuilds from the message are
// equivalent, and nothing changes. Also nil when a reasoning item could not be
// replayed: with store false the API resolves no item ids, so a reasoning item is
// only usable if it carries its own encrypted_content.
//
// OpenAI's catalogue only. xAI shares this provider's wire format and returns
// encrypted reasoning too, but replaying it there is untested, so its tool loops stay
// as they were.
func responsesReplayItems(model string, output []json.RawMessage, stored bool) *types.ReplayItems {
	if !isOpenAIFamilyModel(model) {
		return nil
	}
	var (
		items                      []json.RawMessage
		hasReasoning, hasFunctions bool
	)
	for _, raw := range output {
		var item struct {
			Type             string `json:"type"`
			EncryptedContent string `json:"encrypted_content"`
		}
		if err := json.Unmarshal(raw, &item); err != nil {
			return nil
		}
		switch item.Type {
		case "reasoning":
			if item.EncryptedContent == "" && !stored {
				return nil
			}
			hasReasoning = true
		case "function_call":
			hasFunctions = true
		case "message":
		default:
			// Built-in tool calls and anything newer are not part of a function
			// tool loop; replaying half of a mixed output is worse than none.
			return nil
		}
		items = append(items, raw)
	}
	if !hasReasoning || !hasFunctions {
		return nil
	}
	return &types.ReplayItems{Model: model, Items: items}
}

// replayItemsAsInput decodes replay items into input items for a request to model. It
// reports false — leaving the caller to rebuild the turn from the message — when there
// is nothing to replay, when the items came from another model, whose encrypted
// reasoning this one cannot read, or when any item is not a JSON object.
func replayItemsAsInput(replay *types.ReplayItems, model string) ([]map[string]interface{}, bool) {
	if replay == nil || len(replay.Items) == 0 || replay.Model != model {
		return nil, false
	}
	out := make([]map[string]interface{}, 0, len(replay.Items))
	for _, raw := range replay.Items {
		var item map[string]interface{}
		if err := json.Unmarshal(raw, &item); err != nil || item == nil {
			return nil, false
		}
		// Only what responsesReplayItems captures is sent back. The items travel
		// through the caller, and may have been stored or deserialized on the way;
		// an assistant turn must not be able to smuggle in, say, a developer message.
		switch item["type"] {
		case "reasoning", "function_call":
		case "message":
			if role, _ := item["role"].(string); role != "assistant" {
				return nil, false
			}
		default:
			return nil, false
		}
		out = append(out, item)
	}
	return out, true
}

// responsesEncryptedReasoning is the include value that makes a response carry each
// reasoning item's encrypted_content.
const responsesEncryptedReasoning = "reasoning.encrypted_content"

// applyResponsesEncryptedReasoning asks for encrypted reasoning on the requests whose
// answer may have to be replayed: a reasoning model, function tools, and no server-side
// storage. responsesReplayItems can only hand back a reasoning item that carries its
// own encrypted_content, and without it a tool loop silently falls back to dropping
// the reasoning.
//
// OpenAI's current guide says stateless responses include it by default and that this
// include value is accepted but no longer required. It is sent anyway: it costs
// nothing where it is redundant, and it is what the o-series and GPT-5 documentation
// required. A caller's own include entries are kept.
func applyResponsesEncryptedReasoning(model string, request map[string]interface{}) {
	if !isOpenAIFamilyModel(model) || !modelNeedsReasoningEffort(model) {
		return
	}
	if stored, _ := request["store"].(bool); stored {
		return
	}
	tools, _ := request["tools"].([]map[string]interface{})
	hasFunction := false
	for _, tool := range tools {
		if tool["type"] == "function" {
			hasFunction = true
			break
		}
	}
	if !hasFunction {
		return
	}

	switch include := request["include"].(type) {
	case nil:
		request["include"] = []string{responsesEncryptedReasoning}
	case []string:
		for _, v := range include {
			if v == responsesEncryptedReasoning {
				return
			}
		}
		request["include"] = append(append([]string{}, include...), responsesEncryptedReasoning)
	case []interface{}:
		for _, v := range include {
			if v == responsesEncryptedReasoning {
				return
			}
		}
		request["include"] = append(append([]interface{}{}, include...), responsesEncryptedReasoning)
	}
}

// unquoteToolArguments returns a Chat Completions tool call's arguments as the JSON
// they contain. That API sends them as a string holding JSON ("{\"city\":\"Paris\"}"),
// where /v1/responses items and streamed fragments carry the JSON itself. Kept as
// received, ToolCall.GetArguments could not parse them, and a call handed back on the
// next request was string-encoded a second time on its way out.
//
// Arguments that are not a string, or a string that does not hold JSON, are returned
// unchanged.
func unquoteToolArguments(raw json.RawMessage) json.RawMessage {
	var inner string
	if err := json.Unmarshal(raw, &inner); err != nil || !json.Valid([]byte(inner)) {
		return raw
	}
	return json.RawMessage(inner)
}
