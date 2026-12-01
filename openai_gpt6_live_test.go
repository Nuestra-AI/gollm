package gollm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/teilomillet/gollm/providers"
	"github.com/teilomillet/gollm/types"
)

// This file is fork-local: it exercises GPT-6 support, which upstream does not have.

// TestOpenAIGPT6Live sends real requests to OpenAI to find out how the GPT-5.6 and GPT-6
// models actually behave, where the rules in providers/openai_shared.go were taken from
// documentation. It costs money and never runs by accident: it needs an explicit mode.
//
//	GOLLM_OPENAI_LIVE=plan go test -run TestOpenAIGPT6Live -v .   # list the calls, send nothing
//	GOLLM_OPENAI_LIVE=run OPENAI_API_KEY=... go test -run TestOpenAIGPT6Live -v -timeout 60m .
//
// Optional: GOLLM_OPENAI_LIVE_MODELS (comma-separated ids, default all nine),
// GOLLM_OPENAI_LIVE_CHECKS (comma-separated check names, default all), and
// GOLLM_OPENAI_LIVE_OUT (file to write the result table to).
//
// Each call is one row: what was sent, what was expected, what came back. A row whose
// outcome differs from the expectation fails the test, but every row still runs — the
// point is the whole picture. Rows marked "raw" bypass gollm and send exactly the
// request gollm refuses or rewrites, to check that the refusal or rewrite is needed.
func TestOpenAIGPT6Live(t *testing.T) {
	mode := os.Getenv("GOLLM_OPENAI_LIVE")
	if mode != "plan" && mode != "run" {
		t.Skip("Skipping live OpenAI GPT-6 checks. Set GOLLM_OPENAI_LIVE=plan to list them or =run to send them.")
	}
	h := &liveHarness{t: t, plan: mode == "plan", apiKey: os.Getenv("OPENAI_API_KEY"), started: time.Now()}
	if !h.plan && h.apiKey == "" {
		t.Fatal("GOLLM_OPENAI_LIVE=run needs OPENAI_API_KEY")
	}
	h.only = liveSet(os.Getenv("GOLLM_OPENAI_LIVE_CHECKS"))
	models := liveModels
	if want := liveSet(os.Getenv("GOLLM_OPENAI_LIVE_MODELS")); want != nil {
		models = nil
		for _, m := range liveModels {
			if want[m.id] {
				models = append(models, m)
			}
		}
	}

	h.checkEffort(models)
	h.checkRawControls(models)
	h.checkTools(models)
	h.checkToolLoop(models)
	h.checkTruncation()
	h.checkPromptCache()
	h.checkStructuredOutput()
	h.checkVerbosity(models)
	h.report()
}

// liveModel is one model under test with what the documentation says about it.
type liveModel struct {
	id         string
	none       bool // accepts reasoning effort "none"
	chatTools  bool // function tools work on Chat Completions (at effort none)
	regression bool // a GPT-5 id, here to show nothing moved
}

var liveModels = []liveModel{
	{id: "gpt-6-luna", none: true, chatTools: true},
	{id: "gpt-6-sol", none: true, chatTools: true},
	{id: "gpt-6-astra"},
	{id: "gpt-6.1-terra", none: true, chatTools: true},
	{id: "gpt-6.1-sol"},
	{id: "gpt-6.2-sol"},
	{id: "gpt-6.2-astra"},
	{id: "gpt-5.6-terra", none: true, chatTools: true, regression: true},
	{id: "gpt-5.4-mini", none: true, chatTools: true, regression: true},
}

const (
	liveChat      = "openai"
	liveResponses = "openai-responses"
)

type liveRow struct {
	check, model, transport, variant string
	expect, outcome, detail          string
	latency                          time.Duration
	usage                            types.TokenUsage
	maxTokens                        int
}

type liveHarness struct {
	t       *testing.T
	plan    bool
	apiKey  string
	only    map[string]bool
	rows    []liveRow
	started time.Time
}

func liveSet(csv string) map[string]bool {
	if strings.TrimSpace(csv) == "" {
		return nil
	}
	out := map[string]bool{}
	for _, v := range strings.Split(csv, ",") {
		out[strings.TrimSpace(v)] = true
	}
	return out
}

func (h *liveHarness) enabled(check string) bool { return h.only == nil || h.only[check] }

// liveResult is what one call reports back.
type liveResult struct {
	outcome, detail string
	usage           types.TokenUsage
}

// call records one row and, outside plan mode, runs it. It reports whether fn ran and
// came back "ok", so a multi-step check can stop when an earlier step did not.
func (h *liveHarness) call(row liveRow, fn func() liveResult) bool {
	if !h.enabled(row.check) {
		return false
	}
	if h.plan {
		row.outcome = "planned"
		h.rows = append(h.rows, row)
		return false
	}
	start := time.Now()
	res := fn()
	row.latency = time.Since(start)
	row.outcome, row.detail, row.usage = res.outcome, res.detail, res.usage
	h.rows = append(h.rows, row)
	h.t.Logf("%-12s %-14s %-16s %-28s expect=%-13s got=%-13s %6dms %s",
		row.check, row.model, row.transport, row.variant, row.expect, row.outcome, row.latency.Milliseconds(), row.detail)
	return res.outcome == "ok"
}

// client builds a gollm client the way a legacy caller would: sampling parameters set,
// max_tokens rather than max_completion_tokens. GPT-6 rejects all of that raw, so a
// 200 here is gollm's parameter gating working.
func (h *liveHarness) client(model, transport string, maxTokens int, opts ...ConfigOption) (LLM, error) {
	base := []ConfigOption{
		SetProvider(transport), SetModel(model), SetAPIKey(h.apiKey),
		SetMaxRetries(0), SetMaxTokens(maxTokens), SetTimeout(4 * time.Minute),
		SetTemperature(0.7), SetTopP(0.9),
	}
	return NewLLM(append(base, opts...)...)
}

// classify turns a gollm error into an outcome class and a one-line detail.
func liveClassify(err error) liveResult {
	if err == nil {
		return liveResult{outcome: "ok"}
	}
	msg := strings.Join(strings.Fields(err.Error()), " ")
	if len(msg) > 260 {
		msg = msg[:260] + "…"
	}
	switch {
	case errors.Is(err, providers.ErrToolsRequireResponsesAPI):
		return liveResult{outcome: "local-refusal", detail: msg}
	case strings.Contains(msg, "status: incomplete"):
		return liveResult{outcome: "incomplete", detail: msg}
	case strings.Contains(msg, "model_not_found"), strings.Contains(msg, "does not have access"),
		strings.Contains(msg, "status code 403"), strings.Contains(msg, "status code 404"):
		return liveResult{outcome: "no-access", detail: msg}
	}
	for _, code := range []string{"400", "401", "429", "500", "502", "503"} {
		if strings.Contains(msg, "status code "+code) {
			return liveResult{outcome: "http-" + code, detail: msg}
		}
	}
	return liveResult{outcome: "error", detail: msg}
}

// raw posts a body straight to OpenAI, with no gollm in between.
func (h *liveHarness) raw(path string, body map[string]interface{}) liveResult {
	payload, _ := json.Marshal(body)
	req, _ := http.NewRequest(http.MethodPost, "https://api.openai.com"+path, bytes.NewReader(payload))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+h.apiKey)
	resp, err := (&http.Client{Timeout: 4 * time.Minute}).Do(req)
	if err != nil {
		return liveResult{outcome: "error", detail: err.Error()}
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(resp.Body)

	var parsed struct {
		Error *struct {
			Message string `json:"message"`
			Code    string `json:"code"`
		} `json:"error"`
		Status string `json:"status"`
		Usage  struct {
			PromptTokens        int `json:"prompt_tokens"`
			InputTokens         int `json:"input_tokens"`
			CompletionTokens    int `json:"completion_tokens"`
			OutputTokens        int `json:"output_tokens"`
			PromptTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"prompt_tokens_details"`
			InputTokensDetails struct {
				CachedTokens int `json:"cached_tokens"`
			} `json:"input_tokens_details"`
			OutputTokensDetails struct {
				ReasoningTokens int `json:"reasoning_tokens"`
			} `json:"output_tokens_details"`
			CompletionTokensDetails struct {
				ReasoningTokens int `json:"reasoning_tokens"`
			} `json:"completion_tokens_details"`
		} `json:"usage"`
	}
	_ = json.Unmarshal(data, &parsed)
	res := liveResult{usage: types.TokenUsage{
		PromptTokens:       parsed.Usage.PromptTokens + parsed.Usage.InputTokens,
		CompletionTokens:   parsed.Usage.CompletionTokens + parsed.Usage.OutputTokens,
		CachedPromptTokens: parsed.Usage.PromptTokensDetails.CachedTokens + parsed.Usage.InputTokensDetails.CachedTokens,
		ReasoningTokens:    parsed.Usage.OutputTokensDetails.ReasoningTokens + parsed.Usage.CompletionTokensDetails.ReasoningTokens,
	}}
	if resp.StatusCode == http.StatusOK {
		res.outcome = "ok"
		if parsed.Status != "" && parsed.Status != "completed" {
			res.detail = "status=" + parsed.Status
		}
		return res
	}
	res.outcome = fmt.Sprintf("http-%d", resp.StatusCode)
	if parsed.Error != nil {
		res.detail = strings.Join(strings.Fields(parsed.Error.Message), " ")
		if parsed.Error.Code == "model_not_found" || resp.StatusCode == http.StatusForbidden || resp.StatusCode == http.StatusNotFound {
			res.outcome = "no-access"
		}
	}
	if len(res.detail) > 260 {
		res.detail = res.detail[:260] + "…"
	}
	return res
}

func usageOf(d *types.ResponseDetails) types.TokenUsage {
	if d == nil {
		return types.TokenUsage{}
	}
	return d.TokenUsage
}

// ---------------------------------------------------------------------------
// effort: every level through gollm, on both transports.
// ---------------------------------------------------------------------------

func (h *liveHarness) checkEffort(models []liveModel) {
	levels := []string{"(unset)", "none", "minimal", "low", "xhigh", "max"}
	for _, m := range models {
		for _, transport := range []string{liveChat, liveResponses} {
			for _, level := range levels {
				m, transport, level := m, transport, level
				h.call(liveRow{check: "effort", model: m.id, transport: transport, variant: "effort=" + level, expect: "ok", maxTokens: 1024}, func() liveResult {
					client, err := h.client(m.id, transport, 1024)
					if err != nil {
						return liveClassify(err)
					}
					if level != "(unset)" {
						client.SetOption("reasoning_effort", level)
					}
					text, details, err := client.GenerateWithUsage(context.Background(), NewPrompt("Reply with exactly one word: pong"))
					res := liveClassify(err)
					res.usage = usageOf(details)
					if err == nil {
						res.detail = fmt.Sprintf("served=%s text=%q", details.Model, strings.TrimSpace(text))
						if !strings.Contains(strings.ToLower(text), "pong") {
							res.outcome = "wrong-answer"
						}
					}
					return res
				})
			}
		}
	}
}

// ---------------------------------------------------------------------------
// raw controls: the requests gollm will not send, sent anyway.
// ---------------------------------------------------------------------------

var liveWeatherToolChat = map[string]interface{}{"type": "function", "function": map[string]interface{}{
	"name": "get_weather", "description": "Get the current weather for a city.",
	"parameters": liveWeatherParams,
}}

var liveWeatherParams = map[string]interface{}{
	"type":                 "object",
	"properties":           map[string]interface{}{"city": map[string]interface{}{"type": "string", "description": "City name"}},
	"required":             []string{"city"},
	"additionalProperties": false,
}

func (h *liveHarness) checkRawControls(models []liveModel) {
	chatBody := func(model string, extra map[string]interface{}) map[string]interface{} {
		body := map[string]interface{}{
			"model": model, "max_completion_tokens": 1024,
			"messages": []map[string]interface{}{{"role": "user", "content": "Reply with exactly one word: pong"}},
		}
		for k, v := range extra {
			body[k] = v
		}
		return body
	}
	respBody := func(model string, extra map[string]interface{}) map[string]interface{} {
		body := map[string]interface{}{"model": model, "max_output_tokens": 1024, "store": false, "input": "Reply with exactly one word: pong"}
		for k, v := range extra {
			body[k] = v
		}
		return body
	}
	row := func(m liveModel, transport, variant, expect string) liveRow {
		return liveRow{check: "raw", model: m.id, transport: transport, variant: "raw " + variant, expect: expect, maxTokens: 1024}
	}

	for _, m := range models {
		m := m
		if m.regression {
			continue
		}
		// "none" where gollm clamps it to "low". A 200 means the clamp is not needed.
		if !m.none {
			h.call(row(m, liveChat, "effort=none", "http-400"), func() liveResult {
				return h.raw("/v1/chat/completions", chatBody(m.id, map[string]interface{}{"reasoning_effort": "none"}))
			})
			h.call(row(m, liveResponses, "effort=none", "http-400"), func() liveResult {
				return h.raw("/v1/responses", respBody(m.id, map[string]interface{}{"reasoning": map[string]interface{}{"effort": "none"}}))
			})
		}
		// "minimal", which gollm turns into "low" on every GPT-6.
		h.call(row(m, liveResponses, "effort=minimal", "http-400"), func() liveResult {
			return h.raw("/v1/responses", respBody(m.id, map[string]interface{}{"reasoning": map[string]interface{}{"effort": "minimal"}}))
		})

		// Tools on Chat Completions with the effort left alone. gollm refuses this
		// locally for most GPT-6 and pins "none" for luna and sol.
		tools := map[string]interface{}{
			"tools":    []interface{}{liveWeatherToolChat},
			"messages": []map[string]interface{}{{"role": "user", "content": "What is the weather in Paris? Use the tool."}},
		}
		h.call(row(m, liveChat, "tools, effort unset", "http-400"), func() liveResult {
			return h.raw("/v1/chat/completions", chatBody(m.id, tools))
		})
		withEffort := func(level string) map[string]interface{} {
			body := chatBody(m.id, tools)
			body["reasoning_effort"] = level
			return body
		}
		if m.none {
			// Documented as Responses-only for gpt-6.1-terra, but the endpoint takes
			// tools from every model that accepts "none".
			h.call(row(m, liveChat, "tools, effort=none", "ok"), func() liveResult {
				return h.raw("/v1/chat/completions", withEffort("none"))
			})
		}
		h.call(row(m, liveChat, "tools, effort=low", "http-400"), func() liveResult {
			return h.raw("/v1/chat/completions", withEffort("low"))
		})

		// The legacy parameters gollm converts or strips.
		h.call(row(m, liveChat, "max_tokens", "http-400"), func() liveResult {
			body := chatBody(m.id, nil)
			delete(body, "max_completion_tokens")
			body["max_tokens"] = 1024
			return h.raw("/v1/chat/completions", body)
		})
		h.call(row(m, liveChat, "temperature, effort unset", "http-400"), func() liveResult {
			return h.raw("/v1/chat/completions", chatBody(m.id, map[string]interface{}{"temperature": 0.7}))
		})
		h.call(row(m, liveChat, "presence_penalty", "?"), func() liveResult {
			return h.raw("/v1/chat/completions", chatBody(m.id, map[string]interface{}{"presence_penalty": 0.1}))
		})
		if m.none {
			// Documented as accepted when reasoning is off; gollm strips it anyway.
			h.call(row(m, liveChat, "temperature, effort=none", "ok"), func() liveResult {
				return h.raw("/v1/chat/completions", chatBody(m.id, map[string]interface{}{"temperature": 0.7, "reasoning_effort": "none"}))
			})
		}
		// Undocumented for GPT-6; gollm drops it.
		h.call(row(m, liveChat, "verbosity=low", "?"), func() liveResult {
			return h.raw("/v1/chat/completions", chatBody(m.id, map[string]interface{}{"verbosity": "low"}))
		})
		h.call(row(m, liveResponses, "text.verbosity=low", "?"), func() liveResult {
			return h.raw("/v1/responses", respBody(m.id, map[string]interface{}{"text": map[string]interface{}{"verbosity": "low"}}))
		})
	}
}

// ---------------------------------------------------------------------------
// tools: one function call through gollm, blocking and streamed.
// ---------------------------------------------------------------------------

var liveWeatherTool = Tool{Type: "function", Function: Function{
	Name: "get_weather", Description: "Get the current weather for a city.", Parameters: liveWeatherParams,
}}

// liveCheckCall validates one tool call against what the prompt asked for.
func liveCheckCall(name string, args []byte) string {
	if name != "get_weather" {
		return fmt.Sprintf("wrong tool %q", name)
	}
	var parsed struct {
		City string `json:"city"`
	}
	if err := json.Unmarshal(args, &parsed); err != nil {
		return fmt.Sprintf("arguments are not JSON: %q", args)
	}
	if parsed.City == "" {
		return fmt.Sprintf("no city in arguments %q", args)
	}
	return ""
}

// liveStreamed is what a streaming caller assembles from the tokens.
type liveStreamed struct {
	text   string
	calls  []types.ToolCall
	replay *types.ReplayItems
	usage  types.TokenUsage
	finish string
}

func liveDrain(client LLM, prompt *Prompt) (liveStreamed, error) {
	var out liveStreamed
	stream, err := client.Stream(context.Background(), prompt)
	if err != nil {
		return out, err
	}
	defer stream.Close()
	type partial struct {
		id, name string
		args     strings.Builder
	}
	byIndex := map[int]*partial{}
	var order []int
	for {
		tok, err := stream.Next(context.Background())
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return out, err
		}
		out.text += tok.Text
		if d := tok.ToolCallDelta; d != nil {
			p := byIndex[d.Index]
			if p == nil {
				p = &partial{}
				byIndex[d.Index] = p
				order = append(order, d.Index)
			}
			if d.ID != "" {
				p.id = d.ID
			}
			if d.Name != "" {
				p.name = d.Name
			}
			p.args.WriteString(d.ArgsFragment)
		}
		if r, ok := tok.Metadata["replay_items"].(*types.ReplayItems); ok {
			out.replay = r
		}
		if f, ok := tok.Metadata["finish_reason"].(string); ok {
			out.finish = f
		}
	}
	if u, ok := StreamUsage(stream); ok {
		out.usage = u
	}
	sort.Ints(order)
	for _, i := range order {
		p := byIndex[i]
		out.calls = append(out.calls, types.NewToolCall(p.id, p.name, json.RawMessage(p.args.String())))
	}
	return out, nil
}

func (h *liveHarness) checkTools(models []liveModel) {
	prompt := func() *Prompt {
		return NewPrompt("What is the weather in Paris right now? Call the tool to find out.",
			WithTools([]Tool{liveWeatherTool}), WithToolChoice("required"))
	}
	for _, m := range models {
		for _, transport := range []string{liveChat, liveResponses} {
			m, transport := m, transport
			expect := "ok"
			if transport == liveChat && !m.chatTools {
				expect = "local-refusal" // no request is sent
			}
			h.call(liveRow{check: "tools", model: m.id, transport: transport, variant: "blocking, effort=low", expect: expect, maxTokens: 2048}, func() liveResult {
				client, err := h.client(m.id, transport, 2048)
				if err != nil {
					return liveClassify(err)
				}
				client.SetOption("reasoning_effort", "low")
				_, details, err := client.GenerateWithUsage(context.Background(), prompt())
				res := liveClassify(err)
				res.usage = usageOf(details)
				if err != nil {
					return res
				}
				if len(details.ToolCalls) == 0 {
					return liveResult{outcome: "no-tool-call", usage: res.usage}
				}
				if problem := liveCheckCall(details.ToolCalls[0].Function.Name, details.ToolCalls[0].Function.Arguments); problem != "" {
					return liveResult{outcome: "bad-tool-call", detail: problem, usage: res.usage}
				}
				res.detail = fmt.Sprintf("calls=%d args=%s replay=%v", len(details.ToolCalls), details.ToolCalls[0].Function.Arguments, details.ReplayItems != nil)
				return res
			})
			h.call(liveRow{check: "tools", model: m.id, transport: transport, variant: "streamed, effort=low", expect: expect, maxTokens: 2048}, func() liveResult {
				client, err := h.client(m.id, transport, 2048)
				if err != nil {
					return liveClassify(err)
				}
				client.SetOption("reasoning_effort", "low")
				got, err := liveDrain(client, prompt())
				res := liveClassify(err)
				res.usage = got.usage
				if err != nil {
					return res
				}
				if len(got.calls) == 0 {
					return liveResult{outcome: "no-tool-call", detail: fmt.Sprintf("text=%q", got.text), usage: got.usage}
				}
				if problem := liveCheckCall(got.calls[0].Function.Name, got.calls[0].Function.Arguments); problem != "" {
					return liveResult{outcome: "bad-tool-call", detail: problem, usage: got.usage}
				}
				if got.calls[0].ID == "" {
					return liveResult{outcome: "bad-tool-call", detail: "streamed call has no id", usage: got.usage}
				}
				res.detail = fmt.Sprintf("calls=%d args=%s replay=%v finish=%s usage=%v", len(got.calls), got.calls[0].Function.Arguments, got.replay != nil, got.finish, got.usage.TotalTokens > 0)
				return res
			})
		}
	}
}

// ---------------------------------------------------------------------------
// tool loop: call, tool result, final answer — with the reasoning sent back and without.
// ---------------------------------------------------------------------------

func (h *liveHarness) checkToolLoop(models []liveModel) {
	// A trivial request gets a tool call with no reasoning at all, and then there is
	// nothing to replay. This one cannot be answered without working something out first.
	const question = "Three cities: Lisbon, Warsaw, Oslo. Take the country each is the capital of, sort those three " +
		"country names alphabetically, and pick the capital of the one that comes LAST. Then take the number of " +
		"letters in that city name; if it is even, check the weather in that city, otherwise check the weather in " +
		"the capital of the country that comes FIRST. Call the tool exactly once, for the right city, then answer " +
		"in one short sentence."
	const toolResult = `{"temperature_c":17,"conditions":"light rain"}`
	tools := WithTools([]Tool{liveWeatherTool})

	step2 := func(calls []types.ToolCall, replay *types.ReplayItems) *Prompt {
		messages := []PromptMessage{
			{Role: "user", Content: question},
			{Role: "assistant", ToolCalls: calls, ReplayItems: replay},
		}
		for _, call := range calls {
			messages = append(messages, PromptMessage{Role: "tool", ToolCallID: call.ID, Content: toolResult})
		}
		return NewPrompt(question, tools, WithMessages(messages))
	}
	answered := func(text string, err error, details *types.ResponseDetails) liveResult {
		res := liveClassify(err)
		res.usage = usageOf(details)
		if err == nil {
			res.detail = fmt.Sprintf("text=%q", strings.TrimSpace(text))
			if !strings.Contains(text, "17") && !strings.Contains(strings.ToLower(text), "rain") {
				res.outcome = "ignored-tool-result"
			}
		}
		return res
	}

	for _, m := range models {
		m := m
		transports := []string{liveResponses}
		if m.chatTools {
			transports = append(transports, liveChat)
		}
		for _, transport := range transports {
			transport := transport
			var calls []types.ToolCall
			var replay *types.ReplayItems
			row := func(variant, expect string) liveRow {
				return liveRow{check: "loop", model: m.id, transport: transport, variant: variant, expect: expect, maxTokens: 2048}
			}
			ok := h.call(row("step 1", "ok"), func() liveResult {
				client, err := h.client(m.id, transport, 2048)
				if err != nil {
					return liveClassify(err)
				}
				client.SetOption("reasoning_effort", "medium")
				_, details, err := client.GenerateWithUsage(context.Background(), NewPrompt(question, tools))
				res := liveClassify(err)
				res.usage = usageOf(details)
				if err != nil {
					return res
				}
				if len(details.ToolCalls) == 0 {
					return liveResult{outcome: "no-tool-call", usage: res.usage}
				}
				calls, replay = details.ToolCalls, details.ReplayItems
				items := 0
				if replay != nil {
					items = len(replay.Items)
				}
				res.detail = fmt.Sprintf("calls=%d args=%s replay_items=%d", len(calls), calls[0].Function.Arguments, items)
				// The right city is Lisbon. A model that got there without being allowed
				// to reason is a finding about the model, not about gollm, so it is noted
				// rather than failed.
				if !strings.Contains(string(calls[0].Function.Arguments), "Lisbon") {
					res.detail = "WRONG CITY " + res.detail
				}
				// On Responses, a model that reasoned must hand back something to replay.
				// One that answered without reasoning has nothing to hand back.
				if transport == liveResponses && replay == nil && res.usage.ReasoningTokens > 0 {
					res.outcome = "no-replay-items"
				}
				return res
			})
			if !ok && !h.plan {
				// Still run step 2 without replay when the only problem was missing replay items.
				if len(calls) == 0 {
					continue
				}
			}
			finish := func(withReplay bool) func() liveResult {
				return func() liveResult {
					client, err := h.client(m.id, transport, 2048)
					if err != nil {
						return liveClassify(err)
					}
					client.SetOption("reasoning_effort", "medium")
					r := replay
					if !withReplay {
						r = nil
					}
					text, details, err := client.GenerateWithUsage(context.Background(), step2(calls, r))
					return answered(text, err, details)
				}
			}
			if transport == liveResponses {
				h.call(row("step 2, reasoning replayed", "ok"), finish(true))
				// "?": the documentation does not say whether this is rejected or only slower.
				h.call(row("step 2, reasoning dropped", "?"), finish(false))
			} else {
				h.call(row("step 2", "ok"), finish(false))
			}
		}
	}

	// Streamed loop, a parallel-call loop, and a model change between the two steps.
	for _, id := range []string{"gpt-6.1-terra", "gpt-6.2-sol"} {
		id := id
		var got liveStreamed
		row := func(variant string) liveRow {
			return liveRow{check: "loop", model: id, transport: liveResponses, variant: variant, expect: "ok", maxTokens: 2048}
		}
		h.call(row("streamed step 1"), func() liveResult {
			client, err := h.client(id, liveResponses, 2048)
			if err != nil {
				return liveClassify(err)
			}
			client.SetOption("reasoning_effort", "medium")
			got, err = liveDrain(client, NewPrompt(question, tools))
			res := liveClassify(err)
			res.usage = got.usage
			if err == nil {
				res.detail = fmt.Sprintf("calls=%d replay=%v", len(got.calls), got.replay != nil)
				if len(got.calls) == 0 {
					res.outcome = "no-tool-call"
				} else if got.replay == nil && got.usage.ReasoningTokens > 0 {
					res.outcome = "no-replay-items"
				}
			}
			return res
		})
		if h.plan || len(got.calls) > 0 {
			h.call(row("streamed step 2, replayed"), func() liveResult {
				client, err := h.client(id, liveResponses, 2048)
				if err != nil {
					return liveClassify(err)
				}
				client.SetOption("reasoning_effort", "medium")
				final, err := liveDrain(client, step2(got.calls, got.replay))
				res := liveClassify(err)
				res.usage = final.usage
				if err == nil {
					res.detail = fmt.Sprintf("text=%q", strings.TrimSpace(final.text))
					if !strings.Contains(final.text, "17") && !strings.Contains(strings.ToLower(final.text), "rain") {
						res.outcome = "ignored-tool-result"
					}
				}
				return res
			})
		}
	}

	var calls []types.ToolCall
	var replay *types.ReplayItems
	const two = "What is the weather right now in Paris and in Tokyo? Call the tool once per city, then answer in one sentence."
	h.call(liveRow{check: "loop", model: "gpt-6.2-sol", transport: liveResponses, variant: "parallel step 1", expect: "ok", maxTokens: 2048}, func() liveResult {
		client, err := h.client("gpt-6.2-sol", liveResponses, 2048)
		if err != nil {
			return liveClassify(err)
		}
		client.SetOption("reasoning_effort", "low")
		_, details, err := client.GenerateWithUsage(context.Background(), NewPrompt(two, tools, WithToolChoice("required")))
		res := liveClassify(err)
		res.usage = usageOf(details)
		if err == nil {
			calls, replay = details.ToolCalls, details.ReplayItems
			res.detail = fmt.Sprintf("calls=%d replay=%v", len(calls), replay != nil)
			if len(calls) == 0 {
				res.outcome = "no-tool-call"
			}
		}
		return res
	})
	if h.plan || len(calls) > 0 {
		parallel := func(model string) func() liveResult {
			return func() liveResult {
				client, err := h.client(model, liveResponses, 2048)
				if err != nil {
					return liveClassify(err)
				}
				client.SetOption("reasoning_effort", "low")
				messages := []PromptMessage{{Role: "user", Content: two}, {Role: "assistant", ToolCalls: calls, ReplayItems: replay}}
				for _, call := range calls {
					messages = append(messages, PromptMessage{Role: "tool", ToolCallID: call.ID, Content: toolResult})
				}
				text, details, err := client.GenerateWithUsage(context.Background(), NewPrompt(two, tools, WithMessages(messages)))
				return answered(text, err, details)
			}
		}
		h.call(liveRow{check: "loop", model: "gpt-6.2-sol", transport: liveResponses, variant: "parallel step 2, replayed", expect: "ok", maxTokens: 2048}, parallel("gpt-6.2-sol"))
		// Another model finishes the loop: gollm drops the first model's reasoning and rebuilds the calls.
		h.call(liveRow{check: "loop", model: "gpt-6.1-terra", transport: liveResponses, variant: "finishes gpt-6.2-sol's loop", expect: "ok", maxTokens: 2048}, parallel("gpt-6.1-terra"))
	}
}

// ---------------------------------------------------------------------------
// truncation: a budget too small for the reasoning.
// ---------------------------------------------------------------------------

func (h *liveHarness) checkTruncation() {
	const hard = "Prove that there are infinitely many primes of the form 4k+3, in full detail."
	for _, id := range []string{"gpt-6.2-sol", "gpt-6.1-terra"} {
		id := id
		h.call(liveRow{check: "truncation", model: id, transport: liveResponses, variant: "blocking, 16 tokens, effort=high", expect: "incomplete", maxTokens: 16}, func() liveResult {
			client, err := h.client(id, liveResponses, 16)
			if err != nil {
				return liveClassify(err)
			}
			client.SetOption("reasoning_effort", "high")
			text, details, err := client.GenerateWithUsage(context.Background(), NewPrompt(hard))
			res := liveClassify(err)
			res.usage = usageOf(details)
			if err == nil {
				// Cut-off text is returned, with the reason in the metadata.
				res.detail = fmt.Sprintf("text=%q metadata=%v", text, details.Metadata)
				if details.Metadata["status"] == "incomplete" {
					res.outcome = "incomplete"
				}
			}
			return res
		})
		h.call(liveRow{check: "truncation", model: id, transport: liveResponses, variant: "streamed, 16 tokens, effort=high", expect: "incomplete", maxTokens: 16}, func() liveResult {
			client, err := h.client(id, liveResponses, 16)
			if err != nil {
				return liveClassify(err)
			}
			client.SetOption("reasoning_effort", "high")
			got, err := liveDrain(client, NewPrompt(hard))
			res := liveClassify(err)
			res.usage = got.usage
			if err == nil {
				res.detail = fmt.Sprintf("finish=%s text=%q", got.finish, got.text)
				if got.finish == "incomplete" {
					res.outcome = "incomplete"
				}
			}
			return res
		})
	}
}

// ---------------------------------------------------------------------------
// prompt cache: where the system prompt has to go on gpt-6.2 to be cached.
// ---------------------------------------------------------------------------

// liveLongPrompt builds a system prompt well past the 1024-token caching minimum. The
// tag makes each variant's prefix unique, so one variant cannot hit another's cache.
func liveLongPrompt(tag string) string {
	var sb strings.Builder
	fmt.Fprintf(&sb, "Session %s. You are a terse assistant for a utilities company. Follow every rule below.\n", tag)
	for i := 1; i <= 220; i++ {
		fmt.Fprintf(&sb, "Rule %d: when a customer asks about topic %d, answer in one sentence and never invent prices.\n", i, i)
	}
	return sb.String()
}

func (h *liveHarness) checkPromptCache() {
	stamp := h.started.Format("20060102-150405")
	type variant struct {
		model, name, expect string
		raw                 bool
	}
	for _, v := range []variant{
		// gollm on 6.2: system prompt as a leading developer message. Cached tokens expected.
		{model: "gpt-6.2-sol", name: "gollm (developer message)", expect: "cached"},
		// The same prompt as top-level instructions, which 6.2 appends after input.
		{model: "gpt-6.2-sol", name: "raw instructions", expect: "?", raw: true},
		// gollm on 6.1: still top-level instructions, which that model reads first.
		{model: "gpt-6.1-terra", name: "gollm (instructions)", expect: "cached"},
	} {
		v := v
		system := liveLongPrompt(stamp + "-" + strings.ReplaceAll(v.name, " ", "_") + "-" + v.model)
		for attempt := 1; attempt <= 3; attempt++ {
			attempt := attempt
			expect := v.expect
			if attempt == 1 {
				expect = "ok" // the first request writes the cache
			}
			h.call(liveRow{check: "cache", model: v.model, transport: liveResponses, variant: fmt.Sprintf("%s #%d", v.name, attempt), expect: expect, maxTokens: 512}, func() liveResult {
				if attempt > 1 {
					time.Sleep(3 * time.Second) // give the cache write time to land
				}
				var res liveResult
				if v.raw {
					res = h.raw("/v1/responses", map[string]interface{}{
						"model": v.model, "max_output_tokens": 512, "store": false,
						"instructions": system, "input": "Topic 7: what do I owe?",
						"reasoning": map[string]interface{}{"effort": "low"},
					})
				} else {
					client, err := h.client(v.model, liveResponses, 512)
					if err != nil {
						return liveClassify(err)
					}
					client.SetOption("reasoning_effort", "low")
					_, details, err := client.GenerateWithUsage(context.Background(),
						NewPrompt("Topic 7: what do I owe?", WithSystemPrompt(system, CacheTypeEphemeral)))
					res = liveClassify(err)
					res.usage = usageOf(details)
				}
				res.detail = fmt.Sprintf("input=%d cached=%d", res.usage.PromptTokens, res.usage.CachedPromptTokens)
				if res.outcome == "ok" && attempt > 1 {
					if res.usage.CachedPromptTokens > 0 {
						res.outcome = "cached"
					} else {
						res.outcome = "not-cached"
					}
				}
				return res
			})
		}
	}
}

// ---------------------------------------------------------------------------
// structured output on both transports.
// ---------------------------------------------------------------------------

func (h *liveHarness) checkStructuredOutput() {
	schema := map[string]interface{}{
		"type": "object",
		"properties": map[string]interface{}{
			"city":       map[string]interface{}{"type": "string"},
			"population": map[string]interface{}{"type": "integer"},
		},
		"required":             []string{"city", "population"},
		"additionalProperties": false,
	}
	for _, id := range []string{"gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"} {
		for _, transport := range []string{liveChat, liveResponses} {
			id, transport := id, transport
			h.call(liveRow{check: "schema", model: id, transport: transport, variant: "json schema, effort=low", expect: "ok", maxTokens: 1024}, func() liveResult {
				client, err := h.client(id, transport, 1024)
				if err != nil {
					return liveClassify(err)
				}
				client.SetOption("reasoning_effort", "low")
				text, details, err := client.GenerateWithSchemaAndUsage(context.Background(),
					NewPrompt("Give the largest city in Japan and its approximate population."), schema)
				res := liveClassify(err)
				res.usage = usageOf(details)
				if err != nil {
					return res
				}
				var out struct {
					City       string `json:"city"`
					Population int    `json:"population"`
				}
				if json.Unmarshal([]byte(text), &out) != nil || out.City == "" || out.Population == 0 {
					return liveResult{outcome: "bad-json", detail: text, usage: res.usage}
				}
				res.detail = text
				return res
			})
		}
	}
}

// ---------------------------------------------------------------------------
// verbosity through gollm, which passes it on for GPT-5 and GPT-6.
// ---------------------------------------------------------------------------

func (h *liveHarness) checkVerbosity(models []liveModel) {
	for _, m := range models {
		for _, transport := range []string{liveChat, liveResponses} {
			m, transport := m, transport
			h.call(liveRow{check: "verbosity", model: m.id, transport: transport, variant: "verbosity=low", expect: "ok", maxTokens: 1024}, func() liveResult {
				client, err := h.client(m.id, transport, 1024)
				if err != nil {
					return liveClassify(err)
				}
				client.SetOption("verbosity", "low")
				text, details, err := client.GenerateWithUsage(context.Background(), NewPrompt("Reply with exactly one word: pong"))
				res := liveClassify(err)
				res.usage = usageOf(details)
				if err == nil {
					res.detail = fmt.Sprintf("text=%q", strings.TrimSpace(text))
				}
				return res
			})
		}
	}
}

// ---------------------------------------------------------------------------
// report
// ---------------------------------------------------------------------------

func (h *liveHarness) report() {
	var sb strings.Builder
	if h.plan {
		budget := 0
		perCheck := map[string]int{}
		for _, r := range h.rows {
			budget += r.maxTokens
			perCheck[r.check]++
		}
		fmt.Fprintf(&sb, "PLAN: %d requests, nothing sent. Output is capped at %d tokens in total (reasoning included);\n", len(h.rows), budget)
		fmt.Fprintf(&sb, "most requests use a small fraction of their cap. Per check: %v\n\n", perCheck)
	}
	fmt.Fprintf(&sb, "| check | model | transport | variant | expected | outcome | ms | in | out | reasoning | cached | detail |\n")
	fmt.Fprintf(&sb, "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|\n")
	surprises, noAccess := 0, map[string]bool{}
	var in, out int
	for _, r := range h.rows {
		flag := ""
		switch {
		case h.plan || r.expect == "?" || r.outcome == r.expect:
		case r.outcome == "no-access":
			noAccess[r.model] = true
		default:
			flag = " **<<**"
			surprises++
		}
		in += r.usage.PromptTokens
		out += r.usage.CompletionTokens
		fmt.Fprintf(&sb, "| %s | %s | %s | %s | %s | %s%s | %d | %d | %d | %d | %d | %s |\n",
			r.check, r.model, r.transport, r.variant, r.expect, r.outcome, flag, r.latency.Milliseconds(),
			r.usage.PromptTokens, r.usage.CompletionTokens, r.usage.ReasoningTokens, r.usage.CachedPromptTokens,
			strings.ReplaceAll(r.detail, "|", "\\|"))
	}
	if !h.plan {
		fmt.Fprintf(&sb, "\n%d requests in %s. Tokens billed: %d in, %d out. %d rows differ from the expectation.\n",
			len(h.rows), time.Since(h.started).Round(time.Second), in, out, surprises)
		if len(noAccess) > 0 {
			fmt.Fprintf(&sb, "No access to: %v\n", noAccess)
		}
	}
	h.t.Log("\n" + sb.String())
	if path := os.Getenv("GOLLM_OPENAI_LIVE_OUT"); path != "" {
		if err := os.WriteFile(path, []byte(sb.String()), 0o600); err != nil {
			h.t.Errorf("writing %s: %v", path, err)
		}
	}
	if surprises > 0 {
		h.t.Errorf("%d rows differ from what the documentation led us to expect; see the rows marked <<", surprises)
	}
}
