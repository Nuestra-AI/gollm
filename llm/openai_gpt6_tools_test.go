package llm

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/teilomillet/gollm/config"
	"github.com/teilomillet/gollm/providers"
	"github.com/teilomillet/gollm/types"
	"github.com/teilomillet/gollm/utils"
)

// This file is fork-local: it covers GPT-6 tool routing, which upstream does not have.

func lookupTool() utils.Tool {
	return utils.Tool{Type: "function", Function: utils.Function{
		Name: "lookup", Description: "look something up",
		Parameters: map[string]interface{}{"type": "object", "properties": map[string]interface{}{}},
	}}
}

// gpt6ToolEntryPoints is every way a prompt becomes a request.
func gpt6ToolEntryPoints() map[string]func(LLM, context.Context, *Prompt) error {
	schema := map[string]interface{}{"type": "object", "properties": map[string]interface{}{}}
	return map[string]func(LLM, context.Context, *Prompt) error{
		"Generate": func(c LLM, ctx context.Context, p *Prompt) error {
			_, err := c.Generate(ctx, p)
			return err
		},
		"GenerateWithSchema": func(c LLM, ctx context.Context, p *Prompt) error {
			_, err := c.GenerateWithSchema(ctx, p, schema)
			return err
		},
		"GenerateWithUsage": func(c LLM, ctx context.Context, p *Prompt) error {
			_, _, err := c.GenerateWithUsage(ctx, p)
			return err
		},
		"GenerateWithSchemaAndUsage": func(c LLM, ctx context.Context, p *Prompt) error {
			_, _, err := c.GenerateWithSchemaAndUsage(ctx, p, schema)
			return err
		},
		"Stream": func(c LLM, ctx context.Context, p *Prompt) error {
			stream, err := c.Stream(ctx, p)
			if err != nil {
				return err
			}
			defer stream.Close()
			for {
				if _, err := stream.Next(ctx); err != nil {
					if err == io.EOF {
						return nil
					}
					return err
				}
			}
		},
	}
}

// TestGPT6ToolsOnChatCompletionsFailWithoutACall: most GPT-6 models take function tools on
// /v1/responses only. A client on Chat Completions must refuse the request before it
// is sent, on every entry point, and must not spend its retry budget re-building a
// body that cannot change.
func TestGPT6ToolsOnChatCompletionsFailWithoutACall(t *testing.T) {
	for name, call := range gpt6ToolEntryPoints() {
		t.Run(name, func(t *testing.T) {
			var calls int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&calls, 1)
				http.Error(w, `{"error":{"message":"should never be reached"}}`, http.StatusBadRequest)
			}))
			defer server.Close()

			registry := providers.NewProviderRegistry()
			registry.Register("openai", func(apiKey, model string, extraHeaders map[string]string) providers.Provider {
				return &endpointOverride{
					Provider: providers.NewOpenAIProvider(apiKey, model, extraHeaders),
					endpoint: server.URL,
				}
			})

			cfg := &config.Config{
				Provider: "openai", Model: "gpt-6.1-sol", MaxRetries: 3,
				// Long enough that a retried build would blow the deadline below.
				RetryDelay: time.Minute, Timeout: 5 * time.Second,
				APIKeys: map[string]string{"openai": "sk-test-key-that-is-long-enough"},
			}
			client, err := NewLLM(cfg, utils.NewLogger(utils.LogLevelWarn), registry)
			if err != nil {
				t.Fatalf("NewLLM returned error: %v", err)
			}

			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()
			err = call(client, ctx, NewPrompt("hi", WithTools([]utils.Tool{lookupTool()})))
			if err == nil {
				t.Fatal("a tool request Chat Completions rejects must surface as an error")
			}
			if !errors.Is(err, providers.ErrToolsRequireResponsesAPI) {
				t.Errorf("error does not identify the cause: %v", err)
			}
			if !strings.Contains(err.Error(), "openai-responses") {
				t.Errorf("error does not name the transport to use: %v", err)
			}
			if strings.Contains(err.Error(), "attempts") {
				t.Errorf("error reports an attempt count for a request that was never retried: %v", err)
			}
			if n := atomic.LoadInt32(&calls); n != 0 {
				t.Errorf("made %d calls; the request must be refused before it is sent", n)
			}
		})
	}
}

// TestGPT6ToolsReachResponsesUnderPreferQuality is the supported way to give a
// construct-once client tools on such a model: the prefer-quality policy puts it on
// /v1/responses, where the request goes out with its tools and its reasoning level.
func TestGPT6ToolsReachResponsesUnderPreferQuality(t *testing.T) {
	const responseBody = `{"id":"resp_1","status":"completed","model":"gpt-6.1-terra","output":[
		{"type":"reasoning","id":"rs_1","summary":[]},
		{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{}"}],
		"usage":{"input_tokens":10,"output_tokens":20,"total_tokens":30,
		"output_tokens_details":{"reasoning_tokens":12}}}`

	var seen map[string]interface{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewDecoder(r.Body).Decode(&seen)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(responseBody))
	}))
	defer server.Close()

	registry := providers.NewProviderRegistry()
	registry.Register("openai", func(apiKey, model string, extraHeaders map[string]string) providers.Provider {
		t.Error("prefer-quality left a gpt-6.1 client on Chat Completions")
		return providers.NewOpenAIProvider(apiKey, model, extraHeaders)
	})
	registry.Register("openai-responses", func(apiKey, model string, extraHeaders map[string]string) providers.Provider {
		return &endpointOverride{
			Provider: providers.NewOpenAIResponsesProvider(apiKey, model, extraHeaders),
			endpoint: server.URL,
		}
	})

	cfg := &config.Config{
		Provider: "openai", Model: "gpt-6.1-terra", ToolReasoning: config.ToolReasoningPreferQuality,
		MaxTokens: 400, Temperature: 0.7, Timeout: 5 * time.Second,
		APIKeys: map[string]string{"openai": "sk-test-key-that-is-long-enough"},
	}
	client, err := NewLLM(cfg, utils.NewLogger(utils.LogLevelWarn), registry)
	if err != nil {
		t.Fatalf("NewLLM returned error: %v", err)
	}
	client.SetOption("reasoning_effort", "low")

	_, details, err := client.GenerateWithUsage(context.Background(), NewPrompt("hi", WithTools([]utils.Tool{lookupTool()})))
	if err != nil {
		t.Fatalf("GenerateWithUsage returned error: %v", err)
	}

	if tools, _ := seen["tools"].([]interface{}); len(tools) != 1 {
		t.Errorf("tools did not reach /v1/responses: %v", seen["tools"])
	}
	if reasoning, _ := seen["reasoning"].(map[string]interface{}); reasoning["effort"] != "low" {
		t.Errorf("reasoning effort did not reach /v1/responses: %v", seen["reasoning"])
	}
	if _, present := seen["temperature"]; present {
		t.Error("temperature was sent to a GPT-6 model, which rejects it")
	}
	if seen["max_output_tokens"] != float64(400) {
		t.Errorf("max_output_tokens = %v, want 400", seen["max_output_tokens"])
	}

	if len(details.ToolCalls) != 1 || details.ToolCalls[0].Function.Name != "lookup" || details.ToolCalls[0].ID != "call_1" {
		t.Errorf("tool call was not parsed past the reasoning item: %+v", details.ToolCalls)
	}
	if details.TokenUsage.ReasoningTokens != 12 {
		t.Errorf("reasoning tokens = %d, want 12", details.TokenUsage.ReasoningTokens)
	}
}

// reasoningToolCallResponse is step one of a tool loop on /v1/responses: the model
// reasons, then calls a tool. The reasoning item carries its own encrypted content
// because the request ran with store false.
const reasoningToolCallResponse = `{"id":"resp_1","status":"completed","model":"gpt-6.2-sol","store":false,"output":[
	{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"gAAAA-opaque"},
	{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":"{}","status":"completed"}],
	"usage":{"input_tokens":10,"output_tokens":20,"total_tokens":30,"output_tokens_details":{"reasoning_tokens":12}}}`

const finalAnswerResponse = `{"id":"resp_2","status":"completed","model":"gpt-6.2-sol","store":false,"output":[
	{"type":"message","role":"assistant","content":[{"type":"output_text","text":"found it"}]}],
	"usage":{"input_tokens":40,"output_tokens":5,"total_tokens":45}}`

// responsesEndpointOverride points the Responses provider at a test server. It embeds
// the concrete type, not the Provider interface as endpointOverride does: the stream
// loop finds rich parsing and message-preserving stream requests by type assertion,
// and an interface-typed wrapper would hide both.
type responsesEndpointOverride struct {
	*providers.OpenAIResponsesProvider
	endpoint string
}

func (e *responsesEndpointOverride) Endpoint() string { return e.endpoint }

// responsesToolLoopClient builds a gpt-6.2-sol client on /v1/responses against a server
// that answers with each of bodies in turn and records what it was sent.
func responsesToolLoopClient(t *testing.T, respond func(call int, w http.ResponseWriter)) (LLM, *[]map[string]interface{}) {
	t.Helper()
	var requests []map[string]interface{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]interface{}
		_ = json.NewDecoder(r.Body).Decode(&body)
		requests = append(requests, body)
		respond(len(requests), w)
	}))
	t.Cleanup(server.Close)

	registry := providers.NewProviderRegistry()
	registry.Register("openai-responses", func(apiKey, model string, extraHeaders map[string]string) providers.Provider {
		return &responsesEndpointOverride{
			OpenAIResponsesProvider: providers.NewOpenAIResponsesProvider(apiKey, model, extraHeaders).(*providers.OpenAIResponsesProvider),
			endpoint:                server.URL,
		}
	})
	cfg := &config.Config{
		Provider: "openai-responses", Model: "gpt-6.2-sol", MaxTokens: 400, Timeout: 5 * time.Second,
		APIKeys: map[string]string{"openai": "sk-test-key-that-is-long-enough"},
	}
	client, err := NewLLM(cfg, utils.NewLogger(utils.LogLevelWarn), registry)
	if err != nil {
		t.Fatalf("NewLLM returned error: %v", err)
	}
	return client, &requests
}

// assertSecondStepReplaysReasoning checks the request that continues a tool loop: the
// model's reasoning and its call go back as received, in order, ahead of the tool
// result, and the system prompt sits at the head of input where gpt-6.2 can cache it.
func assertSecondStepReplaysReasoning(t *testing.T, request map[string]interface{}) {
	t.Helper()
	input, _ := request["input"].([]interface{})
	if len(input) != 5 {
		t.Fatalf("input has %d items, want developer, user, reasoning, function_call, function_call_output: %v", len(input), input)
	}
	item := func(i int) map[string]interface{} { m, _ := input[i].(map[string]interface{}); return m }

	if item(0)["role"] != "developer" || item(0)["content"] != "be brief" {
		t.Errorf("system prompt is not the leading developer message: %v", item(0))
	}
	if _, present := request["instructions"]; present {
		t.Error("instructions was sent top-level, where gpt-6.2 cannot cache it")
	}
	if item(2)["type"] != "reasoning" || item(2)["encrypted_content"] != "gAAAA-opaque" {
		t.Errorf("reasoning item was not replayed: %v", item(2))
	}
	if item(3)["type"] != "function_call" || item(3)["id"] != "fc_1" || item(3)["call_id"] != "call_1" {
		t.Errorf("function call was not replayed as received: %v", item(3))
	}
	if item(4)["type"] != "function_call_output" || item(4)["call_id"] != "call_1" {
		t.Errorf("tool result does not answer the call: %v", item(4))
	}
	if tools, _ := request["tools"].([]interface{}); len(tools) != 1 {
		t.Errorf("tools were dropped from the follow-up request: %v", request["tools"])
	}
}

// assertFirstStepAsksForEncryptedReasoning checks the request that opens a tool loop.
// The canned responses in these tests carry encrypted reasoning; the API only has a
// reason to send it if the request asked, so without this check the loop tests would
// pass with replay unable to work against the real thing.
func assertFirstStepAsksForEncryptedReasoning(t *testing.T, request map[string]interface{}) {
	t.Helper()
	include, _ := request["include"].([]interface{})
	for _, v := range include {
		if v == "reasoning.encrypted_content" {
			if request["store"] != false {
				t.Errorf("store = %v; encrypted reasoning is the stateless path", request["store"])
			}
			return
		}
	}
	t.Errorf("the first request does not ask for encrypted reasoning: include = %v", request["include"])
}

// TestResponsesToolLoopCarriesReasoning runs both steps of a tool loop the way a caller
// does: take the tool calls and replay items off the first response, record them on the
// assistant message, add the tool result, ask again.
func TestResponsesToolLoopCarriesReasoning(t *testing.T) {
	client, requests := responsesToolLoopClient(t, func(call int, w http.ResponseWriter) {
		w.Header().Set("Content-Type", "application/json")
		if call == 1 {
			_, _ = w.Write([]byte(reasoningToolCallResponse))
			return
		}
		_, _ = w.Write([]byte(finalAnswerResponse))
	})
	tools := WithTools([]utils.Tool{lookupTool()})
	system := WithSystemPrompt("be brief", "")

	_, details, err := client.GenerateWithUsage(context.Background(), NewPrompt("find x", tools, system))
	if err != nil {
		t.Fatalf("first step returned error: %v", err)
	}
	if len(details.ToolCalls) != 1 || details.ReplayItems == nil || len(details.ReplayItems.Items) != 2 {
		t.Fatalf("first step: %d tool calls, replay items %+v; want 1 call and 2 items", len(details.ToolCalls), details.ReplayItems)
	}

	text, _, err := client.GenerateWithUsage(context.Background(), NewPrompt("find x", tools, system, WithMessages([]PromptMessage{
		{Role: "user", Content: "find x"},
		{Role: "assistant", ToolCalls: details.ToolCalls, ReplayItems: details.ReplayItems},
		{Role: "tool", ToolCallID: "call_1", Content: `{"result":"found"}`},
	})))
	if err != nil {
		t.Fatalf("second step returned error: %v", err)
	}
	if text != "found it" {
		t.Errorf("text = %q, want the final answer", text)
	}
	if len(*requests) != 2 {
		t.Fatalf("made %d requests, want 2", len(*requests))
	}
	assertFirstStepAsksForEncryptedReasoning(t, (*requests)[0])
	assertSecondStepReplaysReasoning(t, (*requests)[1])
}

// TestResponsesStreamedToolLoopCarriesReasoning is the same loop streamed. The items to
// replay arrive on the finish token, next to the usage.
func TestResponsesStreamedToolLoopCarriesReasoning(t *testing.T) {
	sse := func(w http.ResponseWriter, events ...string) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, event := range events {
			_, _ = w.Write([]byte("data: " + strings.ReplaceAll(event, "\n", "") + "\n\n"))
		}
	}
	client, requests := responsesToolLoopClient(t, func(call int, w http.ResponseWriter) {
		if call == 1 {
			sse(w,
				`{"type":"response.output_item.added","output_index":0,"item":{"type":"reasoning","id":"rs_1","summary":[]}}`,
				`{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"lookup","arguments":""}}`,
				`{"type":"response.function_call_arguments.delta","output_index":1,"delta":"{}"}`,
				`{"type":"response.completed","response":`+reasoningToolCallResponse+`}`,
			)
			return
		}
		sse(w,
			`{"type":"response.output_text.delta","delta":"found it"}`,
			`{"type":"response.completed","response":`+finalAnswerResponse+`}`,
		)
	})
	tools := WithTools([]utils.Tool{lookupTool()})
	system := WithSystemPrompt("be brief", "")

	// drain collects what a streaming caller assembles: text, one tool call, and the
	// finish token's metadata.
	drain := func(prompt *Prompt) (text, callID, callName, args string, replay *types.ReplayItems) {
		stream, err := client.Stream(context.Background(), prompt)
		if err != nil {
			t.Fatalf("Stream returned error: %v", err)
		}
		defer stream.Close()
		for {
			token, err := stream.Next(context.Background())
			if err == io.EOF {
				return
			}
			if err != nil {
				t.Fatalf("stream failed: %v", err)
			}
			text += token.Text
			if d := token.ToolCallDelta; d != nil {
				if d.ID != "" {
					callID, callName = d.ID, d.Name
				}
				args += d.ArgsFragment
			}
			if items, ok := token.Metadata["replay_items"].(*types.ReplayItems); ok {
				replay = items
			}
		}
	}

	_, callID, callName, args, replay := drain(NewPrompt("find x", tools, system))
	if callID != "call_1" || callName != "lookup" || args != "{}" {
		t.Fatalf("streamed tool call = %q %q %q", callID, callName, args)
	}
	if replay == nil || len(replay.Items) != 2 {
		t.Fatalf("finish token carried replay items %+v, want 2", replay)
	}

	text, _, _, _, replay := drain(NewPrompt("find x", tools, system, WithMessages([]PromptMessage{
		{Role: "user", Content: "find x"},
		{Role: "assistant", ToolCalls: []ToolCall{types.NewToolCall(callID, callName, json.RawMessage(args))}, ReplayItems: replay},
		{Role: "tool", ToolCallID: callID, Content: `{"result":"found"}`},
	})))
	if text != "found it" {
		t.Errorf("text = %q, want the final answer", text)
	}
	if replay != nil {
		t.Errorf("a plain-text answer has nothing to replay, got %+v", replay)
	}
	if len(*requests) != 2 {
		t.Fatalf("made %d requests, want 2", len(*requests))
	}
	if (*requests)[1]["stream"] != true {
		t.Error("the follow-up request was not streamed")
	}
	assertFirstStepAsksForEncryptedReasoning(t, (*requests)[0])
	assertSecondStepReplaysReasoning(t, (*requests)[1])
}

// TestIncompleteResponseIsNotRetried: a reasoning model that spends its whole output
// budget on reasoning returns status "incomplete" and no text. The same request stops
// in the same place, so each retry would be billed in full for nothing.
func TestIncompleteResponseIsNotRetried(t *testing.T) {
	const incomplete = `{"id":"resp_1","status":"incomplete","model":"gpt-6.2-sol","store":false,
		"incomplete_details":{"reason":"max_output_tokens"},
		"output":[{"type":"reasoning","id":"rs_1","summary":[]}],
		"usage":{"input_tokens":40,"output_tokens":200,"total_tokens":240,
		"output_tokens_details":{"reasoning_tokens":200}}}`

	entryPoints := map[string]func(LLM, context.Context, *Prompt) error{
		"Generate": func(c LLM, ctx context.Context, p *Prompt) error {
			_, err := c.Generate(ctx, p)
			return err
		},
		"GenerateWithUsage": func(c LLM, ctx context.Context, p *Prompt) error {
			_, _, err := c.GenerateWithUsage(ctx, p)
			return err
		},
	}
	for name, call := range entryPoints {
		t.Run(name, func(t *testing.T) {
			var calls int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				atomic.AddInt32(&calls, 1)
				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, incomplete)
			}))
			defer server.Close()

			registry := providers.NewProviderRegistry()
			registry.Register("openai-responses", func(apiKey, model string, extraHeaders map[string]string) providers.Provider {
				return &responsesEndpointOverride{
					OpenAIResponsesProvider: providers.NewOpenAIResponsesProvider(apiKey, model, extraHeaders).(*providers.OpenAIResponsesProvider),
					endpoint:                server.URL,
				}
			})
			cfg := &config.Config{
				Provider: "openai-responses", Model: "gpt-6.2-sol", MaxTokens: 200, MaxRetries: 3,
				RetryDelay: time.Millisecond, Timeout: 5 * time.Second,
				APIKeys: map[string]string{"openai": "sk-test-key-that-is-long-enough"},
			}
			client, err := NewLLM(cfg, utils.NewLogger(utils.LogLevelWarn), registry)
			if err != nil {
				t.Fatalf("NewLLM returned error: %v", err)
			}

			err = call(client, context.Background(), NewPrompt("hi"))
			if !errors.Is(err, types.ErrIncomplete) {
				t.Fatalf("error does not identify as an incomplete response: %v", err)
			}
			if !strings.Contains(err.Error(), "max_output_tokens") {
				t.Errorf("the reason did not reach the caller: %v", err)
			}
			if n := atomic.LoadInt32(&calls); n != 1 {
				t.Errorf("made %d calls; a truncated response must not be retried", n)
			}
		})
	}
}

// TestMemoryGetMessagesKeepsMultiContent: the copy GetMessages hands out listed its
// fields one by one and left MultiContent off, so an image message came back as text.
func TestMemoryGetMessagesKeepsMultiContent(t *testing.T) {
	memory, err := NewMemory(1000, "gpt-4o", utils.NewLogger(utils.LogLevelWarn))
	if err != nil {
		t.Fatalf("NewMemory returned error: %v", err)
	}
	memory.AddStructured(types.MemoryMessage{
		Role: "user",
		MultiContent: []types.ContentPart{
			types.NewTextContent("what is this?"),
			{Type: types.ContentTypeImageURL, ImageURL: &types.ImageURL{URL: "https://example.com/a.png"}},
		},
	})

	got := memory.GetMessages()
	if len(got) != 1 || len(got[0].MultiContent) != 2 {
		t.Fatalf("MultiContent was not copied: %+v", got)
	}
	got[0].MultiContent[0].Text = "changed"
	got[0].MultiContent[1].ImageURL.URL = "https://example.com/changed.png"
	again := memory.GetMessages()
	if again[0].MultiContent[0].Text != "what is this?" {
		t.Errorf("the returned slice shares its backing array with memory")
	}
	if again[0].MultiContent[1].ImageURL.URL != "https://example.com/a.png" {
		t.Errorf("the returned image URL is the one memory holds, not a copy")
	}
}
