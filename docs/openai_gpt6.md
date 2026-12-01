# OpenAI GPT-6 and the Responses API

Fork-only notes for services that call OpenAI through gollm. They cover what changed for
GPT-6 and what a caller has to do; the rules themselves live in `providers/openai_shared.go`.

Model facts started from OpenAI's model pages and guides and were then checked against the
live API on 2026-12-01 with `TestOpenAIGPT6Live` (295 requests across the seven GPT-6 ids plus
`gpt-5.6-terra` and `gpt-5.4-mini`; every row matched after the corrections below). Where the
API and the documentation disagree, gollm follows the API and this file says so. Re-run that
test when a model is added or a rule here is doubted:

```bash
GOLLM_OPENAI_LIVE=plan go test -run TestOpenAIGPT6Live -v .   # lists the requests, sends nothing
GOLLM_OPENAI_LIVE=run OPENAI_API_KEY=... go test -run TestOpenAIGPT6Live -v -timeout 60m .
```

## What gollm does for you

Nothing to change in the caller for these:

- **Token limit and sampling.** Every GPT-6 id is sent `max_completion_tokens` (Chat
  Completions) or `max_output_tokens` (Responses), and `temperature`, `top_p`, the penalties
  and the logprobs family are dropped. Ids gollm has never seen (`gpt-6.3`, `gpt-7`) get the
  same treatment.
- **Reasoning effort.** Pass any `types.ReasoningEffort`; it is clamped to a level the model
  accepts. `none` is sent only to `gpt-6-luna`, `gpt-6-sol` and `gpt-6.1-terra`. Every other
  GPT-6 always reasons, so `none` and `minimal` become `low` there. `max` exists on Responses
  only: Chat Completions rejects it for the gpt-5.6 line and all of GPT-6, so gollm sends
  `xhigh` on that endpoint.
- **Verbosity.** Passed through for GPT-6 as it is for GPT-5 (top-level on Chat Completions,
  `text.verbosity` on Responses). Undocumented for GPT-6, accepted by all seven ids.
- **Tool-call arguments.** `ToolCall.Function.Arguments` is JSON on both transports. Chat
  Completions sends it as a string holding JSON, which gollm used to pass on as received, so
  `GetArguments()` failed there and a replayed call was encoded twice.
- **System prompt on gpt-6.2 and later.** The Responses API appends the top-level
  `instructions` field after `input` for these models, which keeps it out of the prompt
  cache. gollm sends the system prompt as a `developer` message at the head of `input`
  instead. Earlier models still get `instructions`, and so does a request that sets `store`
  to true or uses `previous_response_id` or `conversation`: there an input message is kept
  in the stored history, and later turns would send the prompt on top of that copy.
- **Truncated responses.** A Responses reply cut off by `max_output_tokens` before any text
  was written returns an error that matches `types.ErrIncomplete` and names the reason and
  the reasoning token count. It is not retried: the same request stops in the same place,
  and each attempt is billed in full. When partial text is returned there is no error, and
  `ResponseDetails.Metadata["status"]` and `["incomplete_reason"]` are set. Tool calls in a
  truncated reply are dropped (`Metadata["dropped_tool_calls"]` holds the count), because the
  last one may stop partway through its arguments. A stream cannot take back calls it has
  already delivered: there the finish token's `finish_reason` is `incomplete`, and the caller
  should discard that turn's tool calls.

## What the caller has to do

### 1. Send tool requests to the right transport

| Model | Function tools on Chat Completions |
|---|---|
| `gpt-6-luna`, `gpt-6-sol`, `gpt-6.1-terra` | accepted, but only with reasoning off: gollm pins `reasoning_effort` to `none` (same as gpt-5.4 through gpt-5.6) |
| every other GPT-6 (`gpt-6-astra`, `gpt-6.1-sol`, 6.2, gated and healthcare variants, unknown ids) | rejected by OpenAI: the endpoint takes tools only at `none`, a level these models do not have |

OpenAI's page for `gpt-6.1-terra` says tool calling requires the Responses API. The API
accepts its tools on Chat Completions at `none`, and gollm follows the API.

Reasoning off is a real cost, not a formality. In the live check, a request that needed a
few steps of working out before the tool call got the right call from every model on
Responses, and the wrong one on Chat Completions from `gpt-6-luna`, `gpt-6-sol`,
`gpt-5.6-terra` and `gpt-5.4-mini` in both runs (`gpt-6.1-terra` got it right once). Use
Chat Completions for tool turns only where the tool choice is obvious.

For the second group, a tool-carrying request on the `openai` provider fails while it is
built, with `providers.ErrToolsRequireResponsesAPI`. No call is made and it is not retried.

A caller that knows a request's tools before it builds the client should choose the
transport itself:

```go
provider := "openai"
if hasTools && providers.ModelRequiresResponsesForTools(model) {
    provider = "openai-responses"
}
```

`providers.ModelRejectsToolsOnChatCompletions` is true for all of GPT-6 as well as gpt-5.4
through gpt-5.6. Use it for "Chat Completions cannot keep reasoning with tools here";
use `ModelRequiresResponsesForTools` for "Chat Completions cannot serve these tools at all".

A client built once and reused can set `config.ToolReasoningPreferQuality`, which puts every
affected model on `openai-responses`. Under the default `prefer-speed` policy the client stays
on Chat Completions and tool requests to the second group fail as described above.

### 2. Hand reasoning back in a tool loop

On the Responses API a reasoning model's tool calls come with reasoning items when the model
reasoned before calling (a simple request often produces a call with no reasoning at all, and
then there is nothing to carry). The next request of the loop should return them along with
the tool results. gollm exposes them as an opaque `*types.ReplayItems`; the caller copies it
onto the assistant message it records:

```go
_, details, err := client.GenerateWithUsage(ctx, prompt)
// ... run details.ToolCalls ...
next := llm.NewPrompt(input, llm.WithTools(tools), llm.WithMessages([]llm.PromptMessage{
    {Role: "user", Content: input},
    {Role: "assistant", ToolCalls: details.ToolCalls, ReplayItems: details.ReplayItems},
    {Role: "tool", ToolCallID: details.ToolCalls[0].ID, Content: result},
}))
```

When streaming, the same value arrives on the finish token as
`token.Metadata["replay_items"]` (a `*types.ReplayItems`).

gollm cannot do this for a caller that builds its own message list: the items reach the
next request only if the caller passes them through.

- Leaving them out is not an error. The API accepts the loop either way; without them the
  model reasons again on the next step (in the live check, 17 to 85 extra reasoning tokens on
  a small task, and none when they were sent back).
- Store it with the conversation if the loop spans requests; it marshals to JSON. It includes
  the model's encrypted reasoning, about 2.7 KB per reasoning item in the live check.
- Do not edit, reorder or filter its items. Keep `ToolCalls` populated too: Chat Completions
  and every other provider ignore `ReplayItems` and rebuild the turn from `ToolCalls`.
- The items are replayed only to the model that produced them, since encrypted reasoning is
  readable by that model alone. If the conversation's model changes, the turn is rebuilt from
  `ToolCalls` and nothing needs cleaning up.
- `ReplayItems` is nil when there is nothing to carry: no reasoning item, no tool call, a
  truncated response, an output that mixes in built-in tool calls, a provider other than
  OpenAI, or a reasoning item that came back without encrypted content on a request that was
  not stored. A message without them is sent as before, with the function calls rebuilt and
  the reasoning dropped.
- gollm adds `include: ["reasoning.encrypted_content"]` to requests that carry function tools
  to a reasoning model with `store` false. The API returns the content without it today, so
  this is a safeguard. A caller's own `include` entries are kept.
- Items are type-checked again when replayed. Anything other than reasoning, function-call and
  assistant-message items makes gollm rebuild the turn instead.
- `LLMWithMemory.AddAssistantMessageWithToolCalls` does not take them yet; build the message
  list yourself for tool loops on reasoning models.

## Not handled

- `gpt-6-luna`, `gpt-6-sol` and `gpt-6.1-terra` accept `temperature` when effort is `none`
  (confirmed live). gollm drops the sampling family regardless.
- A prompt with a system prompt and exactly one user message is flattened instead of sent as
  messages. Blocking calls send the system prompt twice (once as the system message, once in
  the user text as "System: …"), and streamed calls send it only inside the user text. The
  user text also gains a "Messages:\nuser: …" echo of itself. This is upstream behaviour on
  every provider and every model, unchanged by the GPT-6 work. A caller that builds prompts
  this way hits it on the first turn of a conversation and on every single-shot request; two
  or more messages are sent correctly.
- `prompt_cache_retention` is deprecated in favor of `prompt_cache_options.ttl` from gpt-5.6.
  gollm sets neither and forwards whichever the caller passes.
- `ft:gpt-6…` ids are not unwrapped before these rules apply, and `azure-openai` has no model
  gating at all.
- Groq, OpenRouter and Mistral still return tool-call arguments as a string holding JSON; the
  fix above covers the OpenAI provider and the two that embed it (Google, DeepSeek).
