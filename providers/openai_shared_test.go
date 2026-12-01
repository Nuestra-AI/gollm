package providers

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// ---------------------------------------------------------------------------
// toInt
// ---------------------------------------------------------------------------

func TestToInt(t *testing.T) {
	tests := []struct {
		name     string
		input    interface{}
		expected int
	}{
		{"int", 42, 42},
		{"float64", float64(99), 99},
		{"int64", int64(123), 123},
		{"string returns 0", "hello", 0},
		{"nil returns 0", nil, 0},
		{"bool returns 0", true, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expected, toInt(tt.input))
		})
	}
}

// ---------------------------------------------------------------------------
// mergeOpenAIResponsesOptions
// ---------------------------------------------------------------------------

func TestMergeResponsesOptionsBasic(t *testing.T) {
	provider := map[string]interface{}{"temperature": 0.7, "max_tokens": 100}
	request := map[string]interface{}{"top_p": 0.9}

	merged := mergeOpenAIResponsesOptions("gpt-4o", provider, request, nil)

	assert.Equal(t, 0.7, merged["temperature"])
	assert.Equal(t, 0.9, merged["top_p"])
	// max_tokens should be converted to max_output_tokens
	assert.Equal(t, 100, merged["max_output_tokens"])
	assert.Nil(t, merged["max_tokens"])
}

func TestMergeResponsesOptionsRequestOverridesProvider(t *testing.T) {
	provider := map[string]interface{}{"temperature": 0.5}
	request := map[string]interface{}{"temperature": 0.9}

	merged := mergeOpenAIResponsesOptions("gpt-4o", provider, request, nil)

	assert.Equal(t, 0.9, merged["temperature"])
}

func TestMergeResponsesOptionsMaxCompletionTokensConverted(t *testing.T) {
	provider := map[string]interface{}{"max_completion_tokens": 200}
	request := map[string]interface{}{}

	merged := mergeOpenAIResponsesOptions("gpt-4o", provider, request, nil)

	assert.Equal(t, 200, merged["max_output_tokens"])
	assert.Nil(t, merged["max_completion_tokens"])
}

func TestMergeResponsesOptionsExcludeKeys(t *testing.T) {
	provider := map[string]interface{}{"temperature": 0.7, "system_prompt": "be nice"}
	request := map[string]interface{}{"tools": []string{"web_search"}}

	merged := mergeOpenAIResponsesOptions("gpt-4o", provider, request, []string{"system_prompt", "tools"})

	assert.Equal(t, 0.7, merged["temperature"])
	assert.Nil(t, merged["system_prompt"])
	assert.Nil(t, merged["tools"])
}

func TestMergeResponsesOptionsReasoningEffortFilteredForGPT4o(t *testing.T) {
	provider := map[string]interface{}{"reasoning_effort": "medium"}
	request := map[string]interface{}{}

	merged := mergeOpenAIResponsesOptions("gpt-4o", provider, request, nil)

	// GPT-4o does not support reasoning_effort
	assert.Nil(t, merged["reasoning_effort"])
}

func TestMergeResponsesOptionsReasoningEffortKeptForO3(t *testing.T) {
	provider := map[string]interface{}{"reasoning_effort": "medium"}
	request := map[string]interface{}{}

	merged := mergeOpenAIResponsesOptions("o3-mini", provider, request, nil)

	assert.Equal(t, "medium", merged["reasoning_effort"])
}

func TestMergeResponsesOptionsTemperatureRemovedForOSeries(t *testing.T) {
	provider := map[string]interface{}{"temperature": 0.7}
	request := map[string]interface{}{}

	merged := mergeOpenAIResponsesOptions("o3-mini", provider, request, nil)

	assert.Nil(t, merged["temperature"])
}

func TestMergeResponsesOptionsTemperatureRemovedForGPT5(t *testing.T) {
	provider := map[string]interface{}{"temperature": 0.7}
	request := map[string]interface{}{}

	merged := mergeOpenAIResponsesOptions("gpt-5", provider, request, nil)

	assert.Nil(t, merged["temperature"])
}

func TestMergeResponsesOptionsTemperatureKeptForGPT4o(t *testing.T) {
	provider := map[string]interface{}{"temperature": 0.7}
	request := map[string]interface{}{}

	merged := mergeOpenAIResponsesOptions("gpt-4o", provider, request, nil)

	assert.Equal(t, 0.7, merged["temperature"])
}

// GPT-6 on /v1/responses had the same gap as on Chat Completions: temperature was
// forwarded and the effort dropped, because both checks keyed on the "gpt-5" prefix.
func TestMergeResponsesOptionsSamplingRemovedForGPT6(t *testing.T) {
	for _, model := range gpt6Models {
		provider := map[string]interface{}{"temperature": 0.7, "top_p": 0.9}
		request := map[string]interface{}{"presence_penalty": 0.1, "frequency_penalty": 0.1}

		merged := mergeOpenAIResponsesOptions(model, provider, request, nil)

		for _, key := range []string{"temperature", "top_p", "presence_penalty", "frequency_penalty"} {
			assert.NotContains(t, merged, key, model)
		}
	}
}

func TestMergeResponsesOptionsReasoningEffortKeptForGPT6(t *testing.T) {
	for _, model := range gpt6Models {
		merged := mergeOpenAIResponsesOptions(model, nil, map[string]interface{}{"reasoning_effort": "medium"}, nil)

		assert.Equal(t, "medium", merged["reasoning_effort"], model)
	}
}

func TestMergeResponsesOptionsReasoningEffortClampedForGPT6(t *testing.T) {
	// "none" survives only where the model can switch reasoning off.
	for model, want := range map[string]string{
		"gpt-6-luna":    "none",
		"gpt-6.1-terra": "none",
		"gpt-6-astra":   "low",
		"gpt-6.1-sol":   "low",
		"gpt-6.2-sol":   "low",
		"gpt-6.2-astra": "low",
	} {
		merged := mergeOpenAIResponsesOptions(model, map[string]interface{}{"reasoning_effort": "none"}, nil, nil)

		assert.Equal(t, want, merged["reasoning_effort"], model)
	}
}

func TestMergeResponsesOptionsMaxTokensConvertedForGPT6(t *testing.T) {
	for _, model := range gpt6Models {
		merged := mergeOpenAIResponsesOptions(model, map[string]interface{}{"max_tokens": 100}, nil, nil)

		assert.Equal(t, 100, merged["max_output_tokens"], model)
		assert.NotContains(t, merged, "max_tokens", model)
	}
}
