package llm

import (
	"errors"

	"github.com/teilomillet/gollm/providers"
	"github.com/teilomillet/gollm/types"
)

// isTerminalError reports whether an error should end the retry loop immediately
// rather than be attempted again.
//
// A refusal is the case here: the model declined, and the same prompt will be
// declined again, so the default retry budget turns one refusal into several billed
// calls and then reports only the attempt count.
//
// So is a tool-carrying request for a model that takes tools on /v1/responses only.
// It is refused while the body is being built, before any call, and the next attempt
// would build the same body — retrying only delays the error that names the fix.
//
// And a response that ran out of output budget before writing anything
// (types.ErrIncomplete): each retry is billed for the same reasoning and stops in the
// same place.
func isTerminalError(err error) bool {
	return errors.Is(err, types.ErrRefusal) ||
		errors.Is(err, types.ErrIncomplete) ||
		errors.Is(err, providers.ErrToolsRequireResponsesAPI)
}
