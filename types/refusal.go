package types

import "errors"

// ErrRefusal marks a response in which the model declined to answer. A refusal is
// a completed, billed call that carries a reason instead of a completion, so it is
// reported as an error — but a deterministic one: retrying spends money to be
// refused again. Providers wrap their refusal text with it; retry loops treat it
// as terminal.
var ErrRefusal = errors.New("model refused the request")

// ErrIncomplete marks a response that stopped before the model wrote anything: the
// output budget ran out (on a reasoning model, usually all of it spent on reasoning)
// or a content filter cut it off. Like a refusal it is a completed, billed call, and
// sending the same request again spends the same budget to stop in the same place, so
// retry loops treat it as terminal. The fix is the caller's: a larger max_tokens or a
// lower reasoning effort.
var ErrIncomplete = errors.New("response incomplete")
