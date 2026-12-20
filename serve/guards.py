"""Production safety guards: fit_max_tokens, reasoning_budget_tokens, loop detection."""
from __future__ import annotations


class ContextOverflowError(ValueError):
    def __init__(self, prompt_tokens: int, requested: int, max_ctx: int, room: int):
        self.prompt_tokens = prompt_tokens
        self.requested = requested
        self.max_ctx = max_ctx
        self.room = room
        super().__init__(
            f"prompt ({prompt_tokens} tokens) + max_tokens ({requested}) exceeds "
            f"context window ({max_ctx}); at most {max(0, room)} output tokens fit"
        )


def compute_max_tokens(
    prompt_len: int,
    max_ctx: int,
    requested_max: int | None,
    fit_max_tokens: bool,
    safety_margin: int = 16,
) -> int:
    room = max_ctx - prompt_len - safety_margin
    if room < 1:
        raise ContextOverflowError(prompt_len, requested_max or 0, max_ctx, room)
    if requested_max is None or requested_max <= 0:
        return min(16384, room)
    if requested_max > room:
        if fit_max_tokens:
            return room
        raise ContextOverflowError(prompt_len, requested_max, max_ctx, room)
    return int(requested_max)


def compute_thinking_budget(
    req_budget: int | None,
    cfg_budget: int,
    max_tokens: int,
    thinking_disabled: bool = False,
) -> int:
    if thinking_disabled:
        return 0
    budget = cfg_budget if req_budget is None else int(req_budget)
    if budget <= 0:
        return 0
    if max_tokens > 0 and budget >= max_tokens:
        return max(64, max_tokens // 2)
    return budget


class LoopDetector:
    """Detects single-token stuck runs and periodic n-gram repetition cycles."""

    def __init__(self, repeat_stop_tokens: int = 128, max_window: int = 512):
        self.repeat_stop_tokens = max(0, int(repeat_stop_tokens))
        self.max_window = max_window
        self.history: list[int] = []
        self.same_run = 0
        self.last_tok: int | None = None

    def push(self, tid: int, in_reasoning: bool) -> str | None:
        if tid == self.last_tok:
            self.same_run += 1
        else:
            self.last_tok = tid
            self.same_run = 1
        self.history.append(tid)
        if len(self.history) > self.max_window:
            self.history = self.history[-self.max_window :]

        if self.repeat_stop_tokens > 0 and self.same_run >= self.repeat_stop_tokens:
            return f"same_token_{self.same_run}"

        # Periodic cycle detection: check every 8 tokens once history is long enough
        n = len(self.history)
        if n >= 24 and (n & 7) == 0:
            min_reps = 6 if in_reasoning else 12
            max_period = min(32, n // min_reps)
            h = self.history
            for period in range(2, max_period + 1):
                need = period * min_reps
                if n < need:
                    break
                pat = h[n - period :]
                ok = True
                for r in range(2, min_reps + 1):
                    if h[n - r * period : n - (r - 1) * period] != pat:
                        ok = False
                        break
                if ok:
                    return f"cycle_p{period}_x{min_reps}"
        return None

    def reset_after_recovery(self) -> None:
        self.history.clear()
        self.same_run = 0
        self.last_tok = None
