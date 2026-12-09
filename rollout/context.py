"""Token-budgeted chat history for interactive benchmark evaluation."""

from __future__ import annotations

import json
from typing import Any, Callable, Sequence


Message = dict[str, Any]
TokenCounter = Callable[[Sequence[Message], Sequence[dict[str, Any]] | None], int]


class ContextBudgetExceeded(ValueError):
    """Required context cannot fit; callers must record a per-task failure."""


def make_hf_token_counter(tokenizer: Any, *, enable_thinking: bool = False) -> TokenCounter:
    """Return a counter including chat-template and tool-schema overhead."""
    def count(messages: Sequence[Message], tools: Sequence[dict[str, Any]] | None) -> int:
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True,
                                  "enable_thinking": enable_thinking}
        if tools:
            kwargs["tools"] = list(tools)
        try:
            encoded = tokenizer.apply_chat_template(list(messages), **kwargs)
            if isinstance(encoded, dict) or hasattr(encoded, "keys"):
                input_ids = encoded["input_ids"]
                if hasattr(input_ids, "shape"):
                    return int(input_ids.shape[-1])
                if input_ids and isinstance(input_ids[0], (list, tuple)):
                    return len(input_ids[0])
                return len(input_ids)
            return len(encoded)
        except (TypeError, ValueError, NotImplementedError):
            payload = json.dumps(
                {"messages": list(messages), "tools": list(tools or [])},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            return len(tokenizer.encode(payload, add_special_tokens=True))

    return count
