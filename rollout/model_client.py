from __future__ import annotations

from dataclasses import dataclass
import json
import os
import random
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import ProxyHandler, Request, build_opener, urlopen


_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def open_request(request: Request, timeout: float):
    """Bypass inherited proxies for model servers on this machine."""
    if urlparse(request.full_url).hostname in _LOOPBACK_HOSTS:
        return build_opener(ProxyHandler({})).open(request, timeout=timeout)
    return urlopen(request, timeout=timeout)


@dataclass(frozen=True)
class ModelConfig:
    api_url: str
    model: str
    temperature: float
    max_tokens: int
    api_key_env: str | None = None
    timeout: float = 120
    retries: int = 2
    top_logprobs: int = 0
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    presence_penalty: float | None = None
    repetition_penalty: float | None = None
    chat_template_kwargs: dict[str, Any] | None = None


def call_model(config: ModelConfig, prompt_messages: list[dict[str, str]],
               seed: int, require_logprobs: bool = False) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": config.model,
        "messages": prompt_messages,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "seed": seed,
    }
    if config.chat_template_kwargs:
        body["chat_template_kwargs"] = config.chat_template_kwargs
    for name in ("top_p", "top_k", "min_p", "presence_penalty",
                 "repetition_penalty"):
        value = getattr(config, name)
        if value is not None:
            body[name] = value
    if require_logprobs:
        body.update(logprobs=True, top_logprobs=config.top_logprobs)
    headers = {"Content-Type": "application/json"}
    if config.api_key_env:
        secret = os.environ.get(config.api_key_env)
        if not secret:
            raise RuntimeError(f"Missing environment variable: {config.api_key_env}")
        headers["Authorization"] = f"Bearer {secret}"
    payload = json.dumps(body).encode()
    for attempt in range(config.retries + 1):
        try:
            request = Request(config.api_url, payload, headers, method="POST")
            with open_request(request, timeout=config.timeout) as response:
                raw = json.load(response)
            choice = raw["choices"][0]
            content = choice["message"].get("content")
            reasoning_content = (choice["message"].get("reasoning_content")
                                 or choice["message"].get("reasoning"))
            token_rows = (choice.get("logprobs") or {}).get("content") or []
            tokens = [{
                "token": row["token"],
                "logprob": float(row["logprob"]),
                "top_logprobs": row.get("top_logprobs") or [],
            } for row in token_rows]
            if content is None:
                content = ""
            if not isinstance(content, str):
                raise RuntimeError("Model returned non-string content")
            if not content.strip() and not reasoning_content:
                raise RuntimeError("Model returned empty content")
            if require_logprobs and not tokens:
                raise RuntimeError("Policy model returned no token logprobs")
            return {
                "content": content,
                "reasoning_content": reasoning_content,
                "tokens": tokens,
                "finish_reason": choice.get("finish_reason"),
                "usage": raw.get("usage"),
                "response_id": raw.get("id"),
                "response_model": raw.get("model"),
            }
        except (HTTPError, URLError) as error:
            if attempt == config.retries:
                raise RuntimeError(f"Model request failed: {error}") from error
            time.sleep(min(8, 0.5 * 2 ** attempt) + random.random() * 0.25)
    raise AssertionError("unreachable")


