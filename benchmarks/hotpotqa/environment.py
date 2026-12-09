"""HotpotQA training environment adapter and token-budgeted prompt fitting."""
from __future__ import annotations

from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import re

from benchmarks.config import ProtocolSpec
from benchmarks.hotpotqa.protocol import (
    HotpotQAAdapter,
    Retriever,
    training_action,
)
from rollout.context import (
    ContextBudgetExceeded,
    make_hf_token_counter,
)
from rollout.controller import Candidate, Situation
from rollout.tokenizer import load_tokenizer


_CANONICAL_ACTION = re.compile(r"(Search|Answer):[ \t]*(\S[^\r\n]*)")


def fit_prompt(adapter, history, observation, *, history_length,
               max_input_tokens, count_tokens):
    """Keep one user message, removing only oldest complete history blocks."""
    if history_length < 0 or max_input_tokens <= 0:
        raise ValueError("Invalid history/input budget")
    for retained in range(min(history_length, len(history)), -1, -1):
        messages = [{"role": "user", "content": adapter.render(
            history, observation, retained)}]
        tokens = count_tokens(messages, None)
        if tokens <= max_input_tokens:
            return messages, {"input_tokens": tokens, "history_retained": retained,
                              "history_omitted": len(history) - retained}
    raise ContextBudgetExceeded(
        "Question, current observation and instructions exceed the input budget; "
        "they will not be silently truncated."
    )


@lru_cache(maxsize=4)
def _cached_token_counter(tokenizer_path):
    """Load each tokenizer once per persistent environment worker."""
    tokenizer = load_tokenizer(tokenizer_path)
    return make_hf_token_counter(tokenizer, enable_thinking=False)


def create_hotpotqa_retriever(config):
    return Retriever(
        config["retrieval_url"],
        int(config["retrieval_topk"]),
        float(config["retrieval_timeout"]),
    )


def hotpotqa_rpc_timeout(config):
    """Allow the Retriever's bounded retry policy to finish cleanly."""
    request_time = float(config["retrieval_timeout"]) * Retriever.max_retries
    retry_wait = Retriever.initial_retry_delay * sum(
        range(1, Retriever.max_retries)
    )
    return max(180.0, request_time + retry_wait + 30.0)


def _task(job):
    required = ("id", "question", "answer", "split")
    if any(not isinstance(job.get(key), str) or not job[key].strip() for key in required):
        raise ValueError("HotpotQA job requires nonempty id/question/answer/split")
    return {key: job[key] for key in ("id", "question", "answer")}


class HotpotQAEnvironment:
    """One explicit HotpotQA episode owned by the CPU environment sidecar."""

    def __init__(self, *, job, config, family, retriever=None, count_tokens=None):
        if family not in ("qwen2.5", "qwen3.5"):
            raise ValueError("Unsupported HotpotQA model family")
        if config.get("parser_mode") not in ("default", "robust"):
            raise ValueError("HotpotQA parser_mode must be default or robust")
        for name in ("max_steps", "max_input_tokens"):
            if type(config.get(name)) is not int or config[name] <= 0:
                raise ValueError(f"HotpotQA {name} must be a positive integer")
        if type(config.get("history_length")) is not int or config["history_length"] < 0:
            raise ValueError("HotpotQA history_length must be a nonnegative integer")
        self.family = family
        self.parser_mode = config["parser_mode"]
        self.max_steps = config["max_steps"]
        self.history_length = config["history_length"]
        self.max_input_tokens = config["max_input_tokens"]
        self.task_record = _task(job)
        self.spec = ProtocolSpec(family, parser="default")
        self.owns_retriever = retriever is None
        self.retriever = retriever or create_hotpotqa_retriever(config)
        self.adapter = HotpotQAAdapter(self.task_record, self.spec, self.retriever)
        if count_tokens is None:
            count_tokens = _cached_token_counter(
                str(Path(config["tokenizer_path"]).resolve())
            )
        self.count_tokens = count_tokens
        self.history = []
        self.observation = self.adapter.initial_observation
        self.agent_steps = 0
        self.completed_steps = 0
        self.done = False
        self.pending_error = None
        self.answer = None
        self.em = self.f1 = 0.0
        self.last_outcome = {}

    def _messages(self):
        def fit(history_length):
            messages, _ = fit_prompt(
                self.adapter,
                self.history,
                self.observation,
                history_length=history_length,
                max_input_tokens=self.max_input_tokens,
                count_tokens=self.count_tokens,
            )
            history_step = len(self.history) + 1
            agent_step = self.agent_steps + 1
            if history_step != agent_step:
                old = f"You are now at step {history_step}"
                new = f"You are now at step {agent_step}"
                content = messages[0]["content"]
                if content.count(old) != 1:
                    raise ValueError(
                        "HotpotQA prompt no longer exposes the expected step marker"
                    )
                messages[0]["content"] = content.replace(old, new, 1)
            return messages

        if not self.pending_error:
            return fit(self.history_length)

        suffix = (
            "\n\nPrevious attempt could not be executed:\n"
            + self.pending_error
        )
        limit = min(self.history_length, len(self.history))
        for retained in range(limit, -1, -1):
            messages = fit(retained)
            messages[0]["content"] += suffix
            if self.count_tokens(messages, None) <= self.max_input_tokens:
                return messages
        raise ContextBudgetExceeded(
            "The HotpotQA task/current observation/error feedback exceeds "
            f"max_input_tokens={self.max_input_tokens}."
        )

    def situation(self):
        return Situation(
            "hotpotqa",
            self.task_record["question"],
            self.observation,
            self.completed_steps,
            self._messages(),
        )

    @staticmethod
    def _parse_canonical(action):
        if not isinstance(action, str):
            return None
        match = _CANONICAL_ACTION.fullmatch(action.strip())
        if not match:
            return None
        return {"kind": match[1].lower(), "value": match[2].strip()}

    @staticmethod
    def _canonical(action):
        return action["kind"].capitalize() + ": " + action["value"]

    def check_action(self, action):
        return None if self._parse_canonical(action) else (
            "Invalid action format: expected Search: query or Answer: answer."
        )

    def parse_draft(self, raw):
        strict = self.adapter.parse(raw)
        if self.parser_mode == "robust":
            action, valid = training_action(self.adapter, raw)
        else:
            action, valid = strict, strict is not None
        canonical = self._canonical(action) if action is not None else None
        return Candidate(raw, canonical, bool(valid), self.check_action(canonical))

    def is_terminal(self, candidate):
        action = self._parse_canonical(candidate.action)
        return bool(action and action["kind"] == "answer")

    def _history_output(self, candidate, action):
        parsed, _ = training_action(self.adapter, candidate.raw)
        if parsed == action:
            return candidate.raw
        if self.family == "qwen2.5":
            return f"<{action['kind']}>{action['value']}</{action['kind']}>"
        return self._canonical(action)

    def _record(self, candidate, action, before, after):
        self.history.append({
            "step": self.completed_steps,
            "observation_before": before,
            "raw_model_output": self._history_output(candidate, action),
            "parsed_action": deepcopy(action),
            "format_valid": candidate.format_valid,
            "observation_after": after,
        })

    def execute(self, candidate, *, agent_step=None):
        action = self._parse_canonical(candidate.action)
        if action is None:
            raise ValueError("HotpotQA execute received a noncanonical action")
        if agent_step is None:
            agent_step = self.agent_steps + 1
        if type(agent_step) is not int or agent_step <= 0:
            raise ValueError("HotpotQA agent_step must be a positive integer")
        if agent_step != self.agent_steps + 1:
            raise ValueError("HotpotQA agent steps must be consecutive")
        before = self.observation
        self.agent_steps = agent_step
        self.pending_error = None
        reward = 0.0
        environment_called = False
        after = None
        reason = ""
        if action["kind"] == "answer":
            self.answer = action["value"]
            metrics = self.adapter.score(self.answer)
            self.em, self.f1 = float(metrics["em"]), float(metrics["f1"])
            reward, self.done, reason = self.em, True, "answer"
        elif agent_step >= self.max_steps:
            self.done, reason = True, "max_steps"
        else:
            feedback = self.adapter.execute(action)
            if feedback.get("metadata", {}).get("status") == "api_error":
                raise RuntimeError(
                    "Retriever exhausted its bounded retries: "
                    + str(feedback["metadata"].get("error"))
                )
            self.observation = feedback["observation"]
            after = self.observation
            environment_called = True
            self.completed_steps += 1
            self._record(candidate, action, before, after)
        if not self.done:
            try:
                self._messages()
            except ContextBudgetExceeded:
                self.done, reason = True, "context_budget_exceeded"
        self.last_outcome = {
            "observation": self.observation,
            "reward": reward,
            "task_score": self.f1,
            "done": self.done,
            "success": bool(self.em),
            "em": self.em,
            "f1": self.f1,
            "answer": self.answer,
            "environment_called": environment_called,
            "terminate_reason": reason,
            "action_rejected": False,
        }
        return deepcopy(self.last_outcome)

    def reject(self, candidate, *, agent_step=None):
        if agent_step is None:
            agent_step = self.agent_steps + 1
        if type(agent_step) is not int or agent_step <= 0:
            raise ValueError("HotpotQA agent_step must be a positive integer")
        if agent_step != self.agent_steps + 1:
            raise ValueError("HotpotQA agent steps must be consecutive")
        self.agent_steps = agent_step
        self.pending_error = candidate.error or "Invalid format."
        reason = ""
        if agent_step >= self.max_steps:
            self.done, reason = True, "max_steps"
        else:
            try:
                self._messages()
            except ContextBudgetExceeded:
                self.done, reason = True, "context_budget_exceeded"
        return {
            "observation": self.pending_error,
            "reward": 0.0,
            "task_score": self.f1,
            "done": self.done,
            "success": bool(self.em),
            "em": self.em,
            "f1": self.f1,
            "answer": self.answer,
            "environment_called": False,
            "executed": False,
            "action_rejected": False,
            "terminate_reason": reason,
        }

    def close(self):
        if self.owns_retriever:
            self.retriever.close()


def create_hotpotqa_environment(
    job,
    config,
    family,
    *,
    retriever=None,
    count_tokens=None,
):
    return HotpotQAEnvironment(
        job=job,
        config=config,
        family=family,
        retriever=retriever,
        count_tokens=count_tokens,
    )
