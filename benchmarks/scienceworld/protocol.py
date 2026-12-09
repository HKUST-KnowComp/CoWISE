"""ScienceWorld prompted-thinking protocol, action parser, and ETO prompt fitting."""
from __future__ import annotations

from dataclasses import dataclass
import re
import sys
import types
from typing import Any, Sequence

from benchmarks.config import ProtocolSpec
from rollout.context import ContextBudgetExceeded


_SCIENCEWORLD_ACTION_HEADING = "The available actions are:"
_SCIENCEWORLD_FORMAT_HEADING = "Your response should use the following format:"
_SCIENCEWORLD_TAGGED_THOUGHT_ACTION = re.compile(
    r"^\s*<think>\s*(?P<thought>.*?)\s*</think>\s*"
    r"<action>\s*(?P<action>.+?)\s*</action>\s*$",
    re.DOTALL | re.IGNORECASE,
)
_SCIENCEWORLD_TAGGED_ACTION_ONLY = re.compile(
    r"^\s*<action>\s*(?P<action>[^\r\n]+?)\s*</action>\s*$",
    re.DOTALL | re.IGNORECASE,
)
_THOUGHT_ACTION = re.compile(
    r"^\s*Thought:\s*(?P<thought>.*?)\s*\nAction:\s*(?P<action>.+?)\s*$",
    re.DOTALL,
)
_SCIENCEWORLD_ACTION_HELP = (
    "Interact with the ScienceWorld environment and use the available action templates.\n\n"
    "Each environment action is one command using the action templates above. "
    "Replace OBJ with an observed object's name and LOC with a listed room name. "
    "Use the object's name as the basis of its reference, adding identifying details "
    "from the observation when needed to distinguish it. Observations describe objects "
    "in prose; action arguments use object references following the syntax illustrated "
    "in the demonstration. A command performs one operation; express multi-step plans "
    "across separate turns."
)


@dataclass(frozen=True)
class ScienceWorldTurn:
    kind: str
    raw: str
    action: str | None = None
    thought: str | None = None


def _scienceworld_split_instruction(instruction: str) -> tuple[str, str]:
    """Split ETO's instruction into intro and unchanged action templates."""
    text = str(instruction or "").strip()
    if not text:
        return "", ""
    action_match = re.search(
        rf"(?mi)^\s*{re.escape(_SCIENCEWORLD_ACTION_HEADING)}\s*$",
        text,
    )
    if action_match is None:
        return text, ""
    format_match = re.search(
        rf"(?mi)^\s*{re.escape(_SCIENCEWORLD_FORMAT_HEADING)}\s*$",
        text[action_match.end():],
    )
    action_end = (
        action_match.end() + format_match.start()
        if format_match is not None
        else len(text)
    )
    return text[:action_match.start()].strip(), text[action_match.start():action_end].strip()


def scienceworld_single_turn_format_instruction(spec: ProtocolSpec) -> str:
    """Return the action format for this backbone."""
    if spec.model_family == "qwen2.5":
        return (
            "Now it's your turn to take one action for the current step.\n"
            "You should first reason step-by-step about the current situation. "
            "This reasoning process MUST be enclosed within <think> </think> tags.\n"
            "Once you've finished your reasoning, choose one environment action for "
            "the current step and present it within <action> </action> tags."
        )
    return (
        "Now it's your turn to take one action for the current step.\n"
        "You should first reason step-by-step about the current situation and "
        'write it as "Thought: <brief reasoning>".\n'
        "Once you have finished reasoning, choose one environment action for the "
        'current step and present it as "Action: <one environment action>".'
    )


def _scienceworld_thought_action(content: str) -> tuple[str, str] | None:
    for pattern in (_SCIENCEWORLD_TAGGED_THOUGHT_ACTION, _THOUGHT_ACTION):
        match = pattern.fullmatch(content)
        if match:
            return match.group("thought").strip(), match.group("action").strip()
    return None


def _scienceworld_example_action(content: str) -> str | None:
    if content.strip() == "OK":
        return None
    pair = _scienceworld_thought_action(content)
    if pair is not None:
        return pair[1]
    match = _SCIENCEWORLD_TAGGED_ACTION_ONLY.fullmatch(content)
    if match:
        return match.group("action").strip()
    match = re.fullmatch(r"\s*Action:\s*(?P<action>.+?)\s*", content, re.DOTALL)
    if match:
        return match.group("action").strip()
    return None


def _scienceworld_render_response(
    spec: ProtocolSpec,
    action: str,
    *,
    thought: str | None = None,
    raw: str | None = None,
) -> str:
    if raw is not None and str(raw).strip():
        return str(raw).strip()
    action = str(action or "").strip()
    thought = str(thought or "").strip()
    if spec.model_family == "qwen2.5":
        if thought:
            return f"<think>{thought}</think>\n<action>{action}</action>"
        return f"<action>{action}</action>"
    if thought:
        return f"Thought: {thought}\nAction: {action}"
    return f"Action: {action}"


def _scienceworld_project_example(content: str, spec: ProtocolSpec) -> str | None:
    pair = _scienceworld_thought_action(content)
    if pair is not None:
        thought, action = pair
        return _scienceworld_render_response(spec, action, thought=thought)
    action = _scienceworld_example_action(content)
    if action is None:
        return None
    return _scienceworld_render_response(spec, action)


def _scienceworld_example_task_and_history(
    examples: Sequence[dict[str, Any]],
    spec: ProtocolSpec,
) -> tuple[str, list[str]]:
    example_task = ""
    transcript: list[dict[str, Any]] = []
    for message in examples:
        content = str(message.get("content", "")).strip()
        if not content or content == "OK":
            continue
        if not example_task and message.get("role") == "user":
            example_task = content
            continue
        transcript.append(message)

    history: list[str] = []
    pending_observation = ""
    action_index = 0
    for message in transcript:
        content = str(message.get("content", "")).strip()
        if message.get("role") == "user":
            if content.lower().startswith("observation:"):
                pending_observation = content.split(":", 1)[1].strip()
            continue
        if message.get("role") != "assistant":
            continue
        response = _scienceworld_project_example(content, spec)
        if response is None:
            continue
        action_index += 1
        history.append(
            f"[Observation {action_index}: '{pending_observation}', "
            f"Action {action_index}: '{response}']"
        )
        pending_observation = ""
    return example_task, history


def _scienceworld_task_and_examples(
    messages: Sequence[dict[str, Any]],
) -> tuple[str, str, list[dict[str, Any]]]:
    if not messages:
        raise ValueError("ScienceWorld ETO reset returned an empty conversation")
    user_indices = [
        index for index, message in enumerate(messages)
        if message.get("role") == "user"
    ]
    task_index = user_indices[-1] if user_indices else len(messages) - 1
    task = str(messages[task_index].get("content", "")).strip()
    if not task:
        raise ValueError("ScienceWorld ETO reset returned an empty task")
    before_task = list(messages[:task_index])
    instruction_index = next(
        (index for index, message in enumerate(before_task)
         if message.get("role") in ("system", "user")),
        None,
    )
    if instruction_index is None:
        instruction = ""
        examples = before_task
    else:
        instruction = str(before_task[instruction_index].get("content", "")).strip()
        examples = before_task[instruction_index + 1:]
    return instruction, task, examples


def scienceworld_single_turn_prompt(
    messages: Sequence[dict[str, Any]],
    spec: ProtocolSpec,
    *,
    trajectory: Sequence[dict[str, Any]] = (),
    current_observation: str | None = None,
    retained_blocks: int | None = None,
) -> str:
    """Build a prompt with one ETO example and the retained rollout history."""
    if retained_blocks is not None and retained_blocks < 0:
        raise ValueError("retained_blocks must be non-negative")
    instruction, task, examples = _scienceworld_task_and_examples(messages)
    intro, action_templates = _scienceworld_split_instruction(instruction)
    example_task, example_history = _scienceworld_example_task_and_history(examples, spec)

    parts: list[str] = []
    if intro:
        parts.append(intro)
    parts.extend(["---", "Here is an example."])
    if example_task:
        parts.append(example_task)
    if example_history:
        parts.append("\n".join(example_history))
    parts.extend(["---", "Now, it's your turn and here is the task.", task])

    kept = len(trajectory) if retained_blocks is None else min(retained_blocks, len(trajectory))
    if kept:
        step_count = len(trajectory)
        retained = list(trajectory[-kept:])
        first_step = step_count - kept + 1
        history_lines = []
        for offset, block in enumerate(retained):
            observation = str(block.get("observation") or "")
            action = str(block.get("action") or "")
            invalid = bool(block.get("invalid"))
            response = None if invalid else block.get("action_response")
            rendered_action = (
                action
                if invalid
                else _scienceworld_render_response(
                    spec,
                    action,
                    thought=block.get("thought"),
                    raw=str(response) if response is not None else None,
                )
            )
            index = first_step + offset
            history_lines.append(
                f"[Observation {index}: '{observation}', Action {index}: '{rendered_action}']"
            )
        history_text = "\n".join(history_lines)
        parts.append(
            f"Prior to this step, you have already taken {step_count} step(s). "
            f"Below are the most recent {kept} observations and the corresponding "
            f"actions you took:\n{history_text}"
        )
    if current_observation is not None:
        visible_observation = str(current_observation).strip()
        if visible_observation and visible_observation[-1] not in ".!?":
            visible_observation += "."
        if visible_observation:
            parts.append(
                f"You are now at step {len(trajectory) + 1} and your current observation "
                f"is: {visible_observation}"
            )
    if action_templates:
        parts.append(action_templates)
    parts.append(_SCIENCEWORLD_ACTION_HELP)
    parts.append(scienceworld_single_turn_format_instruction(spec))
    return "\n\n".join(part for part in parts if part is not None and str(part).strip())


def _scienceworld_robust_action(text: str) -> str | None:
    """Recover only single-command wrappers; never rewrite arguments."""
    value = text.strip()
    explicit = False
    for pattern in (
        r"\[action\]([^<>\[\]\r\n]+)\[/action\]",
        r"\[action>([^<>\[\]\r\n]+)</action>\]?",
    ):
        match = re.fullmatch(pattern, value, re.IGNORECASE)
        if match:
            value = match[1].strip()
            explicit = True
            break
    if not explicit:
        match = re.fullmatch(r"<([^<>\r\n]+)>(?:</action>)?", value, re.IGNORECASE)
        if match:
            value = match[1].strip()
    verbs = r"(?:open|close|activate|deactivate|connect|disconnect|use|look|examine|read|move|pick up|pour|mix|teleport|focus|wait1?)"
    if (not value or re.search(r"[<>\[\]\r\n;]", value)
            or re.search(r"\b(?:then|and then)\b|\band\s+" + verbs + r"\b", value, re.I)):
        return None
    if not explicit:
        obj = r"[^<>\[\]\r\n;]+"
        template = (
            r"(?:look around|wait|wait1|"
            r"(?:open|close|activate|deactivate|disconnect|examine|read|mix|pick up|look at|focus on) " + obj
            + r"|(?:connect|move) " + obj + r" to " + obj
            + r"|pour " + obj + r" into " + obj
            + r"|use " + obj + r"|teleport to " + obj + r")"
        )
        if not re.fullmatch(template, value):
            return None
    return value


def _scienceworld_robust_recovery(text: str, spec: ProtocolSpec) -> ScienceWorldTurn:
    invalid = ScienceWorldTurn("invalid", text)
    if spec.model_family == "qwen2.5":
        match = re.fullmatch(r"\s*<think>(.*?)</think>\s*(.+?)\s*", text, re.S | re.I)
        if not match or re.search(r"</?think>", match[1], re.I):
            return invalid
        action = _scienceworld_robust_action(match[2])
        return (ScienceWorldTurn("action", text, action=action, thought=match[1].strip())
                if action else invalid)
    if not text.startswith("Thought:"):
        return invalid
    lines = text.rstrip().splitlines()
    if not lines or not lines[-1].startswith("Action:"):
        return invalid
    actions = [line[len("Action:"):].strip() for line in lines if line.startswith("Action:")]
    if not actions or any(action != actions[-1] for action in actions):
        return invalid
    action = actions[-1]
    if re.search(r"</?(?:think|thought|thinking|action)\b|\[/?action", text, re.I):
        return invalid
    if not action or re.search(r"[<>\[\];]", action):
        return invalid
    return ScienceWorldTurn("action", text, action=action,
                            thought="\n".join(lines[:-1])[len("Thought:"):].strip())


def _unwrap_response(text: str) -> str:
    match = re.fullmatch(r'\s*```[^\r\n]*\n(.*?)\n```\s*', text, re.S)
    return match[1].strip() if match else text.strip()


def parse_scienceworld_single_turn(text: str, spec: ProtocolSpec) -> ScienceWorldTurn:
    """Parse the prompted thought and one ScienceWorld command."""
    candidate = _unwrap_response(text) if spec.parser == "robust" else text
    pattern = _SCIENCEWORLD_TAGGED_THOUGHT_ACTION if spec.model_family == "qwen2.5" else _THOUGHT_ACTION
    match = pattern.fullmatch(candidate)
    if match and "\n" not in match.group("action").strip():
        return ScienceWorldTurn(
            "action", text, action=match.group("action").strip(),
            thought=match.group("thought").strip(),
        )
    if spec.parser == "robust":
        recovered = _scienceworld_robust_recovery(candidate, spec)
        return ScienceWorldTurn(recovered.kind, text, action=recovered.action,
                                thought=recovered.thought)
    return ScienceWorldTurn("invalid", text)


def fit_scienceworld_single_turn_prompt(
    *,
    reset_messages: list[dict[str, Any]],
    spec: ProtocolSpec,
    trajectory: list[dict[str, Any]],
    current_observation: str | None,
    max_input_tokens: int,
    count_tokens,
) -> list[dict[str, Any]]:
    """Fit the single user prompt by dropping oldest history blocks only."""
    for kept in range(len(trajectory), -1, -1):
        prompt = scienceworld_single_turn_prompt(
            reset_messages,
            spec,
            trajectory=trajectory,
            current_observation=current_observation,
            retained_blocks=kept,
        )
        messages = [{"role": "user", "content": prompt}]
        if count_tokens(messages, None) <= max_input_tokens:
            return messages
    raise ContextBudgetExceeded(
        "The fixed ScienceWorld instruction/example/task context alone exceeds "
        f"max_input_tokens={max_input_tokens}."
    )


def install_unused_eto_import_stubs() -> None:
    """Satisfy ETO's eager imports for benchmarks unused by this runner."""
    if "alfworld" not in sys.modules:
        alfworld = types.ModuleType("alfworld")
        agents = types.ModuleType("alfworld.agents")
        environment = types.ModuleType("alfworld.agents.environment")
        environment.AlfredTWEnv = type("AlfredTWEnv", (), {})
        agents.environment = environment
        alfworld.agents = agents
        sys.modules.update(
            {
                "alfworld": alfworld,
                "alfworld.agents": agents,
                "alfworld.agents.environment": environment,
            }
        )
    if "webshop" not in sys.modules:
        webshop = types.ModuleType("webshop")
        web_agent_site = types.ModuleType("webshop.web_agent_site")
        envs = types.ModuleType("webshop.web_agent_site.envs")
        envs.WebAgentTextEnv = type("WebAgentTextEnv", (), {})
        web_agent_site.envs = envs
        webshop.web_agent_site = web_agent_site
        sys.modules.update(
            {
                "webshop": webshop,
                "webshop.web_agent_site": web_agent_site,
                "webshop.web_agent_site.envs": envs,
            }
        )
    if "fastchat" not in sys.modules:
        fastchat = types.ModuleType("fastchat")
        model = types.ModuleType("fastchat.model")
        adapter = types.ModuleType("fastchat.model.model_adapter")

        def unused_conversation_template(_model_name):
            raise RuntimeError("FastChat is unused by the ScienceWorld runner")

        adapter.get_conversation_template = unused_conversation_template
        model.model_adapter = adapter
        fastchat.model = model
        sys.modules.update(
            {
                "fastchat": fastchat,
                "fastchat.model": model,
                "fastchat.model.model_adapter": adapter,
            }
        )
