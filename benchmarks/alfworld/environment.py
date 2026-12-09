"""ALFWorld action projection and the one-game GiGPO environment bridge."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import re
import sys

from .game import Episode


SPLITS = {
    "valid_seen": ("eval_in_distribution", 140),
    "valid_unseen": ("eval_out_of_distribution", 134),
}


_PLAIN_REASONING_ACTION = re.compile(
    r"\A\s*Thought:\s*(?P<thought>.+?)\r?\n+\s*"
    r"Action:\s*(?P<action>[^\r\n]+?)\s*\Z",
    flags=re.IGNORECASE | re.DOTALL,
)


def prompted_plain_projection(actions: list[str], action_pools: list[list[str]]):
    """Parse Qwen3.5 visible reasoning without native think tags."""
    del action_pools
    valids = [0] * len(actions)
    for index, original in enumerate(actions):
        match = _PLAIN_REASONING_ACTION.fullmatch(original)
        if match is None or re.search(r"[\u4e00-\u9fff]", original):
            actions[index] = original.lower()[-30:]
            continue
        thought = match.group("thought").strip()
        action = match.group("action").strip().lower()
        actions[index] = action
        valids[index] = int(bool(thought and action))
    return actions, valids


def robust_projection(actions: list[str], action_pools: list[list[str]],
                      base_projection, require_thinking: bool,
                      plain_reasoning: bool = False):
    """Use the protocol parser first, then recover one unambiguous admissible action."""
    originals = list(actions)
    projected, valids = base_projection(list(actions), action_pools)
    for index, original in enumerate(originals):
        if valids[index] or re.search(r"[\u4e00-\u9fff]", original):
            continue
        lowered = original.lower()
        if require_thinking:
            if "<think>" not in lowered or "</think>" not in lowered:
                continue
            search_text = lowered.rsplit("</think>", 1)[1]
        elif plain_reasoning:
            action_match = re.search(r"(?im)^\s*Action:\s*(.+?)\s*$", original)
            if action_match is None:
                continue
            search_text = action_match.group(1).lower()
        else:
            search_text = lowered
        candidates = []
        for action in action_pools[index]:
            action = action.strip().lower()
            if action == "help":
                continue
            if re.search(rf"(?<!\w){re.escape(action)}(?!\w)", search_text):
                candidates.append(action)
        candidates = list(dict.fromkeys(candidates))
        if len(candidates) == 1:
            projected[index] = candidates[0]
            valids[index] = 1
    return projected, valids


def render_thinking_prompt(prompt: str, family: str) -> str:
    if family == "qwen2.5":
        return prompt
    marker = "\nNow it's your turn to take an action."
    if marker not in prompt:
        raise ValueError("Could not locate the GiGPO response instruction block")
    final_instruction = (
        'You should first reason step-by-step about the current situation and write it as '
        '"Thought: <brief reasoning>".\n'
        'Once you have finished reasoning, choose an admissible action for the current step '
        'and present it as "Action: <one admissible action>".'
    )
    return prompt.split(marker, 1)[0] + f"""

Now it's your turn to take an action.
Choose exactly one action from the admissible actions above.
{final_instruction}
"""


def load_verl_agent(vendor_root: Path):
    root = str(vendor_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from agent_system.environments.env_manager import AlfWorldEnvironmentManager

    # Load projection.py directly so evaluation does not execute __init__.py -> envs.py
    # (which eagerly imports gymnasium, torchvision, and ray).
    projection_path = (
        vendor_root / "agent_system/environments/env_package/alfworld/projection.py"
    ).resolve()
    spec = importlib.util.spec_from_file_location(
        "cowise_upstream_alfworld_projection", projection_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load ALFWorld projection: {projection_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return AlfWorldEnvironmentManager, module.alfworld_projection


class SingleGameVector:
    """Manifest-controlled one-game adapter for the official verl-agent manager."""

    def __init__(self, episode: Episode, game_file: str):
        self.episode = episode
        self.game_file = game_file
        self.current_actions: list[str] = []

    @property
    def get_admissible_commands(self) -> list[list[str]]:
        return [self.current_actions]

    def reset(self):
        observation, info = self.episode.reset()
        self.current_actions = info["admissible_commands"]
        return [observation], None, [{
            "extra.gamefile": self.game_file,
            "won": info["won"],
        }]

    def step(self, actions: list[str]):
        observation, reward, done, info = self.episode.step(actions[0])
        self.current_actions = info["admissible_commands"]
        return [observation], None, [reward], [done], [{
            "extra.gamefile": self.game_file,
            "won": info["won"],
        }]

    def close(self) -> None:
        self.episode.close()
