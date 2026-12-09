"""Create a TextWorld environment for an explicitly listed game."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any


def _first(value: Any, default: Any = None) -> Any:
    if isinstance(value, (list, tuple)):
        return value[0] if value else default
    try:
        return value[0]
    except (KeyError, TypeError, IndexError):
        return value if value is not None else default


class Episode:
    def __init__(self, data_root: Path, base_config: Path,
                 game_file: Path, max_steps: int,
                 train_eval: str = "train"):
        try:
            import yaml
            from alfworld.agents.environment import get_environment
        except ImportError as error:
            raise RuntimeError("Run bash install.sh --benchmark alfworld first") from error
        os.environ["ALFWORLD_DATA"] = str(data_root.resolve())
        config = yaml.safe_load(base_config.read_text())
        config = copy.deepcopy(config)
        config["general"]["training_method"] = "dqn"
        config["rl"]["training"]["max_nb_steps_per_episode"] = max_steps
        config["env"]["domain_randomization"] = False
        wrapper = get_environment(config["env"]["type"])(config, train_eval=train_eval)
        target = str(game_file.resolve())
        if target not in {str(Path(x).resolve()) for x in wrapper.game_files}:
            raise ValueError(f"ALFWorld rejected game: {target}")
        wrapper.game_files = [target]
        wrapper.num_games = 1
        self.env = wrapper.init_env(batch_size=1)
        self.score = 0.0

    def reset(self) -> tuple[str, dict[str, Any]]:
        observations, infos = self.env.reset()
        self.score = 0.0
        return str(_first(observations, "")), self._infos(infos)

    def step(self, action: str) -> tuple[str, float, bool, dict[str, Any]]:
        observations, scores, dones, infos = self.env.step([action])
        score = float(_first(scores, 0.0))
        reward = score - self.score
        self.score = score
        return str(_first(observations, "")), reward, bool(_first(dones, False)), self._infos(infos)

    def _infos(self, infos: dict[str, Any]) -> dict[str, Any]:
        return {
            "admissible_commands": [str(x) for x in
                                    (_first(infos.get("admissible_commands"), []) or [])],
            "won": bool(_first(infos.get("won"), False)),
        }

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if close:
            close()
