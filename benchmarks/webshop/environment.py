"""The WebShop catalog, fixed synthetic reset, and action projection."""
from __future__ import annotations

import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from threading import Lock
import types
from typing import Any

from omegaconf import OmegaConf


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


_PLAIN_REASONING_ACTION = re.compile(
    r"\A\s*Thought:\s*(?P<thought>.+?)\r?\n+\s*"
    r"Action:\s*(?P<action>[^\r\n]+?)\s*\Z",
    flags=re.IGNORECASE | re.DOTALL,
)


def load_harness(vendor_root: Path):
    root = str(vendor_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from agent_system.environments.env_manager import WebshopEnvironmentManager

    # Importing the webshop package executes its __init__, which imports the
    # Ray-based training environment. Evaluation only needs the projection
    # function, so load that upstream file directly and keep Ray optional.
    projection_path = (
        vendor_root
        / "agent_system/environments/env_package/webshop/projection.py"
    ).resolve()
    spec = importlib.util.spec_from_file_location(
        "cowise_upstream_webshop_projection", projection_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load WebShop projection: {projection_path}")
    projection_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(projection_module)
    webshop_projection = projection_module.webshop_projection

    webshop_root = (vendor_root / "agent_system/environments/env_package/webshop/webshop").resolve()
    if str(webshop_root) not in sys.path:
        sys.path.insert(0, str(webshop_root))
    # Skip web_agent_site/envs/__init__.py so unused HTML-mode WebAgentSiteEnv
    # (which eagerly imports selenium) is never imported.
    from benchmarks.config import ensure_java_home
    ensure_java_home()
    if "web_agent_site.envs" not in sys.modules:
        import web_agent_site
        envs_pkg = types.ModuleType("web_agent_site.envs")
        envs_pkg.__path__ = [str(webshop_root / "web_agent_site/envs")]
        envs_pkg.__package__ = "web_agent_site.envs"
        web_agent_site.envs = envs_pkg
        sys.modules["web_agent_site.envs"] = envs_pkg
    from web_agent_site.envs.web_agent_text_env import WebAgentTextEnv
    return WebshopEnvironmentManager, webshop_projection, WebAgentTextEnv


class SingleWebshopVector:
    _reset_lock = Lock()

    def __init__(self, env: Any, job: dict[str, int]):
        self.env = env
        self.job = job

    def reset(self):
        # WebShop seeds Python/NumPy/Torch globals while choosing a synthetic
        # goal. Official training isolates each environment in a subprocess;
        # this evaluator uses threads, so serialize reset to preserve the same
        # deterministic seed-to-goal mapping.
        with self._reset_lock:
            if "goal_id" in self.job:
                observation, _ = self.env.reset(session=self.job["goal_id"])
            else:
                observation, _ = self.env.reset(seed=self.job["reset_seed"])
        info = {
            "available_actions": self.env.get_available_actions(),
            "won": False,
            "task_score": 0.0,
        }
        return [observation], [info]

    def step(self, actions: list[str]):
        observation, score, done, _ = self.env.step(actions[0])
        info = {
            "available_actions": self.env.get_available_actions(),
            "won": bool(done and score == 1.0),
            "task_score": float(score),
        }
        reward = 10.0 if info["won"] else 0.0
        return [observation], [reward], [done], [info]

    def close(self):
        self.env.close()


def prompted_projection(actions: list[str], official_projection):
    """Use GiGPO parsing first, then safely recover one unambiguous action."""
    originals = list(actions)
    projected, valids = official_projection(list(actions))
    for i, original in enumerate(originals):
        if valids[i]:
            continue
        if "<think>" not in original or "</think>" not in original:
            continue
        if re.search(r"[\u4e00-\u9fff]", original):
            continue
        after_think = original.rsplit("</think>", 1)[1]
        candidates = re.findall(
            r"(?i)(?:click|search)\[[^\r\n]*?\]", after_think
        )
        if len(candidates) == 1:
            projected[i] = candidates[0].strip().lower()
            valids[i] = 1
    return projected, valids


def prompted_plain_projection(actions: list[str]):
    """Match the Qwen3.5 WebShop training parser exactly."""
    projected: list[str] = []
    valids: list[int] = []
    for original in actions:
        match = _PLAIN_REASONING_ACTION.fullmatch(original)
        if match is None or re.search(r"[\u4e00-\u9fff]", original):
            projected.append(original.lower()[-20:])
            valids.append(0)
            continue
        thought = match.group("thought").strip()
        action = match.group("action").strip().lower()
        projected.append(action)
        valids.append(int(bool(thought and action)))
    return projected, valids


def prompted_plain_prompt(prompt: str) -> str:
    """Replace only the response protocol with the Qwen3.5 training protocol."""
    marker = re.search(
        r"\nNow it's your turn to take one action for the current step"
        r"(?: \(respond in English\))?\.",
        prompt,
    )
    if marker is None:
        raise ValueError("WebShop response instruction block not found")
    return prompt[:marker.start()] + """

Now it's your turn to take one action for the current step (respond in English).
You should first reason step-by-step about the current situation, then think carefully which admissible action best advances the shopping goal, and write it as "Thought: <brief reasoning>".
Once you have finished reasoning, choose an admissible action and present it as "Action: <one admissible action>".
"""


def create_manager(job: dict[str, int], config: dict[str, Any], family: str):
    if (config["product_catalog"], config["goal_protocol"]) != ("small", "gigpo_synthetic_128"):
        raise ValueError("Use the 1,000-product synthetic WebShop environment")
    manager_cls, official_projection, env_cls = load_harness(Path(config["vendor_root"]))
    data_root = Path(config["data_root"])
    product_file = data_root / "items_shuffle_1000.json"
    attribute_file = data_root / "items_ins_v2_1000.json"

    # The construction seed determines synthetic-goal order. Reset then
    # selects the goal recorded for this draw.
    env_seed = job.get("worker_seed")
    if env_seed is None:
        env_seed = config["environment_seed"] + job["draw"]
    env = env_cls(
        observation_mode="text",
        file_path=str(product_file),
        attr_path=str(attribute_file),
        human_attr_path=config.get('human_attr_path'),
        human_goals=False,
        num_products=1000,
        seed=env_seed,
    )
    products = env.server.product_item_dict
    index_docs = env.server.search_engine.num_docs
    if not products or abs(index_docs - len(products)) > max(1, len(products) * 0.01):
        raise ValueError(
            f"WebShop catalog/index mismatch: {len(products)} products, "
            f"{index_docs} indexed documents; catalog=small"
        )
    missing = [asin for asin in list(products)[:32]
               if env.server.search_engine.doc(asin) is None]
    if missing:
        raise ValueError(f"WebShop index is missing catalog ASINs: {missing}")
    if config.get("output_root"):
        _write_json(Path(config["output_root"]) / "environment.json", {
            "product_catalog": "small",
            "product_file": str(product_file.resolve()),
            "attribute_file": str(attribute_file.resolve()),
            "index_path": str((Path(config["vendor_root"]) /
                "agent_system/environments/env_package/webshop/webshop/search_engine/indexes_1k").resolve()),
            "products": len(products), "index_documents": index_docs,
            "human_goals": False,
            "goals": len(env.server.goals),
        })
    parser_mode = config.get("parser_mode", "robust")
    strict_projection = official_projection if family == "qwen2.5" else prompted_plain_projection
    if family == "qwen2.5" and parser_mode == "robust":
        def projection(actions):
            return prompted_projection(actions, official_projection)
    else:
        projection = strict_projection
    manager_arg = (
        "webshop"
        if "env_name" in inspect.signature(manager_cls.__init__).parameters
        else OmegaConf.create({"env": {"history_length": config["history_length"]}})
    )
    manager = manager_cls(SingleWebshopVector(env, job), projection, manager_arg)
    return manager, strict_projection
