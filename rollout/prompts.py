"""World-model and action-review prompts shared by rollout and training."""
from pathlib import Path
import json
import re


REVIEW_INSTRUCTION = """Based on the task, current context, and predicted outcome, decide whether
to keep the proposed action or replace it with a better action for the
same step.

Choose KEEP to accept the proposed action, or REVISE and provide one
replacement action. If the proposal has no validly formatted action,
choose REVISE."""


TAGGED_FORMAT = """Respond in one of these formats:

<decision>KEEP</decision>

<decision>REVISE</decision>
<action>replacement action</action>"""


PLAIN_FORMAT = """Respond in one of these formats:

Decision: KEEP

Decision: REVISE
Action: replacement action"""


ENVIRONMENTS = {
    "alfworld": "the ALFRED Embodied Environment",
    "webshop": "the WebShop e-commerce environment",
    "scienceworld": "the ScienceWorld environment for scientific tasks",
    "hotpotqa": "the HotpotQA search environment",
}


ROOT = Path(__file__).parent


SCAFFOLD = (ROOT / "world_model_template.py").read_text().split("def parse_observation", 1)[1]


SCAFFOLD = "def parse_observation" + SCAFFOLD.strip("\n") + "\n"


TEMPLATE = Path(__file__).with_name("world_model_prompt.txt").read_text()


PLACEHOLDERS = re.compile(r"\{(environment_name|task|completed_steps|observation_before|program_before|belief_before|proposed_action)\}")


def render_prompt(row):
    context = row["environment_context"]
    workspace = row["workspace_before"]
    belief = workspace["belief"]
    if belief is not None and not isinstance(belief, dict):
        raise ValueError("belief must be null or a JSON object")
    step = row["step"]
    if type(step) is not int or step < 0:
        raise ValueError("step must count completed actions")
    program = workspace["program"]
    if not isinstance(program, str):
        raise ValueError("workspace program must be a string")
    observation = context["current_observation"]
    if observation is None:
        if step != 0:
            raise ValueError("missing observation after the first step")
        observation = "No environment observation was provided to the agent before its first action."
    values = dict(environment_name=ENVIRONMENTS[row["benchmark"]], task=context["task"],
                  completed_steps=str(step), observation_before=observation,
                  program_before=program if program.strip() else SCAFFOLD.rstrip(),
                  belief_before=json.dumps(belief, ensure_ascii=False, indent=2, allow_nan=False),
                  proposed_action=row["action"])
    if not all(isinstance(v, str) for v in values.values()):
        raise ValueError("prompt fields must be strings")
    # One pass: embedded braces in observations/source code remain literal.
    return PLACEHOLDERS.sub(lambda match: values[match[1]], TEMPLATE).rstrip()
