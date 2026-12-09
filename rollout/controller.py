"""Joint Agent/WM rollout; no optimizer, teacher feedback, or reward coefficients.

Environment adapters own the existing benchmark prompt/parser and outer budget.
Only the selected branch can advance the real environment and persistent workspace.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import re
from typing import Callable, Protocol

from rollout.prompts import (
    REVIEW_INSTRUCTION, TAGGED_FORMAT, PLAIN_FORMAT,
)
from rollout.prompts import render_prompt
from rollout.prompts import SCAFFOLD


@dataclass
class Workspace:
    program: str = SCAFFOLD
    belief: dict | None = None


@dataclass
class Situation:
    benchmark: str
    task: str
    observation: str | None
    completed_steps: int
    messages: list[dict]


@dataclass
class Candidate:
    raw: str
    action: str | None
    format_valid: bool
    error: str | None = None

    @property
    def usable(self):
        return bool(self.action and not self.error)


class Environment(Protocol):
    def situation(self) -> Situation: ...
    def parse_draft(self, raw: str) -> Candidate: ...
    def check_action(self, action: str | None) -> str | None: ...
    def is_terminal(self, candidate: Candidate) -> bool: ...
    def execute(self, candidate: Candidate) -> dict: ...
    def reject(self, candidate: Candidate) -> dict: ...


WM_UNAVAILABLE = (
    'World model could not predict the outcome of this action. '
    'This is a world model failure, not evidence that the action itself is invalid or would fail.'
)


def review_messages(situation, candidate, feedback, *, tagged):
    """Same context/order as revision SFT; no fake labels/reference data."""
    messages = deepcopy(situation.messages)
    if len(messages) != 1 or messages[0]['role'] != 'user':
        raise ValueError('Expected the benchmark single-user prompted-thinking prompt')
    content = messages[0]['content']
    boundary = max(content.rfind(marker) for marker in (
        "\nNow it's your turn to take an action.",
        "\nNow it's your turn to take one action for the current step"))
    if boundary < 0:
        raise ValueError('Missing benchmark proposal instruction boundary')
    # Recovery and format scoring are independent in online rollout.
    instruction = REVIEW_INSTRUCTION.replace(
        'If the proposal has no validly formatted action,',
        'If no usable action can be recovered from the proposal,')
    messages[0]['content'] = (
        content[:boundary].rstrip()
        + '\n\nReview the proposed action for the current step.\n\nProposed action:\n'
        + (candidate.action if candidate.usable else candidate.raw)
        + '\n\nExpected outcome:\n' + feedback + '\n\n' + instruction
        + '\n\n' + (TAGGED_FORMAT if tagged else PLAIN_FORMAT))
    return messages


def parse_review(raw, *, tagged, previous, check_action):
    """Review has no thinking requirement; parse KEEP or REVISE directly."""
    keep = r'\s*<decision>KEEP</decision>\s*' if tagged else r'\s*Decision:\s*KEEP\s*'
    revise = (r'\s*<decision>REVISE</decision>\s*<action>([^<>\r\n]+)</action>\s*'
              if tagged else r'\s*Decision:\s*REVISE\s*\n\s*Action:\s*([^\r\n]+)\s*')
    if re.fullmatch(keep, raw):
        # KEEP ends review and preserves the original candidate as-is. Whether
        # that candidate can run is decided later by the environment boundary.
        return 'KEEP', previous, True
    match = re.fullmatch(revise, raw)
    if match:
        action = match[1].strip()
        return 'REVISE', Candidate(raw, action, True, check_action(action)), True
    # Retain a uniquely delimited replacement despite an invalid envelope.
    # Do not apply the draft parser (which requires thinking) to a review.
    found = (re.findall(r'<action>([^<>\r\n]+)</action>', raw) if tagged
             else re.findall(r'(?m)^\s*Action:\s*([^\r\n]+)', raw))
    action = found[0].strip() if len(found) == 1 else None
    return 'INVALID', Candidate(raw, action, False,
                               check_action(action) if action else 'Invalid format.'), False


def parse_world_model(raw):
    """Parse the four world-model response envelopes; Python syntax is checked separately."""
    match = re.fullmatch(
        r'\s*(?:<program>\s*(?P<program>.*?)\s*</program>\s*)?'
        r'(?:<prediction\s+source="code"\s*/>|'
        r'<prediction\s+source="text">(?P<text>.*?)</prediction>)\s*', raw, re.S)
    if not match:
        raise ValueError('Invalid world model output format.')
    program, text = match['program'], match['text']
    if program is not None and (not program.strip() or '<program>' in program or '</program>' in program):
        raise ValueError('Expected one nonempty replacement program.')
    if program is not None and program.strip().startswith('```'):
        raise ValueError('Program must be source, not a Markdown fence.')
    if text is not None and (not text.strip() or '<prediction' in text or '</prediction>' in text):
        raise ValueError('Expected one nonempty text prediction.')
    return program, 'code' if text is None else 'text', text.strip() if text is not None else None


def recover_world_model(raw):
    """Recover common wrappers only; never invent state, code, or source choice."""
    try:
        return (*parse_world_model(raw), True, [])
    except ValueError:
        pass
    candidate = raw.strip()
    recovery = []
    fence = re.fullmatch(r'```(?:xml|html|text)?\s*\n(.*?)\n```', candidate, re.S)
    if fence:
        candidate = fence[1].strip()
        recovery.append('outer_fence')
    # Remove code fences inside the explicitly delimited program only.
    program = re.match(r'(<program>\s*)```(?:python|py)?\s*\n(.*?)\n```\s*(</program>)', candidate, re.S)
    if program:
        candidate = '<program>\n' + program[2] + '\n</program>' + candidate[program.end():]
        recovery.append('program_fence')
    candidate, count = re.subn(r"(<prediction\s+source=)'(code|text)'", r'\1"\2"', candidate)
    if count:
        recovery.append('attribute_quotes')
    candidate, count = re.subn(r'<prediction\s+source="code"\s*>\s*</prediction>',
                               '<prediction source="code"/>', candidate)
    if count:
        recovery.append('empty_code_closing_tag')
    return (*parse_world_model(candidate), False, recovery)


class Simulation:
    def __init__(self, *, model: Callable, executor: Callable, tagged: bool,
                 wm_failure_policy: str = 'error_feedback', event_sink: Callable | None = None,
                 max_revisions: int = 3):
        if wm_failure_policy != 'error_feedback':
            raise ValueError('Supported WM failure policy is error_feedback')
        if type(max_revisions) is not int or max_revisions < 0:
            raise ValueError('max_revisions must be a nonnegative integer')
        self.max_revisions = max_revisions
        self.model, self.executor, self.tagged = model, executor, tagged
        self.wm_failure_policy = wm_failure_policy
        self.workspace = Workspace()
        self.events = []
        self.event_sink = event_sink

    def emit(self, event):
        event = deepcopy(event)
        event['event_id'] = len(self.events)
        self.events.append(event)
        if self.event_sink:
            self.event_sink(deepcopy(event))
        return event

    def generate(self, role, phase, messages, step, attempt):
        # model callback may return token IDs/logprobs for future on-policy loss.
        response = self.model(role, deepcopy(messages))
        if isinstance(response, str):
            response = {'content': response}
        if not isinstance(response.get('content'), str):
            raise ValueError('Model transport returned no string content')
        return response, dict(kind='generation', role=role, phase=phase,
                              step=step, attempt=attempt, messages=messages,
                              response=response)

    def predict(self, situation, candidate, baseline, attempt):
        prompt = render_prompt(dict(
            benchmark=situation.benchmark, step=situation.completed_steps,
            environment_context={'task': situation.task, 'current_observation': situation.observation},
            workspace_before=asdict(baseline), action=candidate.action))
        response, event = self.generate('world_model', 'prediction',
                                       [{'role': 'user', 'content': prompt}],
                                       situation.completed_steps, attempt)
        event['workspace_before'] = asdict(baseline)
        event['action'] = candidate.action
        event['shown_to_agent'] = attempt < self.max_revisions
        event['review_requested'] = attempt < self.max_revisions
        event['format_valid'] = False
        branch = None
        try:
            program, source, text, valid, recovery = recover_world_model(response['content'])
            event.update(format_valid=valid, prediction_source=source, recovery=recovery)
            report = self.executor(dict(program=program if program is not None else baseline.program,
                                        belief=deepcopy(baseline.belief),
                                        observation_before=situation.observation,
                                        action=candidate.action, prediction_source=source))
            event['execution'] = report
            if report.get('status') != 'passed':
                raise ValueError('World model execution failed: ' + report.get('error_type', report.get('status', 'unknown')))
            branch = Workspace(program if program is not None else baseline.program,
                               deepcopy(report['belief_after_update']))
            feedback = text if source == 'text' else report['feedback']
            if not isinstance(feedback, str) or not feedback.strip():
                raise ValueError('World model prediction was empty')
            event.update(prediction=feedback, workspace_after=asdict(branch))
        except ValueError as error:
            branch = None
            feedback = WM_UNAVAILABLE
            event['error'] = str(error)
            event['agent_feedback'] = feedback
            event['shown_to_agent'] = False
            self.emit(event)
            return feedback, branch
        self.emit(event)
        return feedback, branch

    def step(self, env: Environment):
        situation = env.situation()
        baseline = deepcopy(self.workspace)
        start = len(self.events)
        response, event = self.generate('agent', 'draft', situation.messages,
                                       situation.completed_steps, 0)
        candidate = env.parse_draft(response['content'])
        event.update(candidate=asdict(candidate), format_valid=candidate.format_valid)
        self.emit(event)
        branch = None
        selected_prediction = None
        for attempt in range(self.max_revisions + 1):  # draft plus bounded replacements
            # Terminal answers belong to the Agent, not the transition model.
            # They have no next environment observation to predict or revise.
            if candidate.usable and env.is_terminal(candidate):
                break
            if candidate.usable:
                feedback, branch = self.predict(situation, candidate, deepcopy(baseline), attempt)
                selected_prediction = self.events[-1]['event_id']
            else:
                feedback, branch = candidate.error or 'Invalid format.', None
                selected_prediction = None
                self.emit(dict(kind='direct_feedback', step=situation.completed_steps,
                               attempt=attempt, feedback=feedback))
            if attempt == self.max_revisions:
                break  # final WM response is never reviewed by the Agent
            messages = review_messages(situation, candidate, feedback, tagged=self.tagged)
            response, event = self.generate('agent', 'review', messages,
                                           situation.completed_steps, attempt)
            decision, replacement, valid = parse_review(
                response['content'], tagged=self.tagged, previous=candidate,
                check_action=env.check_action)
            event.update(decision=decision, format_valid=valid, candidate=asdict(replacement))
            self.emit(event)
            if decision == 'KEEP':
                break
            candidate = replacement
        # Nothing is committed before the real environment accepts the call.
        outcome = env.execute(candidate) if candidate.usable else env.reject(candidate)
        terminal = candidate.usable and env.is_terminal(candidate)
        if candidate.usable and branch is not None and not terminal:
            self.workspace = deepcopy(branch)
        transition = self.emit(dict(kind='transition', step=situation.completed_steps,
                                    executed=candidate.usable, terminal=terminal,
                                    candidate=asdict(candidate),
                                    outcome=outcome, workspace_before=asdict(baseline),
                                    workspace_after=asdict(self.workspace),
                                    selected_prediction_event_id=selected_prediction,
                                    generation_event_ids=[e['event_id'] for e in self.events[start:]
                                                          if e['kind'] == 'generation']))
        return transition


class AgentOnly(Simulation):
    """Evaluate a single draft per step with the same environment and parser."""

    def step(self, env: Environment):
        situation = env.situation()
        response, event = self.generate('agent', 'draft', situation.messages,
                                       situation.completed_steps, 0)
        candidate = env.parse_draft(response['content'])
        event.update(candidate=asdict(candidate), format_valid=candidate.format_valid)
        generation = self.emit(event)
        outcome = env.execute(candidate) if candidate.usable else env.reject(candidate)
        return self.emit(dict(kind='transition', step=situation.completed_steps,
                              executed=candidate.usable, candidate=asdict(candidate),
                              outcome=outcome, generation_event_ids=[generation['event_id']]))
