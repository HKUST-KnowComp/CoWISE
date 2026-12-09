"""Joint RL rollout controller extending the shared rollout primitives."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import re

from rollout.controller import (
    Candidate,
    Environment,
    Simulation as BaseSimulation,
    Situation,
    WM_UNAVAILABLE,
    Workspace,
    parse_world_model,
    recover_world_model,
    review_messages,
)
from .penalties import environment_rejected, precheck_rejected

__all__ = [
    'Candidate',
    'Environment',
    'Simulation',
    'Situation',
    'WM_UNAVAILABLE',
    'Workspace',
    'parse_review',
    'parse_world_model',
    'recover_world_model',
    'review_messages',
]


def parse_review(raw, *, tagged, previous, check_action):
    """Score envelopes strictly while recovering one unambiguous intent.

    Recovery never turns an invalid envelope into a format-valid sample. A
    unique KEEP with harmless surrounding prose preserves the previous
    candidate; a unique REVISE/action pair preserves its replacement.
    """
    keep = r'\s*<decision>KEEP</decision>\s*' if tagged else r'\s*Decision:\s*KEEP\s*'
    revise = (
        r'\s*<decision>REVISE</decision>\s*<action>([^<>\r\n]+)</action>\s*'
        if tagged
        else r'\s*Decision:\s*REVISE\s*\n\s*Action:\s*([^\r\n]+)\s*'
    )
    if re.fullmatch(keep, raw):
        return 'KEEP', previous, True
    match = re.fullmatch(revise, raw)
    if match:
        action = match[1].strip()
        return 'REVISE', Candidate(raw, action, True, check_action(action)), True

    if tagged:
        decisions = re.findall(r'<decision>\s*(KEEP|REVISE)\s*</decision>', raw)
        actions = re.findall(r'<action>([^<>\r\n]+)</action>', raw)
    else:
        decisions = re.findall(r'(?im)^\s*Decision:\s*(KEEP|REVISE)\s*$', raw)
        actions = re.findall(r'(?m)^\s*Action:\s*([^\r\n]+)', raw)
    actions = [action.strip() for action in actions]
    if decisions == ['KEEP'] and not actions:
        return 'KEEP', previous, False
    if decisions == ['REVISE'] and len(actions) == 1:
        action = actions[0]
        return 'REVISE', Candidate(raw, action, False, check_action(action)), False
    if not decisions and len(actions) == 1:
        action = actions[0]
        return 'INVALID', Candidate(raw, action, False, check_action(action)), False
    return 'INVALID', Candidate(raw, None, False, 'Invalid format.'), False


class Simulation(BaseSimulation):
    """Joint RL rollout recording candidate rejection and penalty metadata."""

    def step(self, env: Environment):
        situation = env.situation()
        baseline = deepcopy(self.workspace)
        start = len(self.events)
        response, event = self.generate(
            'agent',
            'draft',
            situation.messages,
            situation.completed_steps,
            0,
        )
        candidate = env.parse_draft(response['content'])
        event.update(candidate=asdict(candidate), format_valid=candidate.format_valid)
        candidate_event_id = self.emit(event)['event_id']
        branch = None
        selected_prediction = None
        for attempt in range(self.max_revisions + 1):
            if candidate.usable and env.is_terminal(candidate):
                branch = None
                selected_prediction = None
                break
            if candidate.usable:
                feedback, branch = self.predict(
                    situation,
                    candidate,
                    deepcopy(baseline),
                    attempt,
                )
                selected_prediction = self.events[-1]['event_id']
            else:
                feedback, branch = candidate.error or 'Invalid format.', None
                selected_prediction = None
                self.emit(dict(
                    kind='direct_feedback',
                    step=situation.completed_steps,
                    attempt=attempt,
                    feedback=feedback,
                ))
            if attempt == self.max_revisions:
                break
            messages = review_messages(
                situation,
                candidate,
                feedback,
                tagged=self.tagged,
            )
            response, event = self.generate(
                'agent',
                'review',
                messages,
                situation.completed_steps,
                attempt,
            )
            decision, replacement, valid = parse_review(
                response['content'],
                tagged=self.tagged,
                previous=candidate,
                check_action=env.check_action,
            )
            event.update(
                decision=decision,
                previous_action=candidate.action,
                rejected_candidate_event_id=(
                    candidate_event_id if decision == 'REVISE' else None
                ),
                format_valid=valid,
                candidate=asdict(replacement),
            )
            review_event = self.emit(event)
            if decision == 'KEEP':
                candidate = replacement
                break
            candidate = replacement
            candidate_event_id = review_event['event_id']
        outcome = env.execute(candidate) if candidate.usable else env.reject(candidate)
        terminal = candidate.usable and env.is_terminal(candidate)
        if candidate.usable and branch is not None and not terminal:
            self.workspace = deepcopy(branch)
        return self.emit(dict(
            kind='transition',
            step=situation.completed_steps,
            executed=candidate.usable,
            terminal=terminal,
            candidate=asdict(candidate),
            outcome=outcome,
            action_rejected=bool(
                precheck_rejected(
                    situation.benchmark,
                    candidate.action,
                    candidate.error,
                )
                or (
                    candidate.usable
                    and environment_rejected(situation.benchmark, outcome)
                )
            ),
            selected_action_event_id=candidate_event_id,
            workspace_before=asdict(baseline),
            workspace_after=asdict(self.workspace),
            selected_prediction_event_id=selected_prediction,
            generation_event_ids=[
                event['event_id']
                for event in self.events[start:]
                if event['kind'] == 'generation'
            ],
        ))
