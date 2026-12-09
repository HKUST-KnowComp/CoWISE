"""CoWISE training metadata derived from the same simulation events as evaluation."""
import math
from .penalties import unchanged_revise

ROLES = ('agent', 'world_model')
LOCAL_FAILURE_ADVANTAGE = -1.0
FAILURE_NONE = 0
FAILURE_FORMAT = 1
FAILURE_ACTION = 2
FAILURE_WM_EXECUTION = 3


def generation_metadata(
    event,
    *,
    revise_target=False,
    environment_rejection=False,
    transition_id=None,
):
    if event.get('kind') != 'generation' or event.get('role') not in ROLES:
        raise ValueError('Expected an Agent or WM generation')
    role = event['role']
    if type(event.get('format_valid')) is not bool:
        raise ValueError('Missing strict format validity')
    if not event['format_valid']:
        failure = FAILURE_FORMAT
    elif role == 'agent':
        candidate = event.get('candidate')
        if not isinstance(candidate, dict):
            raise ValueError('Agent generation is missing its parsed candidate')
        failure = FAILURE_NONE if candidate.get('action') and not candidate.get('error') else FAILURE_ACTION
    else:
        failure = FAILURE_WM_EXECUTION if event.get('error') else FAILURE_NONE
    # The final WM prediction at attempt == max_revisions is never reviewed by
    # the Agent. A valid, successfully executed prediction therefore has no
    # task credit; a local format/execution failure still receives the fixed
    # negative failure signal.
    reviewed = event.get('review_requested', event['attempt'] < 3)
    task_credit = not (role == 'world_model' and not reviewed)
    return dict(
        joint_role=ROLES.index(role),
        joint_unchanged_revise=unchanged_revise(event),
        joint_revise_target=bool(revise_target),
        joint_environment_rejection=bool(environment_rejection),
        joint_is_review=bool(role == 'agent' and event.get('phase') == 'review'),
        joint_task_credit=task_credit,
        joint_format_valid=event['format_valid'],
        joint_local_failure=failure,
        joint_transition_id=(
            event['step'] if transition_id is None else transition_id
        ),
        joint_attempt=event['attempt'],
        joint_phase=event['phase'],
        joint_execution_failed=bool(role == 'world_model' and event.get('error')),
    )


def final_task_reward(events):
    """Read the final real reward supplied by the training environment adapter.

    The adapter owns reward semantics and scale; shared training must not
    reconstruct reward from success, task score, or the benchmark name.
    """
    for event in reversed(events):
        if event.get('kind') == 'transition' and event['executed']:
            value = event['outcome']['reward']
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError('Environment task reward must be finite numeric data')
            return float(value)
    return 0.0


def validate_token_record(record):
    prompt, response, mask = (record[k] for k in ('prompt_ids', 'response_ids', 'response_mask'))
    if not prompt or not response or len(response) != len(mask):
        raise ValueError('Empty or misaligned on-policy token record')
    if any(type(t) is not int or t < 0 for t in prompt + response):
        raise ValueError('Invalid token IDs')
    if any(m != 1 for m in mask):
        raise ValueError('All and only generated response tokens must be trainable')
    probs = record.get('response_logprobs')
    if probs is None or len(probs) != len(response) or any(not math.isfinite(p) for p in probs):
        raise ValueError('Exact finite rollout logprobs are required; do not re-tokenize text')


def training_rows(events, token_records):
    """One CoWISE row per generation, including invalid and rejected proposals."""
    generations = [event for event in events if event['kind'] == 'generation']
    if len(generations) != len(token_records) or not generations:
        raise ValueError('Missing or duplicated generation token records')
    generation_ids = {event['event_id'] for event in generations}
    revise_targets = {
        event['rejected_candidate_event_id']
        for event in events
        if event.get('kind') == 'generation'
        and event.get('role') == 'agent'
        and event.get('phase') == 'review'
        and event.get('decision') == 'REVISE'
    }
    if None in revise_targets or not revise_targets <= generation_ids:
        raise ValueError('REVISE does not identify its rejected candidate')
    generation_transitions = {}
    rejected_generations = set()
    for event in events:
        if event.get('kind') != 'transition':
            continue
        if type(event.get('action_rejected')) is not bool:
            raise ValueError('Transition is missing explicit rejection status')
        transition_id = event.get('event_id')
        member_ids = event.get('generation_event_ids')
        if type(transition_id) is not int or not isinstance(member_ids, list):
            raise ValueError('Transition is missing exact generation membership')
        for event_id in member_ids:
            if event_id not in generation_ids or event_id in generation_transitions:
                raise ValueError('Generation has invalid transition membership')
            generation_transitions[event_id] = transition_id
        if event['action_rejected']:
            rejected_generations.update(member_ids)
    if set(generation_transitions) != generation_ids:
        raise ValueError('Every generation must belong to exactly one transition')
    result = []
    for index, (event, record) in enumerate(zip(generations, token_records)):
        if event['response']['training_record_index'] != index:
            raise ValueError('Generation/token record ordering mismatch')
        validate_token_record(record)
        result.append(dict(
            record,
            extra_fields=dict(
                record.get('extra_fields', {}),
                **generation_metadata(
                    event,
                    revise_target=event['event_id'] in revise_targets,
                    environment_rejection=(
                        event['event_id'] in rejected_generations
                    ),
                    transition_id=generation_transitions[event['event_id']],
                ),
                step_id=index,
            ),
        ))
    return result, final_task_reward(events)
