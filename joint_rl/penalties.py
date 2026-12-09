"""CoWISE step-level penalties for revision behavior and environment rejections."""
import math


_EXPLICIT_REJECTIONS = {
    'alfworld': {'Nothing happens.'},
    'webshop': {'Invalid action!', 'Invalid action.'},
    'scienceworld': {'No known action matches that input.'},
    'hotpotqa': set(),
}

_AUTHORITATIVE_PRECHECK_REJECTIONS = {
    'alfworld': {
        'Invalid action: choose an admissible action.',
    },
    'webshop': {
        'Invalid action format: expected search[query] or click[target].',
        'Invalid action: click target is not available on this page.',
    },
    'scienceworld': set(),
    'hotpotqa': set(),
}


def validate_penalty(value, name='unchanged-revise penalty'):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'Specify a finite positive {name}')
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f'Specify a finite positive {name}')
    return float(value)


def unchanged_revise(event):
    if (event.get('role') != 'agent' or event.get('phase') != 'review'
            or event.get('decision') != 'REVISE'):
        return False
    before = event.get('previous_action')
    after = (event.get('candidate') or {}).get('action')
    return bool(isinstance(before, str) and isinstance(after, str)
                and before.strip() and before.strip() == after.strip())


def apply_unchanged_revise_penalty(advantages, response_mask, roles,
                                    local_failure, unchanged, coefficient):
    """Subtract from this review's advantage without stacking onto hard failures."""
    import torch

    coefficient = validate_penalty(coefficient, 'unchanged-revise penalty')
    if any(x.ndim != 1 or x.shape[0] != advantages.shape[0]
           for x in (roles, local_failure, unchanged)):
        raise ValueError('Unchanged-revise metadata does not align with rows')
    if advantages.shape != response_mask.shape:
        raise ValueError('Unchanged-revise response mask does not align')
    flagged = unchanged.bool()
    if torch.any(flagged & (roles != 0)):
        raise ValueError('Only Agent reviews may be unchanged REVISE events')
    applied = flagged & (local_failure == 0) & response_mask.bool().any(-1)
    deduction = applied[:, None].to(advantages.dtype) * coefficient
    return advantages - deduction * response_mask.to(advantages.dtype), applied


def environment_rejected(benchmark, outcome):
    """Recognize only an explicit real-environment rejection."""
    if benchmark not in _EXPLICIT_REJECTIONS:
        raise ValueError('Unknown benchmark for environment rejection')
    if not isinstance(outcome, dict):
        raise ValueError('Environment outcome must be a dictionary')
    explicit = outcome.get('action_rejected')
    if explicit is not None:
        if type(explicit) is not bool:
            raise ValueError('action_rejected must be boolean when provided')
        return explicit
    observation = outcome.get('observation')
    if not isinstance(observation, str):
        return False
    normalized = ' '.join(observation.split())
    return normalized in {
        ' '.join(value.split())
        for value in _EXPLICIT_REJECTIONS[benchmark]
    }


def precheck_rejected(benchmark, action, error):
    """Recognize a parsed action rejected by an authoritative action check."""
    if benchmark not in _AUTHORITATIVE_PRECHECK_REJECTIONS:
        raise ValueError('Unknown benchmark for action precheck rejection')
    if not isinstance(action, str) or not action.strip():
        return False
    if not isinstance(error, str):
        return False
    normalized = ' '.join(error.split())
    return normalized in {
        ' '.join(value.split())
        for value in _AUTHORITATIVE_PRECHECK_REJECTIONS[benchmark]
    }


def apply_step_penalties(
    advantages,
    response_mask,
    local_failure,
    revise_target,
    environment_rejection,
    revise_coefficient,
    rejection_coefficient,
):
    """Apply soft CoWISE penalties without stacking onto hard local failures."""
    revise_coefficient = validate_penalty(revise_coefficient, 'revise penalty')
    rejection_coefficient = validate_penalty(
        rejection_coefficient,
        'environment-rejection penalty',
    )
    rows = advantages.shape[0]
    for values in (local_failure, revise_target, environment_rejection):
        if values.ndim != 1 or values.shape[0] != rows:
            raise ValueError('CoWISE step-penalty metadata does not align with rows')
    if advantages.shape != response_mask.shape:
        raise ValueError('CoWISE response mask does not align with advantages')
    active = response_mask.bool().any(-1)
    eligible = (local_failure == 0) & active
    revised = revise_target.bool() & eligible
    rejected = environment_rejection.bool() & eligible
    deduction = (
        revised[:, None].to(advantages.dtype) * revise_coefficient
        + rejected[:, None].to(advantages.dtype) * rejection_coefficient
    )
    return (
        advantages - deduction * response_mask.to(advantages.dtype),
        revised,
        rejected,
    )
