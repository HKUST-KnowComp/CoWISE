"""Pure CoWISE objective kernels; independently testable on CPU."""
from .contract import (
    FAILURE_ACTION,
    FAILURE_FORMAT,
    FAILURE_NONE,
    FAILURE_WM_EXECUTION,
    LOCAL_FAILURE_ADVANTAGE,
)


def apply_credit(
    task_advantages,
    response_mask,
    roles,
    task_credit,
    local_failure,
    wm_task_advantage_weight=1.0,
):
    """Apply role-specific task credit and then hard local-failure gating.

    Only valid World-Model task credit is scaled.  Local format/action/code
    failures retain the fixed hard-failure advantage.
    """
    import torch

    if not torch.all((roles == 0) | (roles == 1)):
        raise ValueError('Unknown joint-training role')
    if not torch.isfinite(task_advantages).all():
        raise ValueError('Nonfinite GRPO advantages')
    if (
        isinstance(wm_task_advantage_weight, bool)
        or not isinstance(wm_task_advantage_weight, (int, float))
        or not 0 < wm_task_advantage_weight <= 1
    ):
        raise ValueError('WM task-advantage weight must be in (0, 1]')
    allowed = (
        (local_failure == FAILURE_NONE)
        | (local_failure == FAILURE_FORMAT)
        | (local_failure == FAILURE_ACTION)
        | (local_failure == FAILURE_WM_EXECUTION)
    )
    if not torch.all(allowed):
        raise ValueError('Unknown local failure category')
    mask = response_mask.bool()
    role_weight = torch.where(
        roles[:, None] == 1,
        torch.full_like(task_advantages, float(wm_task_advantage_weight)),
        torch.ones_like(task_advantages),
    )
    credit = torch.where(
        task_credit[:, None],
        task_advantages * role_weight,
        torch.zeros_like(task_advantages),
    )
    failed = local_failure[:, None] != FAILURE_NONE
    advantages = torch.where(
        failed,
        torch.full_like(task_advantages, LOCAL_FAILURE_ADVANTAGE),
        credit,
    )
    return (
        advantages * mask,
        mask & (roles[:, None] == 0),
        mask & (roles[:, None] == 1),
    )


def trajectory_role_weights(response_mask, roles, batch_keys, padding=None):
    """Give each trajectory one unit of weight per role that it contains.

    Tokens within a trajectory/role share that unit uniformly. Synthetic
    padding is excluded and has a dedicated UID in native VERL, but is also
    masked explicitly here.
    """
    import torch

    rows = response_mask.shape[0]
    if len(batch_keys) != rows or roles.shape[0] != rows:
        raise ValueError('Trajectory key/row count mismatch')
    if padding is None:
        padding = [False] * rows
    if len(padding) != rows:
        raise ValueError('Padding metadata count mismatch')
    mask = response_mask.bool().clone()
    for index, is_padding in enumerate(padding):
        if is_padding:
            mask[index] = False

    groups = {}
    for row, key in enumerate(batch_keys):
        if padding[row]:
            continue
        fields = key.rsplit('_', 2)
        if len(fields) != 3:
            raise ValueError(f'Unexpected native trajectory key: {key}')
        try:
            int(fields[1])
            int(fields[2])
        except ValueError as error:
            raise ValueError(f'Unexpected native trajectory key: {key}') from error
        trajectory = (fields[0], fields[1])
        groups.setdefault(trajectory, []).append(row)

    weights = [
        torch.zeros_like(response_mask, dtype=torch.float32),
        torch.zeros_like(response_mask, dtype=torch.float32),
    ]
    units = [0, 0]
    for row_indices in groups.values():
        for role in (0, 1):
            role_rows = [row for row in row_indices if int(roles[row]) == role]
            count = sum(int(mask[row].sum()) for row in role_rows)
            if count == 0:
                continue
            units[role] += 1
            value = 1.0 / count
            for row in role_rows:
                weights[role][row] = mask[row].to(torch.float32) * value
    return weights[0], weights[1], units[0], units[1]
