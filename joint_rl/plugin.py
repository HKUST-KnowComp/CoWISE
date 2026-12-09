"""Opt-in CoWISE adapters for the installed native VERL v1 runtime."""
from functools import wraps
from .penalties import apply_step_penalties, apply_unchanged_revise_penalty

_INSTALLED = False
LOSS_MODE = 'cowise_joint_rl'


def _scalar(values, *, device, dtype):
    import torch

    return torch.tensor(
        [value.item() if hasattr(value, 'item') else value for value in values],
        device=device,
        dtype=dtype,
    )


def _attach_full_batch_normalizers(data, engine, device_name):
    """Propagate full-batch role normalization into every PPO mini-batch."""
    if (
        'joint_agent_weight' not in data
        or 'joint_wm_weight' not in data
    ):
        return
    import torch
    from verl.utils import tensordict_utils as tu

    batch_size_per_dp = int(data.shape[0])
    dp_size = int(engine.get_data_parallel_size())
    mini_batch_size = tu.get(data, key='mini_batch_size', default=None)
    num_mini_batch = tu.get(data, key='num_mini_batch', default=None)
    if mini_batch_size is not None:
        mini_batch_size = int(mini_batch_size)
        if mini_batch_size <= 0 or mini_batch_size % dp_size:
            raise ValueError('Invalid global PPO mini-batch size')
        mini_batch_size_per_dp = mini_batch_size // dp_size
        if batch_size_per_dp % mini_batch_size_per_dp:
            raise ValueError('PPO batch is not divisible into mini-batches')
        num_mini_batch = batch_size_per_dp // mini_batch_size_per_dp
    elif num_mini_batch is not None:
        num_mini_batch = int(num_mini_batch)
        if num_mini_batch <= 0 or batch_size_per_dp % num_mini_batch:
            raise ValueError('Invalid number of PPO mini-batches')
    else:
        raise ValueError('Missing PPO mini-batch configuration')

    weights = data.select(
        'joint_agent_weight',
        'joint_wm_weight',
    ).to_padded_tensor()
    counts = torch.stack([
        weights['joint_agent_weight'].to(torch.float64).sum(),
        weights['joint_wm_weight'].to(torch.float64).sum(),
    ]).to(device=device_name)
    group = engine.get_data_parallel_group()
    if group is not None:
        torch.distributed.all_reduce(counts, group=group)
    rounded = counts.round()
    if not torch.allclose(counts, rounded, atol=1e-3, rtol=1e-6):
        raise ValueError(
            'Full PPO batch weights do not sum to integral role counts'
        )

    for role, count in zip(('agent', 'wm'), rounded.tolist()):
        tu.assign_non_tensor_data(
            data,
            f'joint_{role}_full_trajectories',
            float(count),
        )
        tu.assign_non_tensor_data(
            data,
            f'joint_{role}_trajectory_normalizer',
            float(count) / num_mini_batch,
        )
    tu.assign_non_tensor_data(
        data,
        'joint_ppo_minibatches',
        int(num_mini_batch),
    )


def verify_verl_runtime():
    """Ensure the pinned VERL runtime carries CoWISE's required patches."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.find_spec('verl')
    if spec is None or spec.origin is None:
        raise RuntimeError('verl is not installed; run: bash install.sh --training')
    verl_root = Path(spec.origin).parent
    checks = (
        ('experimental/agent_loop/agent_loop.py', '_verl_trajectory=trajectory'),
        ('utils/tensordict_utils.py', 'jagged_dim=ragged_idx'),
        ('workers/rollout/vllm_rollout/bucketed_weight_transfer.py', 'len(list_args) > 6'),
        ('workers/rollout/vllm_rollout/vllm_rollout.py', 'VERL_WEIGHT_SYNC_RUN_ID'),
    )
    missing = [
        rel
        for rel, marker in checks
        if not (verl_root / rel).is_file() or marker not in (verl_root / rel).read_text(errors='ignore')
    ]
    if missing:
        raise RuntimeError(
            'Installed verl is missing CoWISE runtime patches '
            f"({', '.join(missing)}). Re-run: bash install.sh --training"
        )


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    from benchmarks.config import ensure_cuda_driver_env

    ensure_cuda_driver_env()
    verify_verl_runtime()
    import torch
    import transfer_queue as tq
    from tensordict import TensorDict
    from verl.trainer.ppo.v1 import trainer_base
    from verl.workers import engine_workers
    from verl.workers.config.actor import ActorConfig
    from verl.workers.utils import losses
    from verl.workers.utils.padding import response_to_nested

    from .objective import apply_credit, trajectory_role_weights

    original_validate = ActorConfig.validate

    @wraps(original_validate)
    def validate(self, n_gpus, train_batch_size, model_config=None):
        if self.policy_loss.get('loss_mode', 'vanilla') == LOSS_MODE:
            train_batch_size *= int(self.rollout_n)
        return original_validate(self, n_gpus, train_batch_size, model_config)

    original_advantage = trainer_base.PPOTrainer._compute_advantage

    @wraps(original_advantage)
    def advantage(self, batch, metrics):
        result = original_advantage(self, batch, metrics)
        if self.config.actor_rollout_ref.actor.policy_loss.loss_mode != LOSS_MODE:
            return result
        if self.config.algorithm.adv_estimator != 'grpo':
            raise ValueError('CoWISE joint training supports GRPO only')
        names = [
            'advantages',
            'response_mask',
            'joint_role',
            'joint_task_credit',
            'joint_format_valid',
            'joint_local_failure',
            'joint_unchanged_revise',
            'joint_is_review',
            'joint_revise_target',
            'joint_environment_rejection',
            'joint_transition_id',
        ]
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=names,
        )
        nested = data['response_mask']
        padded = data.to_padded_tensor()
        mask = padded['response_mask'].bool()
        padding = [tag.get('is_padding', False) for tag in batch.tags]
        for index, is_padding in enumerate(padding):
            if is_padding:
                mask[index] = False
        roles = _scalar(data['joint_role'], device=mask.device, dtype=torch.long)
        credit = _scalar(
            data['joint_task_credit'],
            device=mask.device,
            dtype=torch.bool,
        )
        valid = _scalar(
            data['joint_format_valid'],
            device=mask.device,
            dtype=torch.bool,
        )
        failures = _scalar(
            data['joint_local_failure'],
            device=mask.device,
            dtype=torch.long,
        )
        advantages, agent_mask, wm_mask = apply_credit(
            padded['advantages'],
            mask,
            roles,
            credit,
            failures,
            self.config.joint_rl.wm_task_advantage_weight,
        )
        unchanged = _scalar(data['joint_unchanged_revise'], device=mask.device, dtype=torch.bool)
        advantages, penalized = apply_unchanged_revise_penalty(
            advantages, mask, roles, failures, unchanged,
            self.config.joint_rl.unchanged_revise_penalty,
        )
        metrics['joint_rl/unchanged_revise_count'] = int((unchanged & mask.any(-1)).sum())
        metrics['joint_rl/unchanged_revise_penalized'] = int(penalized.sum())
        reviews = _scalar(data['joint_is_review'], device=mask.device, dtype=torch.bool) & mask.any(-1)
        metrics['joint_rl/review_generations'] = int(reviews.sum())
        metrics['joint_rl/unchanged_revise_rate'] = float((unchanged & reviews).sum()) / max(1, int(reviews.sum()))
        revise_targets = _scalar(
            data['joint_revise_target'],
            device=mask.device,
            dtype=torch.bool,
        )
        environment_rejections = _scalar(
            data['joint_environment_rejection'],
            device=mask.device,
            dtype=torch.bool,
        )
        advantages, revise_penalized, rejection_penalized = apply_step_penalties(
            advantages,
            mask,
            failures,
            revise_targets,
            environment_rejections,
            self.config.joint_rl.revise_penalty,
            self.config.joint_rl.environment_rejection_penalty,
        )
        metrics['joint_rl/revise_target_count'] = int(
            (revise_targets & mask.any(-1)).sum()
        )
        metrics['joint_rl/revise_penalized'] = int(revise_penalized.sum())
        metrics['joint_rl/environment_rejected_generations'] = int(
            (environment_rejections & mask.any(-1)).sum()
        )
        metrics['joint_rl/environment_rejection_penalized'] = int(
            rejection_penalized.sum()
        )
        transition_ids = _scalar(
            data['joint_transition_id'],
            device=mask.device,
            dtype=torch.long,
        )
        rejected_step_keys = set()
        for index, rejected in enumerate(environment_rejections.tolist()):
            if not rejected or padding[index]:
                continue
            fields = str(batch.keys[index]).rsplit('_', 2)
            if len(fields) != 3:
                raise ValueError('Unexpected native trajectory key')
            rejected_step_keys.add(
                (fields[0], fields[1], int(transition_ids[index]))
            )
        metrics['joint_rl/environment_rejected_steps'] = len(
            rejected_step_keys
        )
        agent_weight, wm_weight, agent_units, wm_units = trajectory_role_weights(
            mask,
            roles,
            [str(key) for key in batch.keys],
            padding,
        )
        fields = {
            key: response_to_nested(value, nested)
            for key, value in dict(
                advantages=advantages,
                returns=advantages,
                joint_agent_mask=agent_mask,
                joint_wm_mask=wm_mask,
                joint_agent_weight=agent_weight,
                joint_wm_weight=wm_weight,
            ).items()
        }
        for role, role_mask, units in (
            ('agent', agent_mask, agent_units),
            ('world_model', wm_mask, wm_units),
        ):
            rows = role_mask.any(-1)
            metrics[f'joint_rl/{role}_generations'] = int(rows.sum())
            metrics[f'joint_rl/{role}_format_invalid'] = int((rows & ~valid).sum())
            metrics[f'joint_rl/{role}_trajectories'] = units
        metrics['joint_rl/final_unreviewed_wm'] = int(
            (wm_mask.any(-1) & ~credit).sum()
        )
        metrics['joint_rl/wm_task_advantage_weight'] = float(
            self.config.joint_rl.wm_task_advantage_weight
        )
        for category, name in (
            (1, 'format_failures'),
            (2, 'agent_action_failures'),
            (3, 'wm_execution_failures'),
        ):
            metrics[f'joint_rl/{name}'] = int(
                ((agent_mask | wm_mask).any(-1) & (failures == category)).sum()
            )
        return tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=TensorDict(fields, batch_size=len(batch)),
        )

    original_train_mini_batch = (
        engine_workers.TrainingWorker.train_mini_batch
    )

    @wraps(original_train_mini_batch)
    def train_mini_batch(self, data):
        _attach_full_batch_normalizers(
            data,
            self.engine,
            self.device_name,
        )
        return original_train_mini_batch(self, data)

    original_loss = losses.ppo_loss

    @wraps(original_loss)
    def ppo_loss(config, model_output, data, dp_group=None):
        if config.policy_loss.get('loss_mode', 'vanilla') != LOSS_MODE:
            return original_loss(config, model_output, data, dp_group)
        return joint_ppo_loss(config, model_output, data)

    trainer_base.PPOTrainer._compute_advantage = advantage
    ActorConfig.validate = validate
    engine_workers.TrainingWorker.train_mini_batch = train_mini_batch
    losses.ppo_loss = engine_workers.ppo_loss = ppo_loss
    _INSTALLED = True


def joint_ppo_loss(config, model_output, data):
    """Agent + WM trajectory-balanced PPO, entropy, and KL objectives."""
    import torch

    from verl.trainer.ppo.core_algos import agg_loss, get_policy_loss_fn, kl_penalty
    from verl.utils import tensordict_utils as tu
    from verl.utils.metric import AggregationType, Metric
    from verl.workers.utils.padding import no_padding_2_padding

    if config.loss_agg_mode != 'token-mean':
        raise ValueError('CoWISE joint training requires trajectory-balanced role means')
    if 'rollout_is_weights' in data:
        raise ValueError('Rollout importance correction is not enabled in CoWISE')
    log_prob = no_padding_2_padding(model_output['log_probs'], data)
    entropy = model_output.get('entropy')
    if entropy is not None:
        entropy = no_padding_2_padding(entropy, data)
    fields = [
        'response_mask',
        'old_log_probs',
        'advantages',
        'joint_agent_weight',
        'joint_wm_weight',
    ]
    if config.use_kl_loss:
        fields.append('ref_log_prob')
    padded = data.select(*fields).to_padded_tensor()
    loss = log_prob.sum() * 0
    metrics = {}
    previous = dict(config.global_batch_info)
    try:
        for role in ('agent', 'wm'):
            normalizer = tu.get_non_tensor_data(
                data,
                f'joint_{role}_trajectory_normalizer',
                None,
            )
            if normalizer is None:
                raise ValueError(
                    'Missing full-batch trajectory normalization: '
                    'CoWISE train hook is not installed'
                )
            weight = (
                padded['response_mask'].to(torch.float32)
                * padded[f'joint_{role}_weight'].to(torch.float32)
            )
            prefix = f'joint_rl/{role}'
            zero = log_prob.sum() * 0
            metrics[f'{prefix}_pg_loss'] = Metric(
                value=zero,
                aggregation=AggregationType.SUM,
            )
            for key in (
                'actor/pg_clipfrac',
                'actor/ppo_kl',
                'actor/pg_clipfrac_lower',
            ):
                metrics[f'{prefix}/{key}'] = Metric(
                    value=0.0,
                    aggregation=AggregationType.SUM,
                )
            if entropy is not None and config.entropy_coeff:
                metrics[f'{prefix}_entropy'] = Metric(
                    value=zero,
                    aggregation=AggregationType.SUM,
                )
            if config.use_kl_loss:
                metrics[f'{prefix}_kl'] = Metric(
                    value=zero,
                    aggregation=AggregationType.SUM,
                )
            if normalizer == 0:
                if weight.any():
                    raise ValueError(
                        'Nonempty role has zero trajectory normalizer'
                    )
                continue
            config.global_batch_info.update(
                dp_size=data['dp_size'],
                batch_num_tokens=float(normalizer),
                global_batch_size=data['global_batch_size'],
                loss_scale_factor=config.loss_scale_factor,
            )
            pg, diagnostics = get_policy_loss_fn('vanilla')(
                old_log_prob=padded['old_log_probs'],
                log_prob=log_prob,
                advantages=padded['advantages'],
                response_mask=weight,
                loss_agg_mode='token-mean',
                config=config,
                rollout_is_weights=None,
            )
            total = pg
            metrics[f'{prefix}_pg_loss'] = Metric(
                value=pg,
                aggregation=AggregationType.SUM,
            )
            if entropy is not None and config.entropy_coeff:
                ent = agg_loss(
                    entropy,
                    weight,
                    'token-mean',
                    **config.global_batch_info,
                )
                total = total - config.entropy_coeff * ent
                metrics[f'{prefix}_entropy'] = Metric(
                    value=ent,
                    aggregation=AggregationType.SUM,
                )
            if config.use_kl_loss:
                kld = kl_penalty(
                    log_prob,
                    padded['ref_log_prob'],
                    config.kl_loss_type,
                )
                kl = agg_loss(
                    kld,
                    weight,
                    'token-mean',
                    **config.global_batch_info,
                )
                total = total + config.kl_loss_coef * kl
                metrics[f'{prefix}_kl'] = Metric(
                    value=kl,
                    aggregation=AggregationType.SUM,
                )
            local_units = float(weight.sum().item())
            if local_units:
                scale = (
                    local_units
                    * float(data['dp_size'])
                    / float(normalizer)
                )
                metrics.update(Metric.from_dict(
                    {
                        f'{prefix}/{key}': value * scale
                        for key, value in diagnostics.items()
                    },
                    aggregation=AggregationType.SUM,
                ))
            loss = loss + total
    finally:
        config.global_batch_info.clear()
        config.global_batch_info.update(previous)
    metrics['actor/pg_loss'] = Metric(
        value=loss,
        aggregation=AggregationType.SUM,
    )
    return loss, metrics
