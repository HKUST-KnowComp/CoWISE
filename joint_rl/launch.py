"""Launch CoWISE joint reinforcement learning on explicit task manifests."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlparse
from uuid import uuid4


def environment_interpreter(path):
    return Path(path).expanduser().absolute()


def check_environment(python, rollout, jobs, output):
    """Exercise the real CPU sidecar before Ray or model startup."""
    from copy import deepcopy

    from .environment import EnvironmentProcess

    config = deepcopy(rollout)
    config['environment']['output_root'] = str(output / 'environment_preflight')
    timeout = 180
    if rollout.get('benchmark') == 'hotpotqa':
        from benchmarks.hotpotqa.environment import hotpotqa_rpc_timeout

        timeout = hotpotqa_rpc_timeout(rollout['environment'])
    env = EnvironmentProcess(
        str(python),
        output / 'environment_preflight.log',
        timeout=timeout,
    )
    results = []
    try:
        for job in jobs:
            env.reset(config, job)
            situation = env.situation()
            if not situation.task or not situation.messages:
                raise ValueError('Environment preflight returned an empty task/prompt')
            results.append(dict(
                split=job['split'],
                task=situation.task,
                status='passed',
            ))
            env.close()
    finally:
        env.shutdown()
    (output / 'environment_preflight.json').write_text(
        json.dumps(results, indent=2)
    )


def validate_rollout(rollout, jobs):
    """Validate HotpotQA locally; retain the frozen evaluation validator elsewhere."""
    if rollout.get('benchmark') != 'hotpotqa':
        from evaluation.episode import validate

        return validate(rollout, jobs)
    if rollout.get('model_family') not in ('qwen2.5', 'qwen3.5'):
        raise ValueError('Unsupported model family')
    if rollout.get('wm_failure_policy', 'error_feedback') != 'error_feedback':
        raise ValueError('Supported WM failure policy is error_feedback')
    rollout['wm_failure_policy'] = 'error_feedback'
    revisions = rollout.get('max_revisions', 3)
    if type(revisions) is not int or revisions < 0:
        raise ValueError('max_revisions must be a nonnegative integer')
    rollout['max_revisions'] = revisions
    if not isinstance(jobs, list) or not jobs:
        raise ValueError('An explicit nonempty episode list is required')
    for role in ('agent', 'world_model'):
        model = rollout.get(role, {})
        for key in (
            'model', 'temperature', 'max_tokens', 'max_input_tokens',
            'tokenizer_path',
        ):
            if key not in model:
                raise ValueError(role + ' is missing ' + key)
        for key in ('max_tokens', 'max_input_tokens'):
            if type(model[key]) is not int or model[key] <= 0:
                raise ValueError(role + ' ' + key + ' must be a positive integer')
        temperature = model['temperature']
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature < 0
        ):
            raise ValueError(role + ' temperature must be finite and nonnegative')
        for key in ('model', 'tokenizer_path'):
            if not isinstance(model[key], str) or not model[key].strip():
                raise ValueError(role + ' ' + key + ' must be a nonempty string')
    environment = rollout.get('environment', {})
    for key in (
        'parser_mode', 'max_steps', 'history_length', 'max_input_tokens',
        'tokenizer_path', 'retrieval_url', 'retrieval_topk',
        'retrieval_timeout',
    ):
        if key not in environment:
            raise ValueError('HotpotQA environment is missing ' + key)
    if environment['parser_mode'] not in ('default', 'robust'):
        raise ValueError('HotpotQA parser_mode must be default or robust')
    for key in ('max_steps', 'max_input_tokens', 'retrieval_topk'):
        if type(environment[key]) is not int or environment[key] <= 0:
            raise ValueError('HotpotQA ' + key + ' must be a positive integer')
    if (
        type(environment['history_length']) is not int
        or environment['history_length'] < 0
    ):
        raise ValueError('HotpotQA history_length must be a nonnegative integer')
    timeout = environment['retrieval_timeout']
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError('HotpotQA retrieval_timeout must be positive')
    parsed_url = urlparse(environment['retrieval_url'])
    if parsed_url.scheme not in ('http', 'https') or not parsed_url.netloc:
        raise ValueError('HotpotQA retrieval_url must be HTTP(S)')
    if (
        not isinstance(environment['tokenizer_path'], str)
        or not environment['tokenizer_path'].strip()
    ):
        raise ValueError('HotpotQA tokenizer_path must be a nonempty string')
    return rollout


def validate_jobs(jobs, benchmark, training):
    if not isinstance(jobs, list) or not jobs:
        raise ValueError('An explicit nonempty task manifest is required')
    identities = set()
    game_paths = set()
    hotpotqa_ids = set()
    for job in jobs:
        split = job.get('split')
        if benchmark == 'hotpotqa':
            bad_split = split != 'train' if training else split not in (
                'validation', 'dev', 'test',
            )
        else:
            bad_split = (
                split != 'train'
                if training
                else split not in ('dev', 'test', 'valid_seen', 'valid_unseen')
            )
        if bad_split:
            raise ValueError('Task manifest has an incorrect train/validation split')
        if benchmark == 'alfworld':
            identity = str(Path(job['game_file']).resolve())
            paths = job.get('game_file_schedule', [identity])
            if not isinstance(paths, list) or not paths:
                raise ValueError('Empty ALFWorld game schedule')
            for path in paths:
                path = str(Path(path).resolve())
                if (
                    training and 'train' not in Path(path).parts
                ) or (
                    not training and split not in Path(path).parts
                ):
                    raise ValueError(
                        'ALFWorld game does not belong to the named split'
                    )
                game_paths.add(path)
            if 'game_file_schedule' in job:
                if (
                    paths[0] != job['game_file']
                    or type(job.get('stream_id')) is not int
                ):
                    raise ValueError('Invalid ALFWorld stream manifest')
                identity = ('stream', job['stream_id'])
        elif benchmark == 'scienceworld':
            identity = (split, str(job['task_id']))
            if type(job.get('max_steps')) is not int or job['max_steps'] <= 0:
                raise ValueError(
                    'ScienceWorld requires the official per-task budget'
                )
            if 'task_schedule' in job:
                schedule = job['task_schedule']
                if not training or not isinstance(schedule, list) or not schedule:
                    raise ValueError('Invalid ScienceWorld training schedule')
                for task in schedule:
                    if (
                        set(task) != {'task_id', 'max_steps'}
                        or type(task['max_steps']) is not int
                        or task['max_steps'] <= 0
                    ):
                        raise ValueError('Invalid scheduled ScienceWorld task')
                if (
                    schedule[0]
                    != {key: job[key] for key in ('task_id', 'max_steps')}
                    or type(job.get('stream_id')) is not int
                ):
                    raise ValueError('Invalid ScienceWorld stream manifest')
                identity = (split, 'stream', job['stream_id'])
        elif benchmark == 'hotpotqa':
            schedule = job.get('task_schedule')
            tasks = schedule if schedule is not None else [job]
            if schedule is not None:
                if not training or not isinstance(schedule, list) or not schedule:
                    raise ValueError('Invalid HotpotQA training schedule')
                if type(job.get('stream_id')) is not int or job['stream_id'] < 0:
                    raise ValueError('HotpotQA schedule requires a nonnegative stream id')
                first = {key: job.get(key) for key in ('id', 'question', 'answer')}
                if schedule[0] != first:
                    raise ValueError('HotpotQA stream head differs from its first task')
                identity = (split, 'stream', job['stream_id'])
            else:
                identity = (split, job.get('id'))
            for task in tasks:
                identifier = task.get('id')
                question = task.get('question')
                answer = task.get('answer')
                if (
                    not isinstance(identifier, str)
                    or not re.fullmatch(r'[A-Za-z0-9_-]+', identifier)
                    or not isinstance(question, str)
                    or not question.strip()
                    or not isinstance(answer, str)
                    or not answer.strip()
                ):
                    raise ValueError('Invalid HotpotQA task record')
                if identifier in hotpotqa_ids:
                    raise ValueError('Duplicate HotpotQA task in manifest')
                hotpotqa_ids.add(identifier)
        else:
            identity = job.get(
                'goal_id',
                (job.get('worker_seed'), job.get('reset_seed')),
            )
            if identity == (None, None):
                raise ValueError('WebShop requires an explicit goal or reset seed')
            if (
                'goal_id' in job
                and (type(job['goal_id']) is not int or job['goal_id'] < 0)
            ):
                raise ValueError('Invalid WebShop goal id')
            if training and 'goal_id' in job and job['goal_id'] < 1500:
                raise ValueError(
                    'WebShop Human first 1500 goals are held-out, not training data'
                )
        if identity in identities:
            raise ValueError('Duplicate task in manifest')
        identities.add(identity)
    if benchmark == 'alfworld':
        return game_paths
    if benchmark == 'hotpotqa':
        return hotpotqa_ids
    return identities


def validate_hotpotqa_schedule_contract(jobs, base_overrides):
    """Match explicit task streams to the native optimizer batch and step count."""
    values = {
        value.lstrip('+').split('=', 1)[0]: value.split('=', 1)[1]
        for value in base_overrides
    }
    required = ('data.train_batch_size', 'trainer.total_training_steps')
    if any(key not in values for key in required):
        raise ValueError(
            'HotpotQA task streams require explicit train batch size and step count'
        )
    batch = int(values['data.train_batch_size'])
    steps = int(values['trainer.total_training_steps'])
    if len(jobs) != batch:
        raise ValueError(
            'HotpotQA stream count must equal data.train_batch_size'
        )
    for index, job in enumerate(jobs):
        schedule = job.get('task_schedule')
        if not isinstance(schedule, list) or len(schedule) != steps:
            raise ValueError(
                f'HotpotQA stream {index} must contain exactly {steps} tasks'
            )


def build_overrides(
    base,
    rollout,
    checkpoint,
    output,
    config_path,
    environment_python,
    gpus,
    experiment_name,
    wandb_project,
    *,
    wm_advantage_weight=0.25,
    revise_penalty=0.02,
    unchanged_revise_penalty=0.1,
    rejection_penalty=0.1,
    use_wandb=False,
    ray_temp_dir='/tmp/cowise-ray',
    weight_sync_run_id=None,
):
    from benchmarks.config import cuda_driver_directory
    from .penalties import validate_penalty

    if (
        isinstance(wm_advantage_weight, bool)
        or not isinstance(wm_advantage_weight, (int, float))
        or not math.isfinite(wm_advantage_weight)
        or not 0.0 < wm_advantage_weight <= 1.0
    ):
        raise ValueError('wm_advantage_weight must be a finite number in (0, 1]')
    wm_advantage_weight = float(wm_advantage_weight)
    revise_penalty = validate_penalty(revise_penalty, 'revise penalty')
    unchanged_revise_penalty = validate_penalty(
        unchanged_revise_penalty, 'unchanged-revise penalty'
    )
    rejection_penalty = validate_penalty(
        rejection_penalty, 'environment-rejection penalty'
    )
    if not isinstance(base, list) or any(
        not isinstance(value, str) or '=' not in value for value in base
    ):
        raise ValueError(
            'base-overrides must be a JSON list of explicit Hydra key=value arguments'
        )
    values = {
        value.lstrip('+').split('=', 1)[0]: value.split('=', 1)[1]
        for value in base
    }
    required = (
        'data.train_batch_size',
        'actor_rollout_ref.rollout.n',
        'actor_rollout_ref.actor.optim.lr',
        'trainer.total_training_steps',
        'actor_rollout_ref.rollout.agent.num_workers',
    )
    if any(key not in values for key in required):
        raise ValueError(
            'Baseline must explicitly specify batch, n, lr, steps and rollout workers'
        )
    if int(values['actor_rollout_ref.rollout.n']) < 2:
        raise ValueError('GRPO requires at least two rollouts per task')
    if values.get('algorithm.use_kl_in_reward', 'false').lower() == 'true':
        raise ValueError('KL-in-reward is disabled; use actor KL loss instead')
    if any(
        key.startswith('algorithm.rollout_correction')
        and value not in ('null', 'None')
        for key, value in values.items()
    ):
        raise ValueError(
            'Rollout importance correction is not enabled in CoWISE'
        )
    num_gpus = len(gpus)
    mini_batch_str = values.get('actor_rollout_ref.actor.ppo_mini_batch_size')
    if mini_batch_str is not None:
        mini_batch = int(mini_batch_str)
        if mini_batch % num_gpus != 0:
            raise ValueError(
                f'ppo_mini_batch_size ({mini_batch}) must be divisible by GPU count ({num_gpus})'
            )
    project = Path(__file__).resolve().parents[1]
    roles = [rollout[role] for role in ('agent', 'world_model')]
    prompt_length = max(role['max_input_tokens'] for role in roles)
    response_length = max(role['max_tokens'] for role in roles)
    replacements = {
        'algorithm.adv_estimator': 'grpo',
        'algorithm.use_kl_in_reward': False,
        'algorithm.norm_adv_by_std_in_grpo': True,
        'actor_rollout_ref.model.path': str(checkpoint),
        'actor_rollout_ref.model.external_lib': 'joint_rl.worker_plugin',
        'actor_rollout_ref.actor.policy_loss.loss_mode': 'cowise_joint_rl',
        'actor_rollout_ref.actor.loss_agg_mode': 'token-mean',
        'actor_rollout_ref.actor.strategy': 'fsdp2',
        'actor_rollout_ref.actor.fsdp_config.fsdp_size': num_gpus,
        'actor_rollout_ref.actor.checkpoint.save_contents': ['model', 'optimizer', 'extra', 'hf_model'],
        'actor_rollout_ref.actor.checkpoint.load_contents': ['model', 'optimizer', 'extra'],
        'actor_rollout_ref.rollout.agent.default_agent_loop': 'cowise_joint_rl',
        'actor_rollout_ref.rollout.agent.agent_loop_config_path': str(
            project / 'joint_rl/agent_loop.yaml'
        ),
        'actor_rollout_ref.rollout.calculate_log_probs': True,
        'actor_rollout_ref.rollout.max_model_len': prompt_length + response_length,
        'data.max_prompt_length': prompt_length,
        'data.max_response_length': response_length,
        'data.apply_chat_template_kwargs.enable_thinking': False,
        'data.return_raw_chat': True,
        'data.truncation': 'error',
        'data.train_files': str(output / 'data/train.parquet'),
        'data.val_files': str(output / 'data/validation.parquet'),
        'trainer.use_v1': True,
        'trainer.v1.trainer_mode': 'sync',
        'trainer.nnodes': 1,
        'trainer.n_gpus_per_node': num_gpus,
        'trainer.default_local_dir': str(output / 'checkpoints'),
        'trainer.resume_mode': 'disable',
        'trainer.logger': ['console', 'wandb'] if use_wandb else ['console'],
        'trainer.project_name': wandb_project,
        'trainer.experiment_name': experiment_name,
        'hydra.run.dir': str(output / 'hydra'),
        'ray_kwargs.ray_init.address': 'local',
        'ray_kwargs.ray_init.num_cpus': min(64, os.cpu_count() or 16),
        'ray_kwargs.ray_init._temp_dir': str(ray_temp_dir),
        'joint_rl.rollout_config': str(config_path),
        'joint_rl.environment_python': str(environment_python),
        'joint_rl.trace_root': str(output / 'rollouts'),
        'joint_rl.unchanged_revise_penalty': unchanged_revise_penalty,
        'joint_rl.revise_penalty': revise_penalty,
        'joint_rl.environment_rejection_penalty': rejection_penalty,
        'joint_rl.wm_task_advantage_weight': wm_advantage_weight,
    }
    dynamic_bsz = values.get('actor_rollout_ref.actor.use_dynamic_bsz', 'false').lower() == 'true'
    micro_str = values.get('actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu')
    if not dynamic_bsz and mini_batch_str is not None and micro_str is not None:
        per_gpu_mini = int(mini_batch_str) // num_gpus
        micro = int(micro_str)
        if micro > per_gpu_mini or per_gpu_mini % micro != 0:
            replacements['actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu'] = math.gcd(
                per_gpu_mini, micro
            )
    if weight_sync_run_id:
        replacements['ray_kwargs.ray_init.runtime_env.env_vars.VERL_WEIGHT_SYNC_RUN_ID'] = str(
            weight_sync_run_id
        )
    driver_dir = os.environ.get('TRITON_LIBCUDA_PATH') or cuda_driver_directory()
    if driver_dir:
        replacements['ray_kwargs.ray_init.runtime_env.env_vars.TRITON_LIBCUDA_PATH'] = driver_dir
    kept = [
        value
        for value in base
        if value.lstrip('+').split('=', 1)[0] not in replacements
    ]

    def literal(value):
        return json.dumps(value) if isinstance(value, (str, bool, list)) else str(value)

    return kept + [
        f'++{key}={literal(value)}'
        for key, value in replacements.items()
    ]


def prepare_data(directory, train, validation, benchmark):
    import pyarrow as pa
    import pyarrow.parquet as pq

    directory.mkdir(parents=True)
    for split, jobs in [('train', train), ('validation', validation)]:
        rows = [
            dict(
                data_source=benchmark,
                prompt=[dict(role='user', content='')],
                answer='',
                ability='agent',
                extra_info=dict(joint_job=json.dumps(job)),
            )
            for job in jobs
        ]
        pq.write_table(
            pa.Table.from_pylist(rows),
            directory / f'{split}.parquet',
        )


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    for name in (
        'base-overrides',
        'rollout-config',
        'train-manifest',
        'validation-manifest',
        'checkpoint',
        'output',
        'environment-python',
    ):
        parser.add_argument(f'--{name}', required=True, type=Path)
    parser.add_argument('--gpus', required=True)
    parser.add_argument('--experiment-name', required=True)
    parser.add_argument('--wandb-project', required=True)
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wm-advantage-weight', type=float, default=0.25)
    parser.add_argument('--revise-penalty', type=float, default=0.02)
    parser.add_argument('--unchanged-revise-penalty', type=float, default=0.1)
    parser.add_argument('--rejection-penalty', type=float, default=0.1)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if args.check_only and args.execute:
        parser.error('check-only and execute are mutually exclusive')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', args.experiment_name):
        raise ValueError('Experiment name must be a stable W&B-safe identifier')
    if not args.wandb_project.strip():
        raise ValueError('W&B project cannot be empty')
    gpus = args.gpus.split(',')
    if (
        not gpus
        or len(set(gpus)) != len(gpus)
        or not all(gpu.isdigit() for gpu in gpus)
    ):
        raise ValueError('Specify distinct physical GPU indices')
    rollout = json.loads(args.rollout_config.read_text())
    train = json.loads(args.train_manifest.read_text())
    validation = json.loads(args.validation_manifest.read_text())
    validate_rollout(rollout, train + validation)
    training_ids = validate_jobs(train, rollout['benchmark'], True)
    validation_ids = validate_jobs(validation, rollout['benchmark'], False)
    if training_ids & validation_ids:
        raise ValueError('Train/validation overlap')
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(
            'Refusing to reuse/overwrite an existing training directory'
        )
    if (
        not (args.checkpoint / 'config.json').is_file()
        or not args.environment_python.is_file()
    ):
        raise ValueError('Checkpoint or environment interpreter is unavailable')
    model_config = json.loads((args.checkpoint / 'config.json').read_text())
    context_limit = model_config.get(
        'text_config',
        model_config,
    ).get('max_position_embeddings')
    requested_length = max(
        rollout[role]['max_input_tokens']
        for role in ('agent', 'world_model')
    ) + max(
        rollout[role]['max_tokens']
        for role in ('agent', 'world_model')
    )
    if context_limit is not None and requested_length > context_limit:
        raise ValueError(
            f'Configured input/output budget {requested_length} '
            f'exceeds checkpoint context limit {context_limit}'
        )
    for role in ('agent', 'world_model'):
        rollout[role]['tokenizer_path'] = str(args.checkpoint.resolve())
    rollout['environment']['tokenizer_path'] = str(args.checkpoint.resolve())
    base_overrides = json.loads(args.base_overrides.read_text())
    if rollout['benchmark'] == 'hotpotqa':
        validate_hotpotqa_schedule_contract(train, base_overrides)
    weight_sync_run_id = uuid4().hex[:12]
    ray_temp_dir = tempfile.mkdtemp(
        prefix='cowise-ray-',
        dir='/tmp' if Path('/tmp').is_dir() else None,
    )
    try:
        overrides = build_overrides(
            base_overrides,
            rollout,
            args.checkpoint.resolve(),
            output,
            output / 'rollout_config.json',
            environment_interpreter(args.environment_python),
            gpus,
            args.experiment_name,
            args.wandb_project,
            wm_advantage_weight=args.wm_advantage_weight,
            revise_penalty=args.revise_penalty,
            unchanged_revise_penalty=args.unchanged_revise_penalty,
            rejection_penalty=args.rejection_penalty,
            use_wandb=args.wandb,
            ray_temp_dir=ray_temp_dir,
            weight_sync_run_id=weight_sync_run_id,
        )
        output.mkdir(parents=True)
        (output / 'rollout_config.json').write_text(json.dumps(rollout, indent=2))
        prepare_data(output / 'data', train, validation, rollout['benchmark'])
        command = [sys.executable, '-m', 'joint_rl.entry'] + overrides
        (output / 'command.json').write_text(json.dumps(command, indent=2))
        plan = dict(
            status='prepared',
            objective_version='joint_rl',
            benchmark=rollout['benchmark'],
            model_family=rollout['model_family'],
            checkpoint=str(args.checkpoint.resolve()),
            train_tasks=len(train),
            validation_tasks=len(validation),
            role_loss_weights=[1, 1],
            task_reward='adapter_provided_terminal_reward',
            wm_task_advantage_weight=args.wm_advantage_weight,
            local_failure_advantage=-1.0,
            unchanged_revise_penalty=args.unchanged_revise_penalty,
            revise_penalty=args.revise_penalty,
            environment_rejection_penalty=args.rejection_penalty,
            role_normalization='mean_of_trajectory_token_means',
            experiment_name=args.experiment_name,
            wandb_project=args.wandb_project,
            wandb_enabled=args.wandb,
            training_started=False,
        )
        (output / 'plan.json').write_text(json.dumps(plan, indent=2))
        project = Path(__file__).resolve().parents[1]
        existing_pythonpath = os.environ.get('PYTHONPATH')
        pythonpath = (
            f'{project}{os.pathsep}{existing_pythonpath}'
            if existing_pythonpath
            else str(project)
        )
        from benchmarks.config import ensure_cuda_driver_env

        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=args.gpus,
            PYTHONPATH=pythonpath,
            VERL_WEIGHT_SYNC_RUN_ID=weight_sync_run_id,
        )
        ensure_cuda_driver_env(env)
        env.pop('RAY_ADDRESS', None)
        if args.check_only or args.execute:
            try:
                if rollout['benchmark'] == 'hotpotqa':
                    from benchmarks.hotpotqa.retriever import check_hotpotqa_retriever

                    check_hotpotqa_retriever(rollout)
                check_environment(
                    environment_interpreter(args.environment_python),
                    rollout,
                    [train[0], validation[0]],
                    output,
                )
            except Exception as error:
                plan.update(status='preflight_failed', error=str(error))
                (output / 'plan.json').write_text(json.dumps(plan, indent=2))
                raise
            with (output / 'resolved_config.yaml').open('w') as stream:
                subprocess.run(
                    command + ['--cfg', 'job'],
                    env=env,
                    cwd=project,
                    check=True,
                    stdout=stream,
                )
        if not args.execute:
            print(json.dumps(plan))
            return
        plan.update(status='running', training_started=True)
        (output / 'plan.json').write_text(json.dumps(plan, indent=2))
        with (output / 'train.log').open('x') as log:
            result = subprocess.run(
                command,
                env=env,
                cwd=project,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        plan.update(
            status='finished' if result.returncode == 0 else 'failed',
            exit_code=result.returncode,
        )
        (output / 'plan.json').write_text(json.dumps(plan, indent=2))
        if result.returncode:
            raise SystemExit(result.returncode)
    finally:
        shutil.rmtree(ray_temp_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
