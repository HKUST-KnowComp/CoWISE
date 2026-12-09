"""Native VERL CoWISE rollout: shared policy, separate on-policy response rows."""
import asyncio
import atexit
import json
import os
from pathlib import Path
from threading import Event
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput

from rollout.sandbox import execute, preflight
from .contract import training_rows
from .environment import EnvironmentProcess
from .simulation import Simulation
from .task_schedule import resolve_job

_WORKERS = {}


def role_sampling_params(base, settings, *, validating):
    """Apply role limits during training without overriding VERL val kwargs."""
    result = dict(base, max_tokens=settings['max_tokens'])
    if not validating:
        result['temperature'] = settings['temperature']
    return result


def _cleanup():
    for state in _WORKERS.values():
        if state['env'] is not None:
            state['env'].shutdown()


atexit.register(_cleanup)


class JointOutput(AgentLoopOutput):
    def as_dict(self):
        result = super().as_dict()
        result.update(self.extra_fields)
        result.update(self.extra_fields.get('reward_extra_info', {}))
        return result


class JointAgentLoop(AgentLoopBase):
    async def run(self, sampling_params, **kwargs):
        cfg = self.config.joint_rl
        config = json.loads(Path(cfg.rollout_config).read_text())
        extra = kwargs.get('extra_info', {}) or {}
        job = json.loads(extra['joint_job'])
        trajectory = kwargs.get('_verl_trajectory', {}) or {}
        validating = bool(trajectory.get('validate', False))
        job = resolve_job(
            job,
            step=int(trajectory.get('step', 0 if validating else 1)),
            validating=validating,
        )
        if not validating and job.get('split') != 'train':
            raise ValueError('Refusing non-training task during optimization')
        if validating and job.get('split') == 'train':
            raise ValueError('Validation must use a separate explicit split')
        identifier = uuid4().hex
        directory = (
            Path(cfg.trace_root)
            / ('validation' if validating else 'train')
            / identifier
        )
        directory.mkdir(parents=True, exist_ok=False)
        (directory / 'job.json').write_text(json.dumps(job, indent=2))
        key = (
            str(cfg.rollout_config),
            str(cfg.environment_python),
            str(cfg.trace_root),
        )
        if key not in _WORKERS:
            preflight()
            _WORKERS[key] = dict(lock=asyncio.Lock(), env=None)
        state = _WORKERS[key]
        async with state['lock']:
            if state['env'] is None:
                timeout = 180
                if config['benchmark'] == 'hotpotqa':
                    from benchmarks.hotpotqa.environment import hotpotqa_rpc_timeout

                    timeout = hotpotqa_rpc_timeout(config['environment'])
                worker_log = Path(cfg.trace_root) / f'environment_worker_{os.getpid()}.log'
                worker_log.parent.mkdir(parents=True, exist_ok=True)
                state['env'] = EnvironmentProcess(
                    str(cfg.environment_python),
                    worker_log,
                    timeout=timeout,
                )
            env = state['env']
            config['environment']['output_root'] = str(directory)
            config['environment']['tokenizer_path'] = self.tokenizer.name_or_path
            records = []
            event_loop = asyncio.get_running_loop()
            cancelled = Event()

            async def generate(role, messages):
                settings = config[role]
                prompt = await self.ct_build_initial_tokens(messages)
                if len(prompt) > settings['max_input_tokens']:
                    raise ValueError(
                        f'{role} prompt exceeds configured token budget; no silent truncation'
                    )
                generated = await self.server_manager.generate(
                    request_id=uuid4().hex,
                    prompt_ids=prompt,
                    sampling_params=role_sampling_params(
                        sampling_params,
                        settings,
                        validating=validating,
                    ),
                )
                tokens = list(generated.token_ids)
                if not tokens or len(tokens) > settings['max_tokens']:
                    raise ValueError('Empty or over-budget generated response')
                version = dict(generated.extra_fields)
                for name in ('min_global_steps', 'max_global_steps'):
                    if version.get(name) is None:
                        version[name] = version.get('global_steps')
                    if type(version[name]) is not int or version[name] < 0:
                        raise ValueError(
                            f'Inference server did not return a valid {name}'
                        )
                records.append(dict(
                    prompt_ids=list(prompt),
                    response_ids=tokens,
                    response_mask=[1] * len(tokens),
                    extra_fields=version,
                    response_logprobs=(
                        list(generated.log_probs)
                        if generated.log_probs is not None
                        else None
                    ),
                ))
                return dict(
                    content=self.tokenizer.decode(
                        tokens,
                        skip_special_tokens=True,
                    ),
                    training_record_index=len(records) - 1,
                )

            def model(role, messages):
                if cancelled.is_set():
                    raise RuntimeError('Rollout cancelled')
                future = asyncio.run_coroutine_threadsafe(
                    generate(role, messages),
                    event_loop,
                )
                try:
                    return future.result(timeout=600)
                except BaseException:
                    future.cancel()
                    raise

            def rollout():
                failure = None
                with (directory / 'events.jsonl').open('x') as stream:
                    def sink(event):
                        stream.write(json.dumps(event, allow_nan=False) + '\n')
                        stream.flush()

                    sim = Simulation(
                        model=model,
                        executor=execute,
                        tagged=config['model_family'] == 'qwen2.5',
                        wm_failure_policy=config['wm_failure_policy'],
                        event_sink=sink,
                        max_revisions=config['max_revisions'],
                    )
                    try:
                        env.reset(config, job)
                        limit = (
                            job['max_steps']
                            if config['benchmark'] == 'scienceworld'
                            else config['environment']['max_steps']
                        )
                        for _ in range(limit):
                            if cancelled.is_set():
                                raise RuntimeError('Rollout cancelled')
                            sim.step(env)
                            if env.done:
                                break
                        rows, reward = training_rows(sim.events, records)
                        summary = dict(
                            status='finished',
                            task_reward=reward,
                            generations=len(rows),
                            agent_steps=env.completed_steps,
                            real_environment_steps=getattr(
                                env,
                                'real_environment_steps',
                                env.completed_steps,
                            ),
                            outcome=sim.events[-1]['outcome'],
                        )
                        (directory / 'summary.json').write_text(
                            json.dumps(summary, indent=2)
                        )
                        return rows, reward, summary
                    except BaseException as error:
                        failure = dict(
                            status='error',
                            error_type=type(error).__name__,
                            error=str(error),
                            generations=len(records),
                            agent_steps=env.completed_steps,
                            real_environment_steps=getattr(
                                env,
                                'real_environment_steps',
                                env.completed_steps,
                            ),
                        )
                        (directory / 'summary.json').write_text(
                            json.dumps(failure, indent=2)
                        )
                        raise
                    finally:
                        try:
                            env.close()
                        except Exception as error:
                            cleanup = failure or dict(
                                status='error',
                                error_type=type(error).__name__,
                            )
                            cleanup['cleanup_error'] = str(error)
                            (directory / 'summary.json').write_text(
                                json.dumps(cleanup, indent=2)
                            )
                            if failure is None:
                                raise

            task = asyncio.create_task(asyncio.to_thread(rollout))
            try:
                rows, reward, summary = await asyncio.shield(task)
            except BaseException:
                cancelled.set()
                try:
                    await asyncio.shield(task)
                except BaseException:
                    pass
                await asyncio.to_thread(env.shutdown)
                state['env'] = None
                raise
            outputs = [
                JointOutput(
                    **row,
                    num_turns=2,
                    metrics={},
                    reward_score=0.0,
                )
                for row in rows
            ]
            outputs[-1].reward_score = reward
            outputs[-1].extra_fields['reward_extra_info'] = dict(
                episode_reward=reward,
                success_rate=float(summary['outcome'].get('success', False)),
                episode_length=summary['agent_steps'],
                real_environment_steps=summary['real_environment_steps'],
            )
            if config['benchmark'] == 'hotpotqa':
                outputs[-1].extra_fields['reward_extra_info'].update(
                    hotpotqa_em=float(summary['outcome'].get('em', 0.0)),
                    hotpotqa_f1=float(summary['outcome'].get('f1', 0.0)),
                )
            return outputs
