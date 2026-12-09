"""Persistent CPU-only environment sidecar for the CoWISE runtime."""
import contextlib
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys


class _ScienceWorldTrainingEnvironment:
    """ScienceWorld binary-success training reward adapter."""

    def __init__(self, environment):
        self.environment = environment

    def __getattr__(self, name):
        return getattr(self.environment, name)

    @staticmethod
    def _training_outcome(outcome):
        success = outcome.get('success')
        if type(success) is not bool:
            raise ValueError('ScienceWorld task success must be boolean')
        return dict(outcome, reward=float(success))

    def execute(self, candidate):
        return self._training_outcome(self.environment.execute(candidate))

    def reject(self, candidate):
        return self._training_outcome(self.environment.reject(candidate))


def create_training_environment(benchmark, job, config, family, *, retriever=None):
    if benchmark in ('alfworld', 'webshop'):
        from rollout.environments import create_environment
        return create_environment(benchmark, job, config, family)
    if benchmark == 'scienceworld':
        from rollout.environments import create_environment
        return _ScienceWorldTrainingEnvironment(create_environment('scienceworld', job, config, family))
    if benchmark == 'hotpotqa':
        from benchmarks.hotpotqa.environment import create_hotpotqa_environment
        return create_hotpotqa_environment(job, config, family, retriever=retriever)
    raise ValueError('Unknown CoWISE training environment: ' + benchmark)


def main():
    from benchmarks.hotpotqa.environment import create_hotpotqa_retriever
    from joint_rl.simulation import Candidate

    env = None
    hotpot_retriever = None
    hotpot_retriever_settings = None
    channel = sys.stdout
    try:
        for line in sys.stdin:
            try:
                request = json.loads(line)
                method = request['method']
                with contextlib.redirect_stdout(sys.stderr):
                    if method == 'reset':
                        if env is not None:
                            env.close()
                            env = None
                        cfg, job = request['config'], request['job']
                        if cfg['benchmark'] == 'scienceworld':
                            settings = cfg['environment']
                            eto = str(Path(settings['eto']).resolve())
                            if eto not in sys.path:
                                sys.path.insert(0, eto)
                            os.chdir(eto)
                        if cfg['benchmark'] == 'hotpotqa':
                            settings = cfg['environment']
                            retriever_settings = (
                                settings['retrieval_url'],
                                int(settings['retrieval_topk']),
                                float(settings['retrieval_timeout']),
                            )
                            if hotpot_retriever is None:
                                hotpot_retriever = create_hotpotqa_retriever(
                                    settings
                                )
                                hotpot_retriever_settings = retriever_settings
                            elif retriever_settings != hotpot_retriever_settings:
                                raise ValueError(
                                    'A persistent HotpotQA worker cannot change '
                                    'retriever settings between resets'
                                )
                        env = create_training_environment(
                            cfg['benchmark'],
                            job,
                            cfg['environment'],
                            cfg['model_family'],
                            retriever=hotpot_retriever,
                        )
                        if (
                            'task' in job
                            and env.situation().task.strip() != job['task'].strip()
                        ):
                            raise ValueError('Task text differs from explicit manifest')
                        result = dict(
                            completed_steps=env.completed_steps,
                            done=env.done,
                        )
                    elif method == 'close':
                        if env is not None:
                            env.close()
                            env = None
                        result = None
                    elif method == 'shutdown':
                        break
                    else:
                        if env is None:
                            raise RuntimeError('Environment has not been reset')
                        arg = request.get('arg')
                        if method == 'situation':
                            result = asdict(env.situation())
                        elif method == 'parse_draft':
                            result = asdict(env.parse_draft(arg))
                        elif method == 'check_action':
                            result = env.check_action(arg)
                        elif method == 'is_terminal':
                            result = env.is_terminal(Candidate(**arg))
                        elif method in ('execute', 'reject'):
                            candidate = Candidate(**arg)
                            if cfg['benchmark'] == 'hotpotqa':
                                outcome = getattr(env, method)(
                                    candidate,
                                    agent_step=request.get('agent_step'),
                                )
                            else:
                                outcome = getattr(env, method)(candidate)
                            result = dict(
                                outcome=outcome,
                                done=env.done,
                                completed_steps=env.completed_steps,
                            )
                        else:
                            raise ValueError('Unknown environment method')
                reply = dict(ok=True, result=result)
            except Exception as error:
                reply = dict(
                    ok=False,
                    error_type=type(error).__name__,
                    error=str(error),
                )
            channel.write(json.dumps(reply, allow_nan=False) + '\n')
            channel.flush()
    finally:
        if env is not None:
            with contextlib.redirect_stdout(sys.stderr):
                env.close()
        if hotpot_retriever is not None:
            with contextlib.redirect_stdout(sys.stderr):
                hotpot_retriever.close()


if __name__ == '__main__':
    main()
