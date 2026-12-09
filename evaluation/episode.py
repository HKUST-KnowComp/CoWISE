"""Prepare/run explicit evaluation episodes with the joint simulation controller.

Models must already be served; ports are explicit. No training, server launch,
dataset sampling, or consistency reward is performed by this entry point.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys

from rollout.controller import AgentOnly, Simulation


def model_config(settings, port, config_type=None):
    """Use the formal HTTP client's typed configuration, not a raw dict."""
    if config_type is None:
        from rollout.model_client import ModelConfig
        config_type = ModelConfig
    settings = deepcopy(settings)
    settings.pop('tokenizer_path', None)
    settings.pop('max_input_tokens', None)
    settings['api_url'] = f'http://127.0.0.1:{port}/v1/chat/completions'
    settings['chat_template_kwargs'] = dict(settings.get('chat_template_kwargs') or {}, enable_thinking=False)
    return config_type(**settings)


def validate(config, jobs):
    if config['benchmark'] not in ('alfworld', 'webshop', 'scienceworld', 'hotpotqa'):
        raise ValueError('Unsupported benchmark')
    if config['model_family'] not in ('qwen2.5', 'qwen3.5'):
        raise ValueError('Unsupported model family')
    if config.get('mode', 'joint') not in ('joint', 'agent-only'):
        raise ValueError('Choose joint or agent-only evaluation')
    if config.get('wm_failure_policy', 'error_feedback') != 'error_feedback':
        raise ValueError('Supported WM failure policy is error_feedback')
    config['wm_failure_policy'] = 'error_feedback'
    limit = config.get('max_revisions', 3)
    if type(limit) is not int or limit < 0:
        raise ValueError('max_revisions must be a nonnegative integer')
    config['max_revisions'] = limit
    if not isinstance(jobs, list) or not jobs:
        raise ValueError('An explicit nonempty episode list is required')
    for role in ('agent', 'world_model'):
        model = config[role]
        for key in ('model', 'temperature', 'max_tokens', 'max_input_tokens', 'tokenizer_path'):
            if key not in model:
                raise ValueError(role + ' is missing ' + key)
        if model['max_tokens'] <= 0 or model['max_input_tokens'] <= 0:
            raise ValueError('Token budgets must be positive')
    if 'parser_mode' not in config['environment']:
        raise ValueError('Set environment.parser_mode explicitly')
    if config['benchmark'] == 'hotpotqa':
        environment = config['environment']
        for key in ('max_steps', 'history_length', 'retrieval_url',
                    'retrieval_topk', 'retrieval_timeout'):
            if key not in environment:
                raise ValueError('HotpotQA environment is missing ' + key)
        if (type(environment['history_length']) is not int or environment['history_length'] < 0
                or type(environment['retrieval_topk']) is not int or environment['retrieval_topk'] <= 0
                or not isinstance(environment['retrieval_timeout'], (int, float))
                or environment['retrieval_timeout'] <= 0):
            raise ValueError('Invalid HotpotQA retrieval/history settings')
    for job in jobs:
        limit = job.get('max_steps') if config['benchmark'] == 'scienceworld' else config['environment']['max_steps']
        if type(limit) is not int or limit <= 0:
            raise ValueError('Every episode requires its original positive step limit')
        if config['benchmark'] == 'hotpotqa':
            for key in ('id', 'question', 'answer'):
                if not isinstance(job.get(key), str) or not job[key].strip():
                    raise ValueError('Every scored HotpotQA episode requires a nonempty ' + key)
    return config


def indexed_jobs(jobs, part_count=1, part_index=0):
    if part_count < 1 or not 0 <= part_index < part_count:
        raise ValueError('Invalid episode shard')
    # Original indices, hence request seeds, never depend on concurrency.
    return [(i, job) for i, job in enumerate(jobs) if i % part_count == part_index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--agent-port', type=int, required=True)
    parser.add_argument('--wm-port', type=int, required=True)
    parser.add_argument('--limit', type=int, help='Run only the first N explicitly listed episodes')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--part-count', type=int, default=1)
    parser.add_argument('--part-index', type=int, default=0)
    parser.add_argument('--continue-on-error', action='store_true')
    parser.add_argument('--skip-indices', type=Path, help='Completed original episode indices from batch resume')
    args = parser.parse_args()
    if not all(1 <= port <= 65535 for port in (args.agent_port, args.wm_port)):
        parser.error('Ports must be between 1 and 65535')
    config = json.loads(args.config.read_text())
    jobs = json.loads(args.episodes.read_text())
    if args.limit is not None:
        if args.limit <= 0:
            parser.error('--limit must be positive')
        jobs = jobs[:args.limit]
    validate(config, jobs)
    selected = indexed_jobs(jobs, args.part_count, args.part_index)
    if args.skip_indices:
        skipped = json.loads(args.skip_indices.read_text())
        if not isinstance(skipped, list) or any(type(i) is not int or not 0 <= i < len(jobs) for i in skipped):
            raise ValueError('Invalid completed episode indices')
        selected = [(i, job) for i, job in selected if i not in set(skipped)]
    if not args.execute:
        print(json.dumps({'status': 'prepared_only', 'episodes': len(selected),
                          'benchmark': config['benchmark'], 'agent_port': args.agent_port,
                          'wm_port': args.wm_port, 'model_calls': 0}))
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # No secrets or inherited endpoint defaults are persisted.
    plan = {'benchmark': config['benchmark'], 'model_family': config['model_family'],
            'episodes': [job for _, job in selected], 'episode_indices': [i for i, _ in selected],
            'max_revisions': config['max_revisions'], 'wm_failure_policy': config['wm_failure_policy'],
            'agent_port': args.agent_port, 'wm_port': args.wm_port,
            'source_config': str(args.config.resolve()), 'training_started': False}
    (output / 'plan.json').write_text(json.dumps(plan, indent=2))
    if not selected:
        (output / 'summary.json').write_text('[]\n')
        return
    from rollout.sandbox import execute, preflight
    simulator = Simulation if config.get('mode', 'joint') == 'joint' else AgentOnly
    if simulator is Simulation:
        preflight()
    from rollout.tokenizer import load_tokenizer
    from rollout.context import make_hf_token_counter
    from rollout.environments import create_environment
    from rollout.model_client import call_model
    role_models, counters = {}, {}
    for role, port in [('agent', args.agent_port), ('world_model', args.wm_port)]:
        settings = deepcopy(config[role])
        tokenizer = load_tokenizer(settings.pop('tokenizer_path'))
        counters[role] = (make_hf_token_counter(tokenizer), settings.pop('max_input_tokens'))
        role_models[role] = model_config(settings, port)
    if config['benchmark'] == 'scienceworld':
        eto = Path(config['environment']['eto']).resolve()
        if str(eto) not in sys.path:
            sys.path.insert(0, str(eto))
        os.chdir(eto)
    summaries = []
    for index, job in selected:
        directory = output / f'episode_{index:05d}'
        directory.mkdir()
        env_config = deepcopy(config['environment'])
        env_config['output_root'] = str(directory)
        calls = 0

        def model(role, messages):
            nonlocal calls
            count, budget = counters[role]
            tokens = count(messages, None)
            if tokens > budget:
                raise ValueError(f'{role} prompt needs {tokens} tokens, configured budget is {budget}; no silent truncation')
            response = call_model(role_models[role], messages, int(config['seed']) + index * 100000 + calls,
                                  require_logprobs=False)
            calls += 1
            return response

        env = None
        with (directory / 'events.jsonl').open('x') as stream:
            def record(event):
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
            sim = simulator(model=model, executor=execute, tagged=config['model_family'] == 'qwen2.5',
                             wm_failure_policy=config['wm_failure_policy'], event_sink=record,
                             max_revisions=config['max_revisions'])
            try:
                env = create_environment(config['benchmark'], job, env_config, config['model_family'])
                expected_task = job.get('task', job.get('question'))
                if expected_task is not None and env.situation().task.strip() != str(expected_task).strip():
                    raise ValueError('Environment task differs from the explicit fixed evaluation task')
                limit = job['max_steps'] if config['benchmark'] == 'scienceworld' else env_config['max_steps']
                last = {}
                for _ in range(limit):
                    last = sim.step(env)
                    if env.done:
                        break
                summary = {'status': 'finished', 'job': job, 'outer_slots': sum(e['kind'] == 'transition' for e in sim.events),
                           'real_environment_steps': env.completed_steps, 'model_calls': calls,
                           'outcome': last.get('outcome'), 'workspace': vars(sim.workspace),
                           'format_counts': {role: {'total': sum(e.get('role') == role for e in sim.events),
                                                   'invalid': sum(e.get('role') == role and not e.get('format_valid', True) for e in sim.events)}
                                             for role in ('agent', 'world_model')}}
            except Exception as error:
                summary = {'status': 'error', 'job': job, 'model_calls': calls,
                           'error_type': type(error).__name__, 'error': str(error),
                           'real_environment_steps': getattr(env, 'completed_steps', 0),
                           'outcome': next((e['outcome'] for e in reversed(sim.events)
                                            if e['kind'] == 'transition'), None)}
            finally:
                if env is not None:
                    try:
                        env.close()
                    except Exception as error:
                        summary['cleanup_error'] = str(error)
                        summary['status'] = 'error'
        (directory / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        summaries.append(summary)
        (output / 'summary.json').write_text(json.dumps(summaries, ensure_ascii=False, indent=2))
        print(json.dumps({'episode': index, 'status': summary['status'], 'model_calls': calls}), flush=True)
        if summary['status'] == 'error' and not args.continue_on_error:
            raise RuntimeError(f'Episode {index} failed; see {directory / "summary.json"}')
    if any(s['status'] == 'error' for s in summaries):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
