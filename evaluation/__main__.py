"""Evaluate a checkpoint on the fixed benchmark episodes."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from benchmarks.assets import model_directory, prepare_benchmark
from benchmarks.config import assets_directory, configure, load_episodes, read_json, run_directory
from benchmarks.hotpotqa.retriever import check_hotpotqa_retriever, retrieval_service
from .episode import validate
from .serving import add_model_options, check_model_server, context_length, select_model, start_model_server


def main():
    parser = argparse.ArgumentParser(prog='bash run.sh eval BENCHMARK [BACKBONE]', description=__doc__)
    add_model_options(parser, connect=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--episodes', type=Path, help='Optional explicit JSON task roster')
    parser.add_argument('--retrieval-url', help='Existing HotpotQA /retrieve endpoint')
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument(
        '--mode',
        choices=('joint', 'agent-only'),
        default='joint',
        help="Evaluation mode: 'joint' (agent + world model, default) or 'agent-only' (standalone agent without world-model calls)",
    )
    parser.add_argument(
        '--max-revisions',
        type=int,
        help='Maximum world-model review/revision rounds per step in joint mode (defaults to benchmarks/<benchmark>/evaluation.json)',
    )
    parser.add_argument('--limit', type=int, help='Evaluate the first N fixed episodes')
    parser.add_argument('--resume-from', type=Path, help='A previous output directory')
    parser.add_argument('--check-only', action='store_true', help='Resolve the exact roster and settings')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.max_revisions is not None and args.max_revisions < 0:
        parser.error('--max-revisions must be nonnegative')
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.episodes is not None and not args.episodes.is_file():
        parser.error(f'--episodes file not found: {args.episodes}')
    model = select_model(parser, args, connect=True)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S-%fZ')
    output = (args.output or run_directory(args.benchmark, args.backbone, f'eval-{args.mode}-{stamp}')).resolve()
    if not args.check_only and output.exists():
        parser.error(f'Choose a fresh --output directory. {output} already exists.')
    resume_source = None
    if args.resume_from is not None:
        resume_source = args.resume_from.resolve()
        if resume_source == output:
            parser.error('--resume-from must differ from --output')
        if not (resume_source / 'config.json').is_file() or not (resume_source / 'rollouts').is_dir():
            parser.error(
                f'--resume-from must be a previous evaluation output directory with config.json and rollouts/: {args.resume_from}'
            )
    assets = assets_directory(args.assets)
    prepare_benchmark(args.benchmark, assets, rosters=[('episodes', args.episodes)])
    jobs = load_episodes(args.benchmark, assets, filename=args.episodes, name='episodes')
    if args.limit is not None:
        jobs = jobs[:args.limit]
    config = configure(args.benchmark, args.backbone, assets, tokenizer=model,
                       model=args.served_model_name, retrieval_url=args.retrieval_url)
    config['mode'] = args.mode
    if args.max_revisions is not None:
        config['max_revisions'] = args.max_revisions
    validate(config, jobs)
    if args.check_only:
        print(json.dumps(dict(episodes=len(jobs), config=config), indent=2))
        return

    if args.port is not None:
        check_model_server(args.port, args.served_model_name)
    tokenizer_path = model_directory(model, assets, weights=args.port is None)
    for name in ('agent', 'world_model', 'environment'):
        config[name]['tokenizer_path'] = tokenizer_path
    if args.benchmark == 'hotpotqa' and not args.retrieval_url:
        config['environment']['local_retriever_assets'] = str(assets / 'hotpotqa')
    if resume_source is not None:
        from .batch import completed_records

        previous_config = read_json(resume_source / 'config.json')
        expected_config = json.loads(json.dumps(config))
        local_assets = expected_config['environment'].get('local_retriever_assets')
        if local_assets and previous_config['environment'].get('local_retriever_assets') == local_assets:
            previous_config['environment']['retrieval_url'] = expected_config['environment']['retrieval_url']
        if previous_config != expected_config:
            parser.error('The --resume-from directory used different evaluation settings.')
        completed_records(resume_source / 'rollouts', jobs)
    output.mkdir(parents=True, exist_ok=False)
    config_path, episodes_path = output / 'config.json', output / 'episodes.json'
    with ExitStack() as services:
        if args.benchmark == 'hotpotqa':
            retrieval = services.enter_context(retrieval_service(
                args.benchmark, assets, args.retrieval_url, output / 'retriever.log',
                gpus=args.gpus,
            ))
            config['environment']['retrieval_url'] = retrieval
            check_hotpotqa_retriever(config)
        config_path.write_text(json.dumps(config, indent=2) + '\n')
        episodes_path.write_text(json.dumps(jobs, indent=2, ensure_ascii=False) + '\n')

        port = args.port
        if port is None:
            port, _ = services.enter_context(start_model_server(
                tokenizer_path, args, context_length(config), output / 'model_server.log',
            ))
        command = [sys.executable, '-m', 'evaluation.batch', '--config', str(config_path),
                   '--episodes', str(episodes_path), '--output', str(output / 'rollouts'),
                   '--agent-port', str(port), '--wm-port', str(port), '--workers', str(min(len(jobs), args.workers))]
        if resume_source is not None:
            command += ['--resume-from', str(resume_source / 'rollouts')]
        subprocess.run(command, check=True)

    metrics = read_json(output / 'rollouts/progress.json')
    metrics['model'] = model
    metrics['mode'] = config['mode']
    metrics['max_revisions'] = config['max_revisions'] if config['mode'] == 'joint' else 0
    metrics['roster'] = 'custom' if args.episodes else 'default'
    metrics['run_limit'] = args.limit
    for group in (metrics['overall'], *metrics['splits'].values()):
        if args.benchmark == 'hotpotqa':
            group.update(em_percent=100 * group['answer_em'], f1_percent=100 * group['answer_f1'])
        else:
            group['success_percent'] = 100 * group['success_rate']
            if args.benchmark == 'webshop':
                group['score'] = 100 * group['mean_task_score']
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(f'Results saved to {output / "metrics.json"}', flush=True)
    print(json.dumps(metrics['overall']), flush=True)


if __name__ == '__main__':
    main()
