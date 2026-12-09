"""Run Stage 2 CoWISE joint reinforcement learning from a cold-start SFT export."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

from benchmarks.assets import complete_model, prepare_benchmark
from benchmarks.config import (
    BACKBONE_NAMES, BENCHMARKS, ROOT, assets_directory, configure,
    experiment_name, load_episodes, parse_backbone, read_json, run_directory, training_gpus,
)
from benchmarks.hotpotqa.retriever import retrieval_service
from .launch import main as launch
from .penalties import validate_penalty


def main():
    parser = argparse.ArgumentParser(prog='bash run.sh joint-rl BENCHMARK BACKBONE', description=__doc__)
    parser.add_argument('--benchmark', choices=BENCHMARKS, required=True, help=argparse.SUPPRESS)
    parser.add_argument('--backbone', type=parse_backbone, required=True, help=argparse.SUPPRESS)
    parser.add_argument('--checkpoint', type=Path, help='Hugging Face-format SFT export (auto-detected from Stage 1 by default)')
    parser.add_argument('--output', type=Path, help='Output directory for Joint RL logs and checkpoints')
    parser.add_argument('--gpus', default=training_gpus(), help='Comma-separated GPU IDs (default: 0,1,2,3)')
    parser.add_argument('--assets', type=Path)
    parser.add_argument(
        '--wm-advantage-weight', type=float, default=0.25,
        help='World-model task-advantage scaling weight in (0, 1] (default: 0.25)',
    )
    parser.add_argument(
        '--revise-penalty', type=float, default=0.02,
        help='Advantage penalty on a candidate replaced by a valid REVISE (default: 0.02)',
    )
    parser.add_argument(
        '--unchanged-revise-penalty', type=float, default=0.1,
        help='Advantage penalty when REVISE repeats the identical action (default: 0.1)',
    )
    parser.add_argument(
        '--rejection-penalty', type=float, default=0.1,
        help='Advantage penalty when the final action is rejected by the environment (default: 0.1)',
    )
    parser.add_argument('--wandb', action='store_true', help='Enable Weights & Biases logging')
    parser.add_argument('--wandb-project', help='Custom W&B project name (implies --wandb; default: CoWISE)')
    parser.add_argument('--train-episodes', type=Path, help='Optional custom training task manifest JSON')
    parser.add_argument('--validation-episodes', type=Path, help='Optional custom validation task manifest JSON')
    parser.add_argument('--retrieval-url', help='Existing HotpotQA /retrieve endpoint')
    parser.add_argument('--check-only', action='store_true', help='Validate the environment sidecar and resolved trainer config')
    args = parser.parse_args()

    if not math.isfinite(args.wm_advantage_weight) or not 0.0 < args.wm_advantage_weight <= 1.0:
        parser.error('--wm-advantage-weight must be a finite number in (0, 1]')
    try:
        validate_penalty(args.revise_penalty, 'revise penalty')
        validate_penalty(args.unchanged_revise_penalty, 'unchanged-revise penalty')
        validate_penalty(args.rejection_penalty, 'environment-rejection penalty')
    except ValueError as error:
        parser.error(str(error))
    if args.wandb_project is not None and not args.wandb_project.strip():
        parser.error('--wandb-project cannot be empty')
    if args.train_episodes is not None and not args.train_episodes.is_file():
        parser.error(f'--train-episodes file not found: {args.train_episodes}')
    if args.validation_episodes is not None and not args.validation_episodes.is_file():
        parser.error(f'--validation-episodes file not found: {args.validation_episodes}')
    devices = [gpu.strip() for gpu in args.gpus.split(',') if gpu.strip()]
    if not devices or len(set(devices)) != len(devices) or not all(gpu.isdigit() for gpu in devices):
        parser.error('Select distinct GPU IDs with --gpus.')
    options = ROOT / 'benchmarks' / args.benchmark / f'{args.backbone}_trainer.json'
    trainer_values = {
        item.lstrip('+').split('=', 1)[0]: item.split('=', 1)[1]
        for item in read_json(options)
    }
    mini_batch_str = trainer_values.get('actor_rollout_ref.actor.ppo_mini_batch_size')
    if mini_batch_str is not None and int(mini_batch_str) % len(devices) != 0:
        parser.error(
            f'ppo_mini_batch_size ({mini_batch_str}) must be divisible by GPU count ({len(devices)})'
        )

    checkpoint = args.checkpoint
    if checkpoint is None:
        sft = run_directory(args.benchmark, args.backbone, 'sft')
        record = sft / 'sft_export.json'
        if not record.is_file():
            backbone_name = BACKBONE_NAMES[args.backbone]
            parser.error(f'Run bash run.sh sft {args.benchmark} {backbone_name} first, or supply --checkpoint.')
        checkpoint = sft / read_json(record)['checkpoint']
    checkpoint = checkpoint.resolve()
    if not complete_model(checkpoint):
        parser.error(f'No complete Hugging Face export at {checkpoint}')
    output = args.output.resolve() if args.output is not None else None
    if output is not None and output.exists():
        parser.error(f'Choose a fresh --output directory. {output} already exists.')
    if output is None and not args.check_only:
        output = run_directory(args.benchmark, args.backbone, 'joint-rl').resolve()
        if output.exists():
            parser.error(f'Choose a fresh --output directory. {output} already exists.')
    if importlib.util.find_spec('verl') is None or importlib.util.find_spec('pyarrow') is None:
        parser.error(
            'Training dependencies (verl, pyarrow) are missing. '
            f'Run: bash install.sh --benchmark {args.benchmark} --training'
        )

    assets = assets_directory(args.assets)
    prepare_benchmark(args.benchmark, assets, rosters=[
        ('train_jobs', args.train_episodes), ('validation_jobs', args.validation_episodes),
    ])
    train = load_episodes(args.benchmark, assets, filename=args.train_episodes, name='train_jobs')
    validation = load_episodes(args.benchmark, assets, filename=args.validation_episodes, name='validation_jobs')
    gpu_csv = ','.join(devices)
    with tempfile.TemporaryDirectory(prefix='cowise-joint-rl-') as temporary:
        target_output = output if output is not None else (Path(temporary) / 'joint-rl')
        retriever_log = Path(temporary) / 'retriever.log'
        try:
            with retrieval_service(
                args.benchmark, assets, args.retrieval_url, retriever_log, gpus=gpu_csv,
            ) as retrieval:
                config = configure(args.benchmark, args.backbone, assets, tokenizer=str(checkpoint),
                                   training=True, retrieval_url=retrieval)
                paths = {}
                for label, value in [('rollout-config', config), ('train-manifest', train), ('validation-manifest', validation)]:
                    path = Path(temporary) / f'{label}.json'
                    path.write_text(json.dumps(value, ensure_ascii=False) + '\n')
                    paths[label] = path
                run_name = experiment_name(args.benchmark, args.backbone, target_output.name)
                flags = dict(
                    paths,
                    **{
                        'base-overrides': options,
                        'checkpoint': checkpoint,
                        'output': target_output,
                        'gpus': gpu_csv,
                        'environment-python': Path(sys.executable),
                        'experiment-name': run_name,
                        'wandb-project': (args.wandb_project or 'CoWISE').strip(),
                        'wm-advantage-weight': args.wm_advantage_weight,
                        'revise-penalty': args.revise_penalty,
                        'unchanged-revise-penalty': args.unchanged_revise_penalty,
                        'rejection-penalty': args.rejection_penalty,
                    },
                )
                command = [item for key, value in flags.items() for item in ('--' + key, str(value))]
                if args.wandb or args.wandb_project:
                    command.append('--wandb')
                launch(command + (['--check-only'] if args.check_only else ['--execute']))
        finally:
            if output is not None and output.is_dir() and retriever_log.is_file():
                shutil.copy2(retriever_log, output / 'retriever.log')

    if not args.check_only and output is not None:
        tracker = output / 'checkpoints' / 'latest_checkpointed_iteration.txt'
        if tracker.is_file():
            step = int(tracker.read_text().strip())
            export = output / 'checkpoints' / f'global_step_{step}' / 'actor' / 'huggingface'
            if complete_model(export):
                print(f'Joint RL Hugging Face checkpoint saved to {export}', flush=True)


if __name__ == '__main__':
    main()
