"""Run Stage 1 cold-start full-parameter SFT using VERL FSDP2."""
import argparse
from collections import Counter
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from benchmarks.assets import complete_model, model_directory, sft_data
from benchmarks.config import (
    BASE_MODELS, BENCHMARKS, assets_directory, ensure_cuda_driver_env,
    experiment_name, parse_backbone, run_directory, training_gpus,
)
from rollout.tokenizer import load_tokenizer


def inspect_data(parquet, model):
    import pyarrow.parquet as pq

    source = pq.read_table(parquet, columns=['messages', 'source_kind'])
    tokenizer = load_tokenizer(model)
    counts = Counter()
    max_tokens = 0
    for row in source.to_pylist():
        tokens = tokenizer.apply_chat_template(
            row['messages'], tokenize=True, add_generation_prompt=False,
            return_dict=False, enable_thinking=False,
        )
        max_tokens = max(max_tokens, len(tokens))
        counts[row['source_kind']] += 1
    if not source.num_rows:
        raise ValueError('The training data is empty')
    return dict(rows=source.num_rows, counts=dict(counts),
                model_path=model, max_tokens=max_tokens)


def prepare_data(parquet, model, directory, summary=None):
    summary = summary or inspect_data(parquet, model)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / 'train.parquet'
    if not destination.exists() and not destination.is_symlink():
        destination.symlink_to(Path(parquet).resolve())
    elif destination.resolve() != Path(parquet).resolve():
        raise ValueError(f'{directory} already refers to a different training dataset')
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def build_sft_command(*, summary, data_dir, output_dir, name, gpus, lr, epochs,
                      batch_size, save_freq, token_budget, use_wandb, wandb_project):
    num_gpus = len(gpus)
    if batch_size % num_gpus:
        raise ValueError(f'Global batch size ({batch_size}) must be divisible by GPU count ({num_gpus})')
    if summary['rows'] < batch_size:
        raise ValueError(f"Global batch size ({batch_size}) exceeds dataset size ({summary['rows']})")
    if summary['rows'] % batch_size:
        remainder = summary['rows'] % batch_size
        print(
            f"Warning: dataset size ({summary['rows']}) is not divisible by batch size ({batch_size}); "
            f'{remainder} trailing sample(s) per epoch will be dropped.',
            file=sys.stderr, flush=True,
        )
    if token_budget < summary['max_tokens']:
        raise ValueError(f"Token budget ({token_budget}) must accommodate longest sample ({summary['max_tokens']})")
    steps_per_epoch = summary['rows'] // batch_size
    effective_save_freq = save_freq if save_freq is not None else steps_per_epoch
    loggers = ['console', 'wandb'] if use_wandb else ['console']
    settings = {
        'model.path': summary['model_path'],
        'model.lora_rank': 0,
        'model.enable_gradient_checkpointing': True,
        'model.use_remove_padding': True,
        'engine.strategy': 'fsdp2',
        'engine.fsdp_size': num_gpus,
        'engine.param_offload': False,
        'engine.optimizer_offload': False,
        'engine.use_torch_compile': False,
        'data.train_files': str(data_dir / 'train.parquet'),
        'data.val_files': None,
        'data.train_batch_size': batch_size,
        'data.use_dynamic_bsz': True,
        'data.max_token_len_per_gpu': token_budget,
        'data.pad_mode': 'no_padding',
        'data.max_length': summary['max_tokens'] + 128,
        'data.truncation': 'error',
        'data.num_workers': 4,
        'data.enable_thinking_default': False,
        '+data.apply_chat_template_kwargs.enable_thinking': False,
        'optim.lr': lr,
        'trainer.total_epochs': epochs,
        'trainer.n_gpus_per_node': num_gpus,
        'trainer.nnodes': 1,
        'trainer.default_local_dir': str(output_dir),
        'trainer.project_name': wandb_project,
        'trainer.experiment_name': name,
        'trainer.logger': loggers,
        'trainer.resume_mode': 'disable',
        'trainer.save_freq': effective_save_freq,
        'checkpoint.save_contents': ['model', 'optimizer', 'extra', 'hf_model'],
    }
    cmd = [
        sys.executable, '-m', 'torch.distributed.run',
        '--nnodes=1', f'--nproc_per_node={num_gpus}',
        '--rdzv_backend=c10d', '--rdzv_endpoint=localhost:0', f'--rdzv_id={name}',
        '-m', 'verl.trainer.sft_trainer',
    ]
    cmd += [f'{key}={json.dumps(value)}' for key, value in settings.items()]
    return cmd


def main():
    parser = argparse.ArgumentParser(prog='bash run.sh sft BENCHMARK BACKBONE', description=__doc__)
    parser.add_argument('--benchmark', required=True, choices=BENCHMARKS, help=argparse.SUPPRESS)
    parser.add_argument('--backbone', required=True, type=parse_backbone, help=argparse.SUPPRESS)
    parser.add_argument('--output', type=Path, help='Output directory for SFT checkpoints')
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--model', help='Base Hugging Face model ID or local model directory')
    parser.add_argument('--data-file', type=Path, help='Use a custom CoWISE-format Parquet file')
    parser.add_argument('--gpus', default=training_gpus(), help='Comma-separated GPU IDs (default: 0,1,2,3)')
    parser.add_argument('--lr', type=float, default=1e-5, help='Peak learning rate (default: 1e-5)')
    parser.add_argument('--epochs', type=int, default=3, help='Number of training epochs (default: 3)')
    parser.add_argument('--batch-size', type=int, default=120, help='Global batch size across GPUs (default: 120)')
    parser.add_argument('--save-freq', type=int, help='Checkpoint interval in steps (default: once per epoch)')
    parser.add_argument('--token-budget', type=int, default=65536, help='Max packed tokens per GPU (default: 65536)')
    parser.add_argument('--wandb', action='store_true', help='Enable Weights & Biases logging')
    parser.add_argument('--wandb-project', help='Custom W&B project name (implies --wandb; default: cowise-sft)')
    args = parser.parse_args()

    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error('--lr must be a positive finite number')
    if args.epochs < 1:
        parser.error('--epochs must be at least 1')
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    if args.token_budget < 1:
        parser.error('--token-budget must be positive')
    if args.save_freq is not None and args.save_freq < 1 and args.save_freq != -1:
        parser.error('--save-freq must be positive or -1')
    if args.wandb_project is not None and not args.wandb_project.strip():
        parser.error('--wandb-project cannot be empty')
    if args.data_file is not None and not args.data_file.is_file():
        parser.error(f'--data-file not found: {args.data_file}')
    devices = [gpu.strip() for gpu in args.gpus.split(',') if gpu.strip()]
    if not devices or len(set(devices)) != len(devices) or not all(gpu.isdigit() for gpu in devices):
        parser.error('Select one or more distinct GPU IDs with --gpus.')
    if args.batch_size % len(devices):
        parser.error(f'--batch-size ({args.batch_size}) must be divisible by GPU count ({len(devices)})')
    output = (args.output or run_directory(args.benchmark, args.backbone, 'sft')).resolve()
    if output.exists():
        parser.error(f'Choose a fresh --output directory. {output} already exists.')
    if importlib.util.find_spec('verl') is None or importlib.util.find_spec('pyarrow') is None:
        parser.error(
            'Training dependencies (verl, pyarrow) are missing. '
            f'Run: bash install.sh --benchmark {args.benchmark} --training'
        )

    assets = assets_directory(args.assets)
    if not args.data_file:
        args.data_file, = sft_data([(args.benchmark, args.backbone)], assets)
    model = model_directory(args.model or BASE_MODELS[args.backbone], assets)
    prepared = output / 'data'
    summary = inspect_data(args.data_file, model)
    run_name = experiment_name(args.benchmark, args.backbone, output.name)
    cmd = build_sft_command(
        summary=summary,
        data_dir=prepared,
        output_dir=output,
        name=run_name,
        gpus=devices,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        save_freq=args.save_freq,
        token_budget=args.token_budget,
        use_wandb=bool(args.wandb or args.wandb_project),
        wandb_project=(args.wandb_project or 'cowise-sft').strip(),
    )
    output.mkdir(parents=True, exist_ok=False)
    prepare_data(args.data_file, model, prepared, summary=summary)

    (output / 'command.json').write_text(json.dumps(cmd, indent=2) + '\n')
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=','.join(devices),
        TOKENIZERS_PARALLELISM='false',
        OMP_NUM_THREADS='4',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
    )
    ensure_cuda_driver_env(env)
    result = subprocess.run(cmd, env=env)
    (output / 'exit_code').write_text(str(result.returncode) + '\n')
    if result.returncode:
        raise SystemExit(result.returncode)

    step = int((output / 'latest_checkpointed_iteration.txt').read_text().strip())
    export = output / f'global_step_{step}' / 'huggingface'
    if not complete_model(export):
        raise RuntimeError(f'SFT finished but the Hugging Face export is incomplete at {export}')
    record = dict(checkpoint=str(export.relative_to(output)), global_step=step)
    with tempfile.NamedTemporaryFile(mode='w', dir=output, prefix='.sft_export-', delete=False) as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    Path(stream.name).replace(output / 'sft_export.json')
    print(f'SFT export saved to {export}', flush=True)


if __name__ == '__main__':
    main()
