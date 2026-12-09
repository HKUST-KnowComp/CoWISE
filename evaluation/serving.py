"""Start a local inference server with the same settings used by evaluation."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys

from benchmarks.assets import model_directory
from benchmarks.config import (
    BACKBONE_NAMES, BASE_MODELS, BENCHMARKS, RELEASE_MODELS, ROOT,
    assets_directory, ensure_cuda_driver_env, parse_backbone, read_json, released_backbone,
)
from rollout.local_service import free_port, running_service, wait_for_json


def add_model_options(parser, *, connect=False):
    parser.add_argument('--benchmark', choices=BENCHMARKS, required=True, help=argparse.SUPPRESS)
    parser.add_argument('--backbone', type=parse_backbone, help=argparse.SUPPRESS)
    parser.add_argument('--model', help='Hugging Face model ID or an exported local model')
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--gpus', help='GPU device IDs for the local serving process')
    parser.add_argument('--tensor-parallel-size', type=int, default=1)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.90)
    if connect:
        parser.add_argument('--port', type=int, help='Reuse a local server on this port')
    else:
        parser.add_argument('--port', type=int, default=8000, help='Listen on this local port')
    parser.add_argument('--served-model-name', default='cowise')


def select_model(parser, args, *, connect=False):
    if args.port is not None and not 1 <= args.port <= 65535:
        parser.error('--port must be between 1 and 65535')
    if args.tensor_parallel_size < 1:
        parser.error('--tensor-parallel-size must be positive')
    if not 0 < args.gpu_memory_utilization <= 1:
        parser.error('--gpu-memory-utilization must be in (0, 1]')
    if args.gpus is not None:
        devices = [gpu.strip() for gpu in args.gpus.split(',') if gpu.strip()]
        if not devices or len(set(devices)) != len(devices) or not all(gpu.isdigit() for gpu in devices):
            parser.error('Select one or more distinct GPU IDs with --gpus (e.g., --gpus 0 or --gpus 0,1).')
        if not (connect and args.port is not None) and len(devices) < args.tensor_parallel_size:
            parser.error(
                f'--tensor-parallel-size ({args.tensor_parallel_size}) exceeds selected GPU count ({len(devices)})'
            )
        args.gpus = ','.join(devices)
    args.backbone = args.backbone or released_backbone(args.benchmark)
    if not args.backbone:
        choices = ' or '.join(BACKBONE_NAMES.values())
        parser.error(f'Specify a backbone ({choices}) for {args.benchmark}.')
    model = args.model or RELEASE_MODELS.get((args.benchmark, args.backbone))
    if not model and connect and args.port is not None:
        model = BASE_MODELS[args.backbone]
    if not model:
        parser.error('Provide --model with a CoWISE Hugging Face checkpoint for this setting.')
    return model


def context_length(config):
    roles = [config[role] for role in ('agent', 'world_model')]
    return max(role['max_input_tokens'] for role in roles) + max(role['max_tokens'] for role in roles)


def check_model_server(port, name, process=None, log=None):
    response = wait_for_json(f'http://127.0.0.1:{port}/v1/models', process=process, log=log)
    names = {item['id'] for item in response['data']}
    if name not in names:
        raise ValueError(f'Served model {name!r} is missing. Available models: {sorted(names)}')


@contextmanager
def start_model_server(model, args, length, log=None):
    port = args.port or free_port()
    command = [
        sys.executable, '-m', 'vllm.entrypoints.openai.api_server',
        '--model', model, '--host', '127.0.0.1', '--port', str(port),
        '--served-model-name', args.served_model_name, '--dtype', 'bfloat16',
        '--max-model-len', str(length), '--tensor-parallel-size', str(args.tensor_parallel_size),
        '--gpu-memory-utilization', str(args.gpu_memory_utilization),
    ]
    env = dict(os.environ)
    if args.gpus:
        env['CUDA_VISIBLE_DEVICES'] = args.gpus
    ensure_cuda_driver_env(env)
    with running_service(command, env=env, log=log) as process:
        check_model_server(port, args.served_model_name, process, log)
        yield port, process


def main():
    parser = argparse.ArgumentParser(prog='bash run.sh serve BENCHMARK [BACKBONE]', description=__doc__)
    add_model_options(parser)
    args = parser.parse_args()
    model = select_model(parser, args)
    assets = assets_directory(args.assets)
    config = read_json(ROOT / 'benchmarks' / args.benchmark / 'evaluation.json')[args.backbone]
    local = model_directory(model, assets)
    try:
        with start_model_server(local, args, context_length(config)) as (port, process):
            print(f'Model {args.served_model_name} ready at http://127.0.0.1:{port}/v1', flush=True)
            raise SystemExit(process.wait())
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
