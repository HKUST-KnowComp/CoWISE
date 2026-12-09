"""Serve the Search-R1 index with the pinned PaW retriever."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import runpy
import sys

from benchmarks.assets import download_retriever
from benchmarks.config import assets_directory, required_file
from rollout.local_service import free_port, running_service, wait_for_json


def check_hotpotqa_retriever(rollout):
    from .protocol import Retriever

    settings = rollout['environment']
    retriever = Retriever(
        settings['retrieval_url'],
        settings['retrieval_topk'],
        settings['retrieval_timeout'],
    )
    try:
        result = retriever('HotpotQA readiness probe')
    finally:
        retriever.close()
    if result.get('metadata', {}).get('status') == 'api_error':
        raise RuntimeError(
            'HotpotQA retriever preflight failed: '
            + str(result['metadata'].get('error'))
        )


@contextmanager
def retrieval_service(benchmark, assets, url, log=None, *, gpus=None):
    if benchmark != 'hotpotqa' or url:
        yield url
        return
    download_retriever(assets)
    port = free_port()
    endpoint = f'http://127.0.0.1:{port}'
    command = [
        sys.executable, '-m', 'benchmarks.hotpotqa.retriever',
        '--assets', str(assets), '--port', str(port),
    ]
    env = dict(os.environ)
    env.setdefault('OMP_NUM_THREADS', '16')
    env.setdefault('OPENBLAS_NUM_THREADS', '1')
    env.setdefault('MKL_NUM_THREADS', '1')
    if gpus:
        first_gpu = next((g.strip() for g in str(gpus).split(',') if g.strip()), None)
        if first_gpu is not None:
            env['CUDA_VISIBLE_DEVICES'] = first_gpu
    with running_service(command, env=env, log=log) as process:
        wait_for_json(endpoint + '/openapi.json', process=process, log=log)
        yield endpoint + '/retrieve'


def main():
    os.environ.setdefault('OMP_NUM_THREADS', '16')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--faiss-gpu', action='store_true', help='Use an installed GPU-enabled FAISS build')
    args = parser.parse_args()
    assets = assets_directory(args.assets) / 'hotpotqa'
    setup = 'bash run.sh download-data retrieval hotpotqa'
    server = required_file(assets / 'retrieval_server.py', setup)
    sys.argv = [server,
                '--index_path', required_file(assets / 'e5_Flat.index', setup),
                '--corpus_path', required_file(assets / 'wiki-18.jsonl', setup),
                '--retriever_name', 'e5', '--retriever_model', str(assets / 'e5-base-v2'),
                '--topk', '3', '--port', str(args.port)]
    if args.faiss_gpu:
        sys.argv.append('--faiss_gpu')
    import uvicorn

    run = uvicorn.run

    def listen_locally(*args, **kwargs):
        kwargs['host'] = '127.0.0.1'
        return run(*args, **kwargs)

    uvicorn.run = listen_locally
    runpy.run_path(server, run_name='__main__')


if __name__ == '__main__':
    main()
