"""Download public models and datasets and prepare benchmark assets for use."""
import argparse
from contextlib import contextmanager
import fcntl
from fnmatch import fnmatch
import gzip
import json
from importlib.resources import files
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

from .config import (
    BASE_MODELS, BENCHMARKS, DATASET, RELEASE_MODELS, ROOT,
    assets_directory, ensure_java_home, parse_backbone, released_backbone,
)


GIGPO = 'https://codeload.github.com/langfengQ/verl-agent/tar.gz/'
HARNESS_URLS = {
    'alfworld': GIGPO + '20bd331bdbc9026a5668e11362178e10ab7400c8',
    'webshop': GIGPO + '6a70f30f706ef4e86720ecec9bf7678948f6af2e',
    'scienceworld': 'https://codeload.github.com/Yifan-Song793/ETO/tar.gz/a2fc5da38f8d00cfaf3f9b6370d586eebaf72904',
}
ALFWORLD_RELEASES = 'https://github.com/alfworld/alfworld/releases/download/'
PAW_RETRIEVER = ('https://raw.githubusercontent.com/ColinLu50/Policy-WorldModel-Agent/'
                 '4feb96444ec220a7e36cbe1d739cdfa66bd70f1c/examples/search/retriever/retrieval_server.py')
WEB_FILES = ('items_shuffle_1000.json', 'items_ins_v2_1000.json', 'items_human_ins.json')
MODEL_METADATA = ('*.json', '*.txt', '*.jinja', '*.model')


def human_size(size):
    return f'{size / 1e9:.2f} GB' if size >= 1e9 else f'{size / 1e6:.2f} MB'


@contextmanager
def asset_lock(assets, name):
    locks = assets / '.locks'
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f'{name}.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def complete_model(path):
    if not (path / 'config.json').is_file():
        return False
    for name in ('model.safetensors', 'pytorch_model.bin'):
        if (path / name).is_file() and (path / name).stat().st_size:
            return True
        index = path / f'{name}.index.json'
        if index.is_file():
            shards = set(json.loads(index.read_text()).get('weight_map', {}).values())
            if shards and all((path / shard).is_file() and (path / shard).stat().st_size for shard in shards):
                return True
    return False


def model_directory(model, assets, *, weights=True):
    """Return a local model or tokenizer snapshot from the shared Hub cache."""
    local = Path(model).expanduser()
    if local.is_dir():
        return str(local.resolve())
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    options = dict(repo_id=model, cache_dir=assets / 'hub')
    if not weights:
        try:
            cached = Path(snapshot_download(**options, allow_patterns=MODEL_METADATA, local_files_only=True))
        except LocalEntryNotFoundError:
            cached = None
        if cached is not None and (cached / 'tokenizer_config.json').is_file():
            return str(cached)
        return snapshot_download(**options, allow_patterns=MODEL_METADATA)
    try:
        cached = Path(
            snapshot_download(
                **options,
                allow_patterns=(*MODEL_METADATA, '*.safetensors', '*.bin'),
                local_files_only=True,
            )
        )
    except LocalEntryNotFoundError:
        cached = None
    if cached is not None and complete_model(cached):
        return str(cached)

    files = HfApi().model_info(model, files_metadata=True).siblings
    suffix = '*.safetensors' if any(item.rfilename.endswith('.safetensors') for item in files) else '*.bin'
    wanted = [item for item in files
              if any(fnmatch(item.rfilename, pattern) for pattern in (*MODEL_METADATA, suffix))]
    size = sum(item.size or 0 for item in wanted)
    if size:
        print(f'Model {model}: {human_size(size)}', file=sys.stderr, flush=True)
    directory = Path(snapshot_download(**options, allow_patterns=[item.rfilename for item in wanted]))
    if not complete_model(directory):
        raise ValueError(f'No complete Hugging Face model found in {directory}')
    return str(directory)


def sft_data(configurations, assets):
    from huggingface_hub import HfApi, hf_hub_download, try_to_load_from_cache

    options = dict(repo_id=DATASET, repo_type='dataset', cache_dir=assets / 'hub')
    paths = [f'data/{benchmark}_{backbone}/train.parquet' for benchmark, backbone in configurations]
    cached = [try_to_load_from_cache(filename=path, **options) for path in paths]
    missing = {path for path, local in zip(paths, cached) if not isinstance(local, str)}
    if missing:
        files = HfApi().dataset_info(DATASET, files_metadata=True).siblings
        size = sum(item.size or 0 for item in files if item.rfilename in missing)
        if size:
            print(f'SFT data: {human_size(size)} to download', file=sys.stderr, flush=True)
    return [Path(local if isinstance(local, str) else hf_hub_download(filename=path, **options))
            for path, local in zip(paths, cached)]


def download(url, destination):
    import requests

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.partial')
    with requests.get(url, stream=True, timeout=(15, 90)) as response:
        response.raise_for_status()
        if (size := response.headers.get('Content-Length')) and size.isdecimal():
            print(f'{destination.name}: {human_size(int(size))}', file=sys.stderr, flush=True)
        with temporary.open('wb') as stream:
            for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                stream.write(chunk)
    temporary.replace(destination)


def install_harness(benchmark, assets):
    target = assets / 'harnesses' / benchmark
    if target.is_dir():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='download-', dir=target.parent) as directory:
        staging = Path(directory)
        tarpath = staging / 'source.tgz'
        download(HARNESS_URLS[benchmark], tarpath)
        with tarfile.open(tarpath) as archive:
            roots = {Path(member.name).parts[0] for member in archive.getmembers()}
            if len(roots) != 1:
                raise ValueError('Expected an upstream archive with one top-level folder')
            archive.extractall(staging, filter='data')
        checkout = staging / roots.pop()
        patch = ROOT / 'benchmarks' / benchmark / 'harness.patch'
        if patch.is_file():
            subprocess.run(['patch', '--batch', '-p1', '-i', str(patch)], cwd=checkout, check=True)
        checkout.replace(target)
    return target


def download_alfworld(assets, rosters):
    from .config import load_episodes

    root = assets / 'alfworld'

    def check_games():
        for name, filename in rosters:
            load_episodes('alfworld', assets, name=name, filename=filename)

    try:
        check_games()
        return root
    except FileNotFoundError:
        pass
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='alfworld-', dir=root) as directory:
        print('ALFWorld game archives: about 140 MB to download', file=sys.stderr, flush=True)
        for release in ('0.2.2/json_2.1.1_json.zip', '0.2.2/json_2.1.1_pddl.zip',
                        '0.4.2/json_2.1.3_tw-pddl.zip'):
            archive = Path(directory) / Path(release).name
            try:
                download(ALFWORLD_RELEASES + release, archive)
                with zipfile.ZipFile(archive) as source:
                    source.extractall(root)
            finally:
                archive.unlink(missing_ok=True)
    check_games()
    return root


def prepare_alfworld(assets, rosters):
    root = download_alfworld(assets, rosters)
    install_harness('alfworld', assets)
    logic = root / 'logic'
    logic.mkdir(parents=True, exist_ok=True)
    for name in ('alfred.pddl', 'alfred.twl2'):
        destination = logic / name
        if not destination.is_file():
            destination.write_bytes(files('alfworld').joinpath('data', name).read_bytes())


def download_webshop(assets):
    from huggingface_hub import hf_hub_download

    data = assets / 'webshop'
    data.mkdir(parents=True, exist_ok=True)
    if any(not (data / name).is_file() for name in WEB_FILES):
        print('WebShop product and attribute files: about 10 MB to download', file=sys.stderr, flush=True)
    for name in WEB_FILES:
        if not (data / name).is_file():
            hf_hub_download('HongbangYuan/webshop', name, repo_type='dataset',
                            local_dir=data, revision='0129d4a81dbdb827e76afd20a1e2c38b61098613')
    return data


def prepare_webshop(assets):
    data = download_webshop(assets)
    harness = install_harness('webshop', assets)
    engine = harness / 'agent_system/environments/env_package/webshop/webshop/search_engine'
    index = engine / 'indexes_1k'
    if index.is_dir() and any(index.glob('segments_*')):
        return
    if index.exists():
        raise ValueError(f'Existing WebShop index directory is incomplete: {index}')
    sys.path.insert(0, str(engine.parent))
    from web_agent_site.engine.engine import load_products

    items, *_ = load_products(str(data / WEB_FILES[0]), num_products=1000, human_goals=False,
                              attr_path=str(data / WEB_FILES[1]), human_attr_path=str(data / WEB_FILES[2]))
    if len(items) != 1000:
        raise ValueError(f'Expected the 1,000-product WebShop catalog, got {len(items)} items')
    with tempfile.TemporaryDirectory(prefix='webshop-index-', dir=engine) as directory:
        work = Path(directory)
        collection = work / 'documents'
        collection.mkdir()
        with (collection / 'products.jsonl').open('w', encoding='utf-8') as stream:
            for item in items:
                options = ', and '.join(f'{key}: {", ".join(values)}' for key, values in item['options'].items())
                contents = ' '.join([item['Title'], item['Description'], item['BulletPoints'][0], options]).lower()
                stream.write(json.dumps(dict(id=item['asin'], contents=contents, product=item)) + '\n')
        ensure_java_home()
        subprocess.run([sys.executable, '-m', 'pyserini.index.lucene', '--collection', 'JsonCollection',
                        '--input', str(collection), '--index', str(work / 'index'), '--threads', '1',
                        '--generator', 'DefaultLuceneDocumentGenerator', '--storePositions',
                        '--storeDocvectors', '--storeRaw'], check=True)
        (work / 'index').replace(index)


def download_retriever(assets):
    with asset_lock(assets, 'hotpotqa-retrieval'):
        return _download_retriever(assets)


def _download_retriever(assets):
    from huggingface_hub import hf_hub_download, snapshot_download

    target = assets / 'hotpotqa'
    target.mkdir(parents=True, exist_ok=True)
    server = target / 'retrieval_server.py'
    if not server.is_file():
        download(PAW_RETRIEVER, server)
    needs_index = not (target / 'e5_Flat.index').is_file()
    needs_corpus = not (target / 'wiki-18.jsonl').is_file()
    if needs_index or needs_corpus:
        print('HotpotQA retrieval assets: about 70 GB to download. Allow 100 GB of free disk space.',
              file=sys.stderr, flush=True)
    if needs_index:
        with tempfile.TemporaryDirectory(prefix='e5-download-', dir=target) as directory:
            combined = Path(directory) / 'e5_Flat.index'
            with combined.open('wb') as stream:
                for name in ('part_aa', 'part_ab'):
                    part = Path(hf_hub_download('PeterJinGo/wiki-18-e5-index', name, repo_type='dataset', local_dir=directory))
                    with part.open('rb') as source:
                        shutil.copyfileobj(source, stream, length=8 * 1024 * 1024)
                    part.unlink()
            combined.replace(target / combined.name)
    if needs_corpus:
        with tempfile.TemporaryDirectory(prefix='wiki-download-', dir=target) as directory:
            archive = hf_hub_download('PeterJinGo/wiki-18-corpus', 'wiki-18.jsonl.gz', repo_type='dataset', local_dir=directory)
            passages = Path(directory) / 'wiki-18.jsonl'
            with gzip.open(archive, 'rb') as source, passages.open('wb') as stream:
                shutil.copyfileobj(source, stream, length=8 * 1024 * 1024)
            passages.replace(target / passages.name)
    snapshot_download('intfloat/e5-base-v2', local_dir=target / 'e5-base-v2',
                      allow_patterns=['*.json', '*.txt', 'model.safetensors'])
    return target


def download_benchmark(benchmark, assets):
    import importlib.util

    with asset_lock(assets, benchmark):
        if benchmark == 'alfworld':
            root = download_alfworld(
                assets, [('episodes', None), ('train_jobs', None), ('validation_jobs', None)]
            )
            install_harness('alfworld', assets)
            if importlib.util.find_spec('alfworld') is not None:
                logic = root / 'logic'
                logic.mkdir(parents=True, exist_ok=True)
                for name in ('alfred.pddl', 'alfred.twl2'):
                    destination = logic / name
                    if not destination.is_file():
                        destination.write_bytes(files('alfworld').joinpath('data', name).read_bytes())
            return root
        if benchmark == 'webshop':
            data = download_webshop(assets)
            if shutil.which('patch') is not None:
                install_harness('webshop', assets)
                if shutil.which('java') is not None and importlib.util.find_spec('pyserini') is not None:
                    prepare_webshop(assets)
            return data
        if benchmark == 'scienceworld':
            return install_harness('scienceworld', assets)
        return ROOT / 'benchmarks' / 'hotpotqa'


def prepare_benchmark(benchmark, assets, *, rosters=(('episodes', None),)):
    with asset_lock(assets, benchmark):
        if benchmark == 'alfworld':
            prepare_alfworld(assets, rosters)
        elif benchmark == 'webshop':
            prepare_webshop(assets)
        elif benchmark == 'scienceworld':
            install_harness('scienceworld', assets)


def main():
    if sys.argv[1:2] == ['model']:
        parser = argparse.ArgumentParser(
            prog='bash run.sh download-model', description='Download a released CoWISE checkpoint.',
        )
        parser.add_argument('benchmark', choices=sorted({name for name, _ in RELEASE_MODELS}))
        parser.add_argument('backbone', type=parse_backbone, metavar='BACKBONE', nargs='?',
                            help='Optional backbone: Qwen2.5-7B-Instruct or Qwen3.5-9B')
        parser.add_argument('--assets', type=Path)
        args = parser.parse_args(sys.argv[2:])
        backbone = args.backbone or released_backbone(args.benchmark)
        model_id = RELEASE_MODELS.get((args.benchmark, backbone))
        if not model_id:
            parser.error('Choose one of the released checkpoints listed in the README.')
        print(model_directory(model_id, assets_directory(args.assets)))
        return

    parser = argparse.ArgumentParser(prog='bash run.sh download-data', description='Download benchmark or SFT data.')
    kinds = parser.add_subparsers(dest='kind', required=True)
    sft = kinds.add_parser('sft', help='Download supervised training data')
    sft.add_argument('benchmark', choices=BENCHMARKS, nargs='?')
    sft.add_argument('backbone', type=parse_backbone, metavar='BACKBONE', nargs='?',
                     help='Qwen2.5-7B-Instruct or Qwen3.5-9B')
    sft.add_argument('--all', action='store_true')
    benchmark = kinds.add_parser('benchmark', help='Download benchmark environment assets')
    benchmark.add_argument('benchmark', choices=BENCHMARKS)
    retrieval = kinds.add_parser('retrieval', help='Download the local HotpotQA retrieval assets')
    retrieval.add_argument('benchmark', choices=('hotpotqa',))
    for kind in (sft, benchmark, retrieval):
        kind.add_argument('--assets', type=Path)
    args = parser.parse_args()
    assets = assets_directory(args.assets)
    if args.kind == 'sft':
        if args.all:
            if args.benchmark or args.backbone:
                parser.error('Use --all or specify one benchmark and backbone.')
            configurations = [(name, family) for name in BENCHMARKS for family in BASE_MODELS]
        else:
            if not args.benchmark or not args.backbone:
                parser.error('Specify a benchmark and backbone, or use --all.')
            configurations = [(args.benchmark, args.backbone)]
        for path in sft_data(configurations, assets):
            print(path)
    elif args.kind == 'benchmark':
        print(download_benchmark(args.benchmark, assets))
    else:
        print(download_retriever(assets))


if __name__ == '__main__':
    main()
