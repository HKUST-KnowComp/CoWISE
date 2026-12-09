"""Resolve benchmark settings and fixed task rosters against local assets."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ('alfworld', 'webshop', 'scienceworld', 'hotpotqa')
MODEL_FAMILIES = ('qwen2.5', 'qwen3.5')
BASE_MODELS = {'qwen25': 'Qwen/Qwen2.5-7B-Instruct', 'qwen35': 'Qwen/Qwen3.5-9B'}


@dataclass(frozen=True)
class ProtocolSpec:
    model_family: str
    parser: str = 'default'

    def __post_init__(self) -> None:
        if self.parser not in ('default', 'robust'):
            raise ValueError(f'Unsupported parser: {self.parser}')
        if self.model_family not in MODEL_FAMILIES:
            raise ValueError(f'Unsupported model family: {self.model_family}')
BACKBONE_NAMES = {'qwen25': 'Qwen2.5-7B-Instruct', 'qwen35': 'Qwen3.5-9B'}
BACKBONE_ALIASES = {
    'qwen25': 'qwen25',
    'qwen2.5-7b-instruct': 'qwen25',
    'qwen/qwen2.5-7b-instruct': 'qwen25',
    'qwen35': 'qwen35',
    'qwen3.5-9b': 'qwen35',
    'qwen/qwen3.5-9b': 'qwen35',
}
RELEASE_MODELS = {
    ('alfworld', 'qwen25'): 'zongqing0068/CoWISE-ALFWorld-Qwen2.5-7B',
    ('webshop', 'qwen35'): 'zongqing0068/CoWISE-WebShop-Qwen3.5-9B',
}
DATASET = 'zongqing0068/CoWISE-SFT'


def parse_backbone(value):
    import argparse

    key = BACKBONE_ALIASES.get(value.strip().lower())
    if key is None:
        choices = ', '.join(BACKBONE_NAMES.values())
        raise argparse.ArgumentTypeError(f'Unsupported backbone {value!r}. Choose {choices}.')
    return key


def released_backbone(benchmark):
    return next((family for name, family in RELEASE_MODELS if name == benchmark), None)


def run_directory(benchmark, backbone, stage):
    return ROOT / 'runs' / benchmark / BACKBONE_NAMES[backbone] / stage


def experiment_name(benchmark, backbone, stage):
    raw = f'{benchmark}-{BACKBONE_NAMES[backbone]}-{stage}'
    cleaned = re.sub(r'[^A-Za-z0-9._-]+', '-', raw).strip('._-')
    return cleaned or f'{benchmark}-{backbone}'


def training_gpus():
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    parts = [gpu.strip() for gpu in visible.split(',') if gpu.strip()]
    if parts and all(gpu.isdigit() for gpu in parts):
        return ','.join(parts[:4])
    return '0,1,2,3'


def assets_directory(path=None):
    return Path(path or os.environ.get('COWISE_ASSETS', ROOT / '.assets')).expanduser().resolve()


def ensure_java_home():
    """Populate JAVA_HOME from the active Java runtime when unset."""
    if os.environ.get('JAVA_HOME'):
        return os.environ['JAVA_HOME']
    import shutil
    import subprocess

    java = shutil.which('java')
    if not java:
        return None
    output = subprocess.run(
        [java, '-XshowSettings:properties', '-version'],
        capture_output=True, text=True, check=False,
    )
    text = (output.stderr or '') + '\n' + (output.stdout or '')
    for line in text.splitlines():
        if '=' in line:
            key, value = line.split('=', 1)
            if key.strip() == 'java.home' and value.strip():
                os.environ['JAVA_HOME'] = value.strip()
                return os.environ['JAVA_HOME']
    return None


def cuda_driver_directory():
    for driver_dir in ('/usr/local/nvidia/lib64', '/usr/local/cuda/compat/lib'):
        if (Path(driver_dir) / 'libcuda.so.1').exists():
            return driver_dir
    return None


def ensure_cuda_driver_env(env=None):
    """Populate TRITON_LIBCUDA_PATH and LD_LIBRARY_PATH when unset."""
    target = os.environ if env is None else env
    if target.get('TRITON_LIBCUDA_PATH'):
        return target['TRITON_LIBCUDA_PATH']
    driver_dir = cuda_driver_directory()
    if driver_dir is None:
        return None
    target['TRITON_LIBCUDA_PATH'] = driver_dir
    ld_path = target.get('LD_LIBRARY_PATH', '')
    if driver_dir not in ld_path.split(':'):
        target['LD_LIBRARY_PATH'] = f'{driver_dir}:{ld_path}' if ld_path else driver_dir
    return driver_dir


def read_json(path):
    with path.open(encoding='utf-8') as stream:
        return json.load(stream)


def required_file(path, setup):
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run {setup} or supply existing assets with --assets.')
    return str(path.resolve())


def load_episodes(benchmark, assets, *, filename=None, name='episodes'):
    roster = Path(filename) if filename else ROOT / 'benchmarks' / benchmark / f'{name}.json'
    jobs = read_json(roster)
    if not isinstance(jobs, list) or not jobs:
        raise ValueError(f'{roster} needs a nonempty episode list')
    if benchmark == 'alfworld':
        for job in jobs:
            game = assets / 'alfworld' / job['game_file']
            job['game_file'] = required_file(game, 'bash run.sh download-data benchmark alfworld')
            if 'game_file_schedule' in job:
                job['game_file_schedule'] = [str((assets / 'alfworld' / game).resolve())
                                             for game in job['game_file_schedule']]
    return jobs


def configure(benchmark, backbone, assets, *, tokenizer, training=False, model='cowise',
              retrieval_url=None):
    directory = ROOT / 'benchmarks' / benchmark
    record = read_json(directory / ('training.json' if training else 'evaluation.json'))[backbone]
    environment = record['environment']
    setup = f'bash run.sh download-data benchmark {benchmark}'
    for role in ('agent', 'world_model'):
        record[role].update(model=model, tokenizer_path=tokenizer)
    environment['tokenizer_path'] = tokenizer

    if benchmark == 'alfworld':
        environment['data_root'] = str(assets / 'alfworld')
        environment['base_config'] = str(directory / 'environment.yaml')
        vendor = assets / 'harnesses' / 'alfworld'
        required_file(vendor / 'agent_system/environments/env_manager.py', setup)
        environment['vendor_root'] = str(vendor)
    elif benchmark == 'webshop':
        data = assets / 'webshop'
        vendor = assets / 'harnesses' / 'webshop'
        required_file(data / 'items_shuffle_1000.json', setup)
        required_file(data / 'items_ins_v2_1000.json', setup)
        environment['human_attr_path'] = required_file(data / 'items_human_ins.json', setup)
        required_file(vendor / 'agent_system/environments/env_manager.py', setup)
        environment.update(data_root=str(data), vendor_root=str(vendor))
    elif benchmark == 'scienceworld':
        eto = assets / 'harnesses' / 'scienceworld'
        environment.update(eto=str(eto), task_max_steps_file=required_file(
            eto / 'eval_agent/data/sciworld/max_steps.json', setup), task_config=required_file(
            eto / 'eval_agent/configs/task/sciworld.json', setup))
    elif benchmark == 'hotpotqa':
        environment['retrieval_url'] = retrieval_url or 'http://127.0.0.1:8000/retrieve'
    return record
