"""Isolate world-model Python program execution during rollout.

Linux installs a default-deny seccomp syscall filter BEFORE generated code;
macOS runs inside sandbox-exec with network/write/fork denied.
"""
import json
from pathlib import Path
import subprocess
import sys
import time


_MACOS_PROFILE = '''(version 1)(allow default)(deny network*)(deny file-write*)
(deny file-read-data (subpath "/Users") (subpath "/private/tmp")
 (subpath "/private/var/folders"))(deny process-fork)'''

ALLOWED_MODULES = (
    're', 'copy', 'json', 'math', 'collections', 'itertools', 'functools',
    'statistics', 'decimal', 'fractions', 'heapq', 'bisect', 'operator',
    'string', 'enum',
)

WORKER = r'''
import ast, builtins, collections, contextlib, copy, io, json, math, re, resource, sys, traceback
import itertools, functools, statistics, decimal, fractions, heapq, bisect, operator, string, enum
resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
job = json.load(sys.stdin)
class PolicyError(Exception): pass
class ContractError(Exception): pass
class Capture(io.StringIO):
    def write(self, text):
        if self.tell() + len(text) > 65536:
            raise ContractError('Generated stdout exceeded 64 KiB')
        return super().write(text)
modules = {name: globals()[name] for name in __ALLOWED_MODULE_NAMES__}
def limited_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in modules:
        raise PolicyError('Unsupported import: ' + name)
    return modules[name]
unsafe = {'open','input','exec','eval','compile','breakpoint','help','exit','quit',
          'globals','getattr','setattr','delattr','vars'}
allowed = {k: v for k, v in vars(builtins).items() if not k.startswith('_') and k not in unsafe}
allowed['__import__'] = limited_import
allowed['__build_class__'] = builtins.__build_class__
def load(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(x.name not in modules for x in node.names):
            raise PolicyError('Unsupported import')
        if isinstance(node, ast.ImportFrom) and (node.module not in modules or node.level):
            raise PolicyError('Unsupported import')
        if isinstance(node, ast.Attribute) and node.attr.startswith('__'):
            raise PolicyError('Dunder attribute access')
        if isinstance(node, ast.Name) and (node.id in unsafe or (node.id.startswith('__') and node.id != '__import__')):
            raise PolicyError('Unsafe name: ' + node.id)
    namespace = {'__builtins__': allowed.copy(), '__name__': 'generated_world'}
    exec(compile(tree, '<generated-world>', 'exec'), namespace)
    return namespace
def check_json(value):
    json.dumps(value, allow_nan=False)
def check_belief(value):
    if value is not None and not isinstance(value, dict):
        raise ContractError('Belief must be None or a dictionary')
    check_json(value)
out = {}
capture = Capture()
phase = 'load_effective_program'
try:
    with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
        namespace = load(job['program'])
        if capture.getvalue():
            raise ContractError('Program loading produced output')
        belief = copy.deepcopy(job['belief'])
        check_belief(belief)
        if belief is None:
            phase = 'init_belief'
            belief = namespace['init_belief']()
            check_belief(belief)
        if belief is not None:
            phase = 'correct_belief'
            belief = namespace['correct_belief'](belief, job['observation_before'])
            check_belief(belief)
        out['belief_after_update'] = copy.deepcopy(belief)
        saved = copy.deepcopy(belief)
        if job['prediction_source'] == 'code':
            if belief is None:
                raise ContractError('Code prediction requested with uninitialized belief')
            phase = 'predict_belief'
            predicted = namespace['predict_belief'](copy.deepcopy(belief), job['action'])
            if predicted is None:
                raise ContractError('Code prediction returned None')
            check_json(predicted)
            out['predicted_belief'] = copy.deepcopy(predicted)
            phase = 'readout_observation'
            feedback = namespace['readout_observation'](predicted, job['action'])
            if not isinstance(feedback, str):
                raise ContractError('Readout must return a string')
            out['feedback'] = feedback
            if not feedback.strip():
                raise ContractError('Readout returned empty text')
        else:
            out['feedback'] = None
            out['prediction_execution'] = 'skipped_text_placeholder'
        out['saved_belief_unchanged_by_prediction'] = belief == saved
        if belief != saved:
            raise ContractError('Prediction mutated saved belief')
        out['status'] = 'passed'
except BaseException as error:
    out.update(status='sandbox_rejected' if isinstance(error, PolicyError) else 'failed',
               phase=phase, error_type=type(error).__name__, error=str(error),
               traceback=traceback.format_exc(limit=5))
out['captured_output'] = capture.getvalue()
print(json.dumps(out, ensure_ascii=False, allow_nan=False))
'''.replace('__ALLOWED_MODULE_NAMES__', repr(ALLOWED_MODULES))

_LINUX_ISOLATION = r'''
import ctypes
resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
lib = ctypes.CDLL(sys.argv[1], use_errno=True)
lib.seccomp_init.argtypes = [ctypes.c_uint32]
lib.seccomp_init.restype = ctypes.c_void_p
lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
lib.seccomp_rule_add.restype = ctypes.c_int
lib.seccomp_load.argtypes = [ctypes.c_void_p]
lib.seccomp_load.restype = ctypes.c_int
lib.seccomp_release.argtypes = [ctypes.c_void_p]
filter_ctx = lib.seccomp_init(0x00050000 | 1)  # EPERM
if not filter_ctx:
    raise RuntimeError('Cannot initialize execution isolation')
for syscall in ('read', 'write', 'close', 'fstat', 'lseek', 'brk', 'mmap',
                'munmap', 'mremap', 'mprotect', 'madvise', 'futex',
                'rt_sigaction', 'rt_sigprocmask', 'rt_sigreturn', 'sigaltstack',
                'clock_gettime', 'gettimeofday', 'getpid', 'gettid',
                'getrandom', 'sched_yield', 'exit', 'exit_group'):
    number = lib.seccomp_syscall_resolve_name(syscall.encode())
    if number >= 0 and lib.seccomp_rule_add(filter_ctx, 0x7fff0000, number, 0) != 0:
        raise RuntimeError('Cannot configure execution isolation')
if lib.seccomp_load(filter_ctx) != 0:
    raise RuntimeError('Cannot install execution isolation')
lib.seccomp_release(filter_ctx)
'''

_LINUX_WORKER = WORKER.replace(
    'resource.setrlimit(resource.RLIMIT_CPU, (3, 3))',
    'resource.setrlimit(resource.RLIMIT_CPU, (3, 3))\n' + _LINUX_ISOLATION,
    1,
)


def _mac_execute(job):
    identity = {k: job[k] for k in ('benchmark', 'source_line', 'reference', 'step', 'category', 'prediction_source') if k in job}
    started = time.monotonic()
    try:
        result = subprocess.run(
            ['/usr/bin/sandbox-exec', '-p', _MACOS_PROFILE, sys.executable, '-I', '-S', '-B', '-c', WORKER],
            input=json.dumps(job), text=True, capture_output=True, cwd='/', timeout=10,
            env={'PATH': '/usr/bin:/bin', 'LC_CTYPE': 'UTF-8'})
        if result.returncode:
            report = {'status': 'worker_failed', 'returncode': result.returncode, 'stderr': result.stderr[:4000]}
        else:
            report = json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        report = {'status': 'timeout', 'error': '10-second wall-time limit'}
    except (ValueError, OSError) as error:
        report = {'status': 'validator_error', 'error_type': type(error).__name__, 'error': str(error)}
    return {**identity, **report, 'elapsed_seconds': round(time.monotonic() - started, 4)}


def execute(job):
    if sys.platform == 'darwin':
        return _mac_execute(job)
    if sys.platform != 'linux':
        raise RuntimeError('No isolated WM executor for this platform')
    import ctypes.util
    packaged_library = Path(sys.prefix) / 'lib' / 'libseccomp.so.2'
    library = (
        str(packaged_library)
        if packaged_library.is_file()
        else (ctypes.util.find_library('seccomp') or 'libseccomp.so.2')
    )
    try:
        result = subprocess.run(
            [sys.executable, '-I', '-S', '-B', '-c', _LINUX_WORKER, library],
            input=json.dumps(job, allow_nan=False), text=True, capture_output=True,
            cwd='/', timeout=10, close_fds=True,
            env={'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'})
        if result.returncode:
            return dict(status='worker_failed', returncode=result.returncode,
                        error_type='IsolatedWorkerError', error=result.stderr[-2000:])
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        return dict(status='timeout', error_type='ExecutionTimeout')


def preflight():
    from rollout.prompts import SCAFFOLD
    report = execute(dict(program=SCAFFOLD, belief=None, observation_before=None,
                          action='look', prediction_source='text'))
    if report.get('status') != 'passed':
        raise RuntimeError('Isolated WM executor unavailable: ' + str(report))
