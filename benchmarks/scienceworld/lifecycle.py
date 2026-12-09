"""Own and reap the JVM created for each ScienceWorld environment."""
from importlib import import_module
import subprocess
import threading

_CREATE_LOCK = threading.RLock()


def _reap(process):
    # Py4J's --die-on-broken-pipe main thread outlives gateway.shutdown().
    # Closing our launch pipe lets that thread exit without touching other JVMs.
    if process.stdin is not None and not process.stdin.closed:
        try:
            process.stdin.close()
        except OSError:
            pass
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)


def create_scienceworld_env(*args, **kwargs):
    module = import_module('scienceworld.scienceworld')
    children = []
    with _CREATE_LOCK:
        launch = module.launch_gateway

        def owned_launch(*launch_args, **launch_kwargs):
            launch_kwargs['return_proc'] = True
            port, process = launch(*launch_args, **launch_kwargs)
            children.append(process)
            return port

        module.launch_gateway = owned_launch
        try:
            env = module.ScienceWorldEnv(*args, **kwargs)
            if len(children) != 1:
                raise RuntimeError('Expected exactly one owned ScienceWorld JVM')
            env._cowise_java_process = children[0]
            return env
        except BaseException:
            for process in children:
                _reap(process)
            raise
        finally:
            module.launch_gateway = launch


def close_scienceworld_env(env):
    process = env._cowise_java_process
    if getattr(env, '_cowise_closed', False):
        return
    try:
        env._gateway.shutdown()
    finally:
        _reap(process)
        env._cowise_closed = True
