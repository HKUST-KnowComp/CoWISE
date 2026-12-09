"""Manage subprocesses that serve models and retrieval on loopback."""
from contextlib import contextmanager, nullcontext, suppress
import json
import os
import signal
import socket
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


@contextmanager
def running_service(command, *, env=None, log=None):
    with log.open('x') if log else nullcontext(None) as stream:
        process = subprocess.Popen(
            command, env=env, stdout=stream,
            stderr=subprocess.STDOUT if stream else None, start_new_session=True,
        )
        try:
            yield process
        finally:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    with suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def wait_for_json(url, *, process=None, log=None, timeout=1200):
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + timeout
    details = f' See {log}.' if log else ''
    while time.monotonic() < deadline:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f'Service exited with code {process.returncode}.{details}')
        try:
            with opener.open(url, timeout=5) as response:
                return json.load(response)
        except (URLError, TimeoutError) as error:
            if process is None:
                raise RuntimeError(f'Cannot reach {url}') from error
            time.sleep(2)
    raise TimeoutError(f'Service startup timed out at {url}.{details}')
