"""Owned environment subprocess, reused between rollouts and always closed."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import selectors
import subprocess

from .simulation import Candidate, Situation


class EnvironmentProcess:
    def __init__(self, python, log_path, timeout=180):
        from benchmarks.config import ensure_java_home

        ensure_java_home()
        project = Path(__file__).resolve().parents[1]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES='',
            PYTHONPATH=str(project),
        )
        self.log = open(log_path, 'a')
        self.process = subprocess.Popen(
            [python, '-u', '-m', 'joint_rl.environment_worker'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            env=env,
            cwd=project,
            start_new_session=True,
        )
        self.timeout = timeout
        self.done = False
        # Agent steps count every finalized outer action, including one that
        # an authoritative precheck rejects before the simulator is called.
        self.completed_steps = 0
        self.real_environment_steps = 0

    def call(self, method, **kwargs):
        if self.process.poll() is not None:
            raise RuntimeError('Owned environment process exited')
        self.process.stdin.write(json.dumps(
            dict(method=method, **kwargs),
            allow_nan=False,
        ) + '\n')
        self.process.stdin.flush()
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(self.timeout):
                self.shutdown()
                raise TimeoutError('Environment RPC timed out; worker was stopped')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Environment worker closed its protocol stream')
        response = json.loads(line)
        if not response['ok']:
            raise RuntimeError(response['error_type'] + ': ' + response['error'])
        return response['result']

    def reset(self, config, job):
        result = self.call('reset', config=config, job=job)
        self.done = result['done']
        self.completed_steps = 0
        self.real_environment_steps = result['completed_steps']

    def situation(self):
        situation = Situation(**self.call('situation'))
        situation.completed_steps = self.completed_steps
        return situation

    def parse_draft(self, raw):
        return Candidate(**self.call('parse_draft', arg=raw))

    def check_action(self, action):
        return self.call('check_action', arg=action)

    def is_terminal(self, candidate):
        return self.call('is_terminal', arg=asdict(candidate))

    def _step(self, method, candidate):
        result = self.call(
            method,
            arg=asdict(candidate),
            agent_step=self.completed_steps + 1,
        )
        self.done = result['done']
        self.completed_steps += 1
        self.real_environment_steps = result['completed_steps']
        return result['outcome']

    def execute(self, candidate):
        return self._step('execute', candidate)

    def reject(self, candidate):
        return self._step('reject', candidate)

    def close(self):
        self.call('close')

    def shutdown(self):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            import signal

            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=3)
        if self.process.stdout:
            self.process.stdout.close()
        self.log.close()
