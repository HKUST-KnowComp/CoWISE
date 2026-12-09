"""Connect CoWISE rollout to the benchmark environments.

No reset/replay of the real simulator during internal revisions. Strict output
validity and recovered action execution are deliberately independent.
"""
from copy import deepcopy
import inspect
import re

from rollout.controller import Candidate, Situation


class ManagerEnvironment:
    """Wrap the existing ALFWorld/WebShop manager, preserving prompt policy."""
    def __init__(self, *, benchmark, manager, render, strict_projection, projection):
        self.benchmark, self.manager, self.render = benchmark, manager, render
        self.strict_projection, self.projection = strict_projection, projection
        reset = manager.reset
        self.observations, _ = reset() if not inspect.signature(reset).parameters else reset({})
        self.completed_steps = 0
        self.done = False
        self.last_outcome = {}

    def pools(self):
        return self.manager.envs.get_admissible_commands if self.benchmark == 'alfworld' else None

    def project(self, projection, raw):
        return projection([raw], self.pools()) if self.benchmark == 'alfworld' else projection([raw])

    def situation(self):
        observation = self.manager.pre_text_obs[0]
        return Situation(self.benchmark, self.manager.tasks[0], observation,
                         self.completed_steps, [{'role': 'user', 'content': self.render(self.observations['text'][0])}])

    def check_action(self, action):
        if not action or '\n' in action or '\r' in action:
            return 'Invalid format.'
        if self.benchmark == 'alfworld':
            if action.lower() not in {x.lower() for x in self.pools()[0]}:
                return 'Invalid action: choose an admissible action.'
        else:
            match = re.fullmatch(r'(search|click)\[([^\r\n]+)\]', action, re.I)
            if not match:
                return 'Invalid action format: expected search[query] or click[target].'
            if match[1].lower() == 'click':
                available = self.manager.envs.env.get_available_actions()
                if (match[2].lower() == 'search'
                        or match[2].lower() not in {str(x).lower() for x in available['clickables']}):
                    return 'Invalid action: click target is not available on this page.'
        # WebShop dispatch/page-state failures remain environment predictions.
        return None

    def parse_draft(self, raw):
        _, valid = self.project(self.strict_projection, raw)
        actions, _ = self.project(self.projection, raw)
        action = actions[0]
        return Candidate(raw, action, bool(valid[0]), self.check_action(action))

    def is_terminal(self, candidate):
        return False

    def execute(self, candidate):
        # The chosen replacement is an action, not a new draft with thinking.
        # Do not reparse a KEEP/REVISE envelope using the draft parser.
        original = self.manager.projection_f
        self.manager.projection_f = lambda *args: ([candidate.action], [int(candidate.format_valid)])
        try:
            self.observations, rewards, dones, infos = self.manager.step([candidate.raw])
        finally:
            self.manager.projection_f = original
        self.completed_steps += 1
        self.done = bool(dones[0])
        info = infos[0]
        self.last_outcome = dict(observation=self.manager.pre_text_obs[0],
                                 reward=float(rewards[0]), done=self.done,
                                 success=bool(info.get('won', False)),
                                 task_score=float(info.get('task_score', rewards[0])))
        return deepcopy(self.last_outcome)

    def reject(self, candidate):
        # Exhausted internal retries: one failed outer slot, no simulator call.
        # Preserve real observation/workspace. Show only an error reminder on
        # the next draft, not a fictitious real-environment transition.
        feedback = candidate.error or 'Invalid format.'
        prompt = self.observations['text'][0]
        marker = '\n\nPrevious attempt could not be executed:'
        self.observations['text'][0] = prompt.split(marker)[0] + marker + '\n' + feedback
        return dict(observation=feedback, reward=0.0, done=False, executed=False,
                    task_score=self.last_outcome.get('task_score', 0.0),
                    success=self.last_outcome.get('success', False))

    def close(self):
        self.manager.close()


class ScienceWorldEnvironment:
    def __init__(self, *, env, spec, max_input_tokens, count_tokens):
        from benchmarks.scienceworld.protocol import fit_scienceworld_single_turn_prompt
        self.fit = fit_scienceworld_single_turn_prompt
        self.env, self.spec = env, spec
        _, self.state = env.reset()
        self.reset_history = deepcopy(self.state.history)
        self.task = str(self.state.history[-1]['content'])
        self.trajectory = []
        self.observation = None  # Official ETO supplies task, not an initial look.
        self.completed_steps = 0
        self.max_input_tokens, self.count_tokens = max_input_tokens, count_tokens
        self.pending_error = None

    @property
    def done(self):
        return bool(self.state.finished)

    def situation(self):
        messages = self.fit(reset_messages=self.reset_history, spec=self.spec,
                            trajectory=self.trajectory, current_observation=self.observation,
                            max_input_tokens=self.max_input_tokens,
                            count_tokens=self.count_tokens)
        if self.pending_error:
            messages[0]['content'] += '\n\nPrevious attempt could not be executed:\n' + self.pending_error
        return Situation('scienceworld', self.task, self.observation, self.completed_steps, messages)

    def check_action(self, action):
        if not action or re.search(r'[\r\n<>]', action):
            return 'Invalid format.'
        # Do not infer task preconditions from private simulator state.
        return None

    def parse_draft(self, raw):
        from dataclasses import replace
        from benchmarks.scienceworld.protocol import parse_scienceworld_single_turn
        strict = parse_scienceworld_single_turn(raw, replace(self.spec, parser='default'))
        recovered = parse_scienceworld_single_turn(raw, self.spec)
        action = recovered.action if recovered.kind == 'action' else None
        # Unlike AW/WebShop the existing SW runtime does NOT execute arbitrary
        # suffixes. Keep its conservative recovery rather than inventing one.
        return Candidate(raw, action, strict.kind == 'action', self.check_action(action))

    def is_terminal(self, candidate):
        return False

    def execute(self, candidate):
        before = self.observation or self.task
        observation, self.state = self.env.step('Action: ' + candidate.action)
        self.state.history[-2]['content'] = candidate.raw
        self.trajectory.append(dict(observation=before, action=candidate.action,
                                    action_response=candidate.raw))
        self.observation = str(observation).removeprefix('Observation: ')
        self.completed_steps += 1
        self.pending_error = None
        return dict(observation=self.observation, reward=self.state.reward,
                    task_score=getattr(self.state, 'raw_score', None),
                    done=self.done, success=bool(self.state.success))

    def reject(self, candidate):
        self.pending_error = candidate.error or 'Invalid format.'
        return dict(observation=self.pending_error, reward=self.state.reward,
                    task_score=getattr(self.state, 'raw_score', None),
                    success=bool(self.state.success), done=False, executed=False)

    def close(self):
        from benchmarks.scienceworld.lifecycle import close_scienceworld_env
        close_scienceworld_env(self.env.env)


class HotpotQAEnvironment:
    """Joint-rollout bridge for the fixed HotpotQA retrieval episodes."""
    def __init__(self, *, task, spec, retriever, history_length):
        from benchmarks.hotpotqa.protocol import HotpotQAAdapter
        self.adapter = HotpotQAAdapter(task, spec, retriever)
        self.task = task
        self.history_length = history_length
        self.history = []
        self.observation = self.adapter.initial_observation
        self.completed_steps = 0
        self.done = False
        self.pending_error = None

    def situation(self):
        prompt = self.adapter.render(
            self.history, self.observation,
            retained=min(self.history_length, len(self.history)))
        if self.pending_error:
            prompt += '\n\nPrevious attempt could not be executed:\n' + self.pending_error
        return Situation('hotpotqa', self.task['question'], self.observation,
                         self.completed_steps, [{'role': 'user', 'content': prompt}])

    @staticmethod
    def _action(action):
        match = re.fullmatch(r'\s*(Search|Answer):[ \t]*(\S[^\r\n]*)\s*', action or '', re.I)
        return ({'kind': match[1].lower(), 'value': match[2].strip()} if match else None)

    def check_action(self, action):
        return None if self._action(action) else 'Invalid format: expected Search: query or Answer: answer.'

    def parse_draft(self, raw):
        from dataclasses import replace
        from benchmarks.hotpotqa.protocol import parse_action
        strict = parse_action(raw, replace(self.adapter.spec, parser='default'))
        recovered = self.adapter.parse(raw)
        parsed = recovered if recovered and recovered.get('kind') in ('search', 'answer') else None
        action = (parsed['kind'].title() + ': ' + parsed['value']) if parsed else None
        return Candidate(raw, action, strict is not None, self.check_action(action))

    def is_terminal(self, candidate):
        parsed = self._action(candidate.action)
        return bool(parsed and parsed['kind'] == 'answer')

    def execute(self, candidate):
        action = self._action(candidate.action)
        if action is None:
            raise ValueError('Cannot execute an invalid HotpotQA action')
        if action['kind'] == 'answer':
            metrics = self.adapter.score(action['value'])
            self.done = True
            self.pending_error = None
            return dict(observation=self.observation, answer=action['value'],
                        answer_em=float(metrics['em']), answer_f1=float(metrics['f1']),
                        reward=float(metrics['em']), task_score=float(metrics['f1']),
                        success=bool(metrics['em']), done=True)
        before = self.observation
        result = self.adapter.execute(action)
        if result.get('metadata', {}).get('status') == 'api_error':
            raise RuntimeError('HotpotQA retrieval failed: ' + str(result['metadata'].get('error')))
        self.history.append(dict(step=self.completed_steps + 1,
                                 observation_before=before,
                                 raw_model_output=candidate.raw,
                                 parsed_action=action,
                                 observation_after=result['observation']))
        self.observation = result['observation']
        self.completed_steps += 1
        self.pending_error = None
        return dict(observation=self.observation, retrieval=result.get('metadata', {}),
                    reward=0.0, task_score=0.0, success=False, done=False)

    def reject(self, candidate):
        self.pending_error = candidate.error or 'Invalid format.'
        return dict(observation=self.pending_error, reward=0.0, task_score=0.0,
                    success=False, done=False, executed=False)

    def close(self):
        self.adapter.retriever.close()


def create_environment(benchmark, job, config, family):
    """Use explicit existing eval config and an explicit job, never choose a split."""
    from pathlib import Path
    if benchmark == 'hotpotqa':
        from benchmarks.config import ProtocolSpec
        from benchmarks.hotpotqa.protocol import Retriever
        task = {'id': str(job['id']), 'question': str(job['question']),
                'answer': job.get('answer')}
        retriever = Retriever(config['retrieval_url'], config['retrieval_topk'],
                              timeout=config['retrieval_timeout'])
        try:
            return HotpotQAEnvironment(
                task=task,
                spec=ProtocolSpec(family, parser=config['parser_mode']),
                retriever=retriever,
                history_length=config['history_length'])
        except BaseException:
            retriever.close()
            raise
    if benchmark == 'webshop':
        from benchmarks.webshop import environment as runtime
        manager, strict = runtime.create_manager(job, config, family)
        render = runtime.prompted_plain_prompt if family == 'qwen3.5' else (lambda prompt: prompt)
        return ManagerEnvironment(benchmark=benchmark, manager=manager, render=render,
                                  strict_projection=strict, projection=manager.projection_f)
    if benchmark == 'alfworld':
        from omegaconf import OmegaConf
        from benchmarks.alfworld import environment as runtime
        manager_cls, official = runtime.load_verl_agent(Path(config['vendor_root']))
        strict = official if family == 'qwen2.5' else runtime.prompted_plain_projection
        mode = config['parser_mode']
        if mode == 'default':
            projection = strict
        elif mode == 'robust':
            def projection(outputs, pools):
                return runtime.robust_projection(
                    outputs, pools, strict, require_thinking=family == 'qwen2.5',
                    plain_reasoning=family == 'qwen3.5',
                )
        else:
            raise ValueError('Unknown ALFWorld parser_mode')
        episode = runtime.Episode(Path(config['data_root']), Path(config['base_config']),
                                  Path(job['game_file']), config['max_steps'],
                                  train_eval='train' if job['split'] == 'train' else runtime.SPLITS[job['split']][0])
        vector = runtime.SingleGameVector(episode, job['game_file'])
        manager = manager_cls(vector, projection, OmegaConf.create({'env': {'history_length': config['history_length']}}))
        try:
            return ManagerEnvironment(benchmark=benchmark, manager=manager,
                                      render=lambda prompt: runtime.render_thinking_prompt(prompt, family),
                                      strict_projection=strict, projection=projection)
        except BaseException:
            vector.close()
            raise
    if benchmark != 'scienceworld':
        raise ValueError('Unknown benchmark')
    # ETO uses relative data paths; the runner enters its configured checkout.
    from benchmarks.scienceworld import protocol as runtime
    runtime.install_unused_eto_import_stubs()
    from eval_agent.envs.sciworld_env import SciWorldEnv as ETOEnv
    from eval_agent.tasks.sciworld import SciWorldTask
    from eval_agent.utils.replace_sciworld_score import sciworld_monkey_patch
    from benchmarks.scienceworld.lifecycle import create_scienceworld_env, close_scienceworld_env
    from benchmarks.scienceworld.outcomes import ScienceWorldOutcomeMixin
    from scienceworld.constants import JAR_PATH
    from benchmarks.config import ProtocolSpec
    from rollout.tokenizer import load_tokenizer
    from rollout.context import make_hf_token_counter
    sciworld_monkey_patch()
    tasks, _ = SciWorldTask.load_tasks(job['split'], 1, 0)
    matched = [task for task in tasks if str(task.task_id) == str(job['task_id'])]
    if len(matched) != 1:
        raise ValueError('Explicit ScienceWorld task ID not uniquely found in split')
    task = matched[0]
    import json
    budget = json.loads(Path(config['task_max_steps_file']).read_text())[task.sub_task_name]
    if int(job['max_steps']) != int(budget):
        raise ValueError('ScienceWorld budget differs from official task limit')
    class Env(ScienceWorldOutcomeMixin, ETOEnv):
        pass
    env_config = dict(json.loads(Path(config['task_config']).read_text())['env_config'])
    # Use the JAR that matches the installed ScienceWorld Python package.
    env_config['env_jar_path'] = str(JAR_PATH)
    env_config['env'] = create_scienceworld_env('', serverPath=env_config['env_jar_path'], envStepLimit=200)
    try:
        tokenizer = load_tokenizer(config['tokenizer_path'])
        return ScienceWorldEnvironment(env=Env(task, **env_config),
                                       spec=ProtocolSpec(family, parser=config['parser_mode']),
                                       max_input_tokens=config['max_input_tokens'],
                                       count_tokens=make_hf_token_counter(tokenizer, enable_thinking=False))
    except BaseException:
        close_scienceworld_env(env_config['env'])
        raise
