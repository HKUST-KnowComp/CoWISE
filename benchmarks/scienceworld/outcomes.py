"""ScienceWorld outcome adapter; simulator termination is not task success."""


class ScienceWorldOutcomeMixin:
    def step(self, llm_output):
        # The runner has already parsed the protocol into canonical Action: text.
        action = self.parse_action(llm_output)
        self.state.history.append({'role': 'assistant', 'content': llm_output})
        try:
            observation, _, done, info = self.env.step(action)
            raw_score = float(info['raw_score'])  # ETO scale: -1 failure, 1 full success.
            self.state.raw_score = raw_score
            self.state.reward = max(self.state.reward or 0.0, raw_score)
            success = raw_score >= 1.0
        except AssertionError:
            observation, done, success = 'Invalid action!', False, False
        observation = 'Observation: ' + observation
        self.state.history.append({'role': 'user', 'content': observation})
        self.state.steps += 1
        self.state.success = success
        self.state.finished = bool(done or success or self.state.steps >= self.max_steps)
        if success:
            self.state.terminate_reason = 'success'
        elif done:
            self.state.terminate_reason = 'environment_terminated_without_success'
        elif self.state.finished:
            self.state.terminate_reason = 'max_steps'
        return observation, self.state
