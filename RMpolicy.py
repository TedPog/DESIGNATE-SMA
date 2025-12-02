import random

class RegretMatchingPolicy:

    def __init__(self):
        '''

        '''
        self.regret_sum = [0.0, 0.0]  # [dont_scroll, do_scroll]
        self.action_count = [0, 0]
        self.reward_history = [[], []]

    def update(self, last_action, actual_reward):
        for a in [0, 1]:
            expected_reward = self.get_expected_reward(a)
            regret = expected_reward - actual_reward
            if regret > 0:
                self.regret_sum[a] += regret

        self.action_count[last_action] += 1
        self.reward_history[last_action].append(actual_reward)

    def get_expected_reward(self, action):
        history = self.reward_history[action]
        return sum(history) / len(history) if history else 0.0

    def select_action(self):
        total_regret = sum(r for r in self.regret_sum if r > 0)
        if total_regret > 0:
            prob_do_scroll = self.regret_sum[1] / total_regret
        else:
            prob_do_scroll = 0.5
        return 1 if random.random() < prob_do_scroll else 0