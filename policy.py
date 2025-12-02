import math
import random

class Policy:
    def select_action(self) -> bool:
        """Return True (= arm 1) or False (= arm 0)."""
        raise NotImplementedError

    def record(self, reward: float):
        """Called by environment after pulling the action returned from select_action()."""
        raise NotImplementedError


# ──────────────────────────────────────────────────────────────────
# ε–GREEDY
# ──────────────────────────────────────────────────────────────────

class EpsilonGreedy(Policy):
    def __init__(self, epsilon: float):
        self.epsilon = epsilon
        self.history = []  # list of (action, reward)

    def select_action(self) -> bool:
        if random.random() < self.epsilon:
            return random.choice([False, True])
        # exploit: pick best empirical mean
        true_rewards  = [r for a, r in self.history if a is True]
        false_rewards = [r for a, r in self.history if a is False]
        avg_true  = sum(true_rewards)  / len(true_rewards)  if true_rewards  else 0.0
        avg_false = sum(false_rewards) / len(false_rewards) if false_rewards else 0.0
        return avg_true >= avg_false  # tie → True

    def record(self, reward: float):
        self.history.append((self.history and self.history[-1][0], reward))


# ──────────────────────────────────────────────────────────────────
# UCB1  (two-armed bernoulli)
# ──────────────────────────────────────────────────────────────────

class UCB1(Policy):
    def __init__(self):
        self.history = []  # list of (action, reward)
        self.count = {False: 0, True: 0}
        self.sum_rewards = {False: 0.0, True: 0.0}

    def select_action(self) -> bool:
        # force-initialize each arm once
        if self.count[False] == 0:
            return False
        if self.count[True] == 0:
            return True

        t = len(self.history)
        def ucb(a):
            mean = self.sum_rewards[a] / self.count[a]
            bonus = math.sqrt(2 * math.log(t) / self.count[a])
            return mean + bonus

        return max([False, True], key=ucb)

    def record(self, reward: float):
        action = self.history[-1][0] if self.history else None
        # but safer: last selection is implicit — we reselect before record
        # so assume environment calls record() *immediately* after select_action()
        action = action if action is not None else False
        self.history.append((action, reward))
        self.count[action] += 1
        self.sum_rewards[action] += reward


# ──────────────────────────────────────────────────────────────────
# HIGH-CONFIDENCE ELIMINATION (two-arm only)
# ──────────────────────────────────────────────────────────────────

class HighConfidenceElimination(Policy):
    def __init__(self, delta=0.01):
        self.delta = delta
        self.history = []
        self.alive = {False: True, True: True}
        self.count = {False: 0, True: 0}
        self.sum_rewards = {False: 0.0, True: 0.0}

    def _radius(self, a):
        #  empirical confidence radius from Hoeffding
        if self.count[a] == 0: return float('inf')
        return math.sqrt((2 * math.log(1/self.delta)) / self.count[a])

    def select_action(self) -> bool:
        # explore alive arms round-robin style
        for a in [False, True]:
            if self.alive[a] and self.count[a] == 0:
                return a

        # eliminate arms whose UCB < other’s LCB
        means = {a: self.sum_rewards[a]/self.count[a] for a in [False, True]}
        lo = {a: means[a] - self._radius(a) for a in [False, True]}
        hi = {a: means[a] + self._radius(a) for a in [False, True]}

        if self.alive[False] and self.alive[True]:
            if hi[False] < lo[True]:
                self.alive[False] = False
            elif hi[True] < lo[False]:
                self.alive[True] = False

        # pick alive arm with larger optimistic bound
        alive_arms = [a for a in [False, True] if self.alive[a]]
        return max(alive_arms, key=lambda a: hi[a])

    def record(self, reward: float):
        action = self.history[-1][0] if self.history else False
        self.history.append((action, reward))
        self.count[action] += 1
        self.sum_rewards[action] += reward
