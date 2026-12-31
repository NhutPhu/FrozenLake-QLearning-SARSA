"""Phần chọn hành động và quản lý bảng Q dùng chung cho hai agent."""

import numpy as np

from .q_table import QTable


class BaseAgent:
    def __init__(self, n_states=16, n_actions=4, alpha=0.1, gamma=0.99, seed=None):
        self.n_states = n_states
        self.n_actions = n_actions
        self.alpha = alpha
        self.gamma = gamma
        self.q_table = QTable(n_states, n_actions)
        self.rng = np.random.default_rng(seed)

    def select_action(self, state, epsilon, deterministic=False) -> int:
        """Đánh giá luôn chọn greedy xác định. Huấn luyện dùng epsilon-greedy."""
        if not 0 <= epsilon <= 1:
            raise ValueError("epsilon phải nằm trong đoạn [0, 1].")
        if deterministic:
            return self.q_table.best_action(state)

        # Khám phá trong toàn bộ tập hành động.
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_actions))

        # Khai thác vẫn cần phá hòa ngẫu nhiên, kể cả khi epsilon = 0.
        return self.q_table.best_action(state, rng=self.rng)

    def save(self, path) -> None:
        self.q_table.save(path)

    def load(self, path) -> None:
        self.q_table.load(path)
