"""Bảng giá trị hành động dùng chung cho Q-Learning và SARSA."""

from pathlib import Path

import numpy as np


class QTable:
    def __init__(self, n_states=16, n_actions=4):
        if n_states <= 0 or n_actions <= 0:
            raise ValueError("Số trạng thái và hành động phải dương.")
        self.n_states = n_states
        self.n_actions = n_actions
        self.values = np.zeros((n_states, n_actions), dtype=np.float64)

    def get(self, state, action) -> float:
        return float(self.values[state, action])

    def set(self, state, action, value) -> None:
        self.values[state, action] = value

    def max_value(self, state) -> float:
        return float(self.values[state].max())

    def best_action(self, state, rng=None) -> int:
        """Khi hòa, chọn chỉ số nhỏ nhất hoặc bốc thăm nếu có rng."""
        row = self.values[state]
        if rng is None:
            return int(row.argmax())
        candidates = np.flatnonzero(row == row.max())
        return int(rng.choice(candidates))

    def greedy_policy(self) -> np.ndarray:
        """Mỗi trạng thái nhận một hành động, phá hòa theo chỉ số nhỏ nhất."""
        return self.values.argmax(axis=1)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, values=self.values)

    def load(self, path) -> None:
        """Nạp vào bảng hiện tại, giữ nguyên bảng nếu kích thước sai."""
        with np.load(path, allow_pickle=False) as data:
            values = data["values"]
            if values.shape != self.values.shape:
                raise ValueError(f"Cần bảng {self.values.shape}, nhận {values.shape}.")
            self.values[:] = values
