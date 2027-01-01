"""M02: Triển khai thuật toán Q-Learning (Off-policy TD Control)."""

from __future__ import annotations

from .base_agent import BaseAgent


class QLearningAgent(BaseAgent):
    """Agent học tăng cường Off-policy cập nhật theo giá trị hành động tối ưu kế tiếp."""

    def compute_td_target(
        self,
        reward: float,
        next_state: int,
        terminated: bool,
    ) -> float:
        """Tính TD target; ngắt bootstrap khi terminated=True, giữ khi truncated=True."""
        if terminated:
            return float(reward)
        return float(reward + self.gamma * self.q_table.max_value(next_state))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
    ) -> float:
        """Cập nhật Q(s, a) theo công thức Q-Learning và trả về TD error."""
        current_q = self.q_table.get(state, action)
        td_target = self.compute_td_target(reward, next_state, terminated)
        td_error = td_target - current_q
        self.q_table.set(state, action, current_q + self.alpha * td_error)
        return float(td_error)
