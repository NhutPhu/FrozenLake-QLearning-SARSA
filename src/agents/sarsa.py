"""M03: Triển khai thuật toán SARSA (On-policy TD Control)."""

from __future__ import annotations

from .base_agent import BaseAgent


class SARSAAgent(BaseAgent):
    """Agent học tăng cường On-policy cập nhật theo hành động thực tế kế tiếp."""

    def compute_td_target(
        self,
        reward: float,
        next_state: int,
        next_action: int,
        terminated: bool,
    ) -> float:
        """Tính TD target theo next_action; ngắt bootstrap khi terminated=True."""
        if terminated:
            return float(reward)
        next_q = self.q_table.get(next_state, next_action)
        return float(reward + self.gamma * next_q)

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        next_action: int,
        terminated: bool,
    ) -> float:
        """Cập nhật Q(s, a) theo công thức SARSA và trả về TD error."""
        current_q = self.q_table.get(state, action)
        td_target = self.compute_td_target(
            reward, next_state, next_action, terminated
        )
        td_error = td_target - current_q
        self.q_table.set(state, action, current_q + self.alpha * td_error)
        return float(td_error)
