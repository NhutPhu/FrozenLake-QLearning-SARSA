"""M05: Đánh giá policy đã huấn luyện trên FrozenLake."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.agents.q_table import QTable
from src.environment.frozen_lake import FrozenLakeEnv


@dataclass
class EvalResult:
    """Kết quả đánh giá một thuật toán trên một experiment seed."""

    algorithm: str
    is_slippery: bool
    experiment_seed: int
    num_episodes: int
    success_rate: float
    hole_rate: float
    timeout_rate: float
    avg_steps_success: float
    episode_rewards: np.ndarray
    episode_steps: np.ndarray
    episode_outcomes: list[str]


@dataclass
class ComparisonSummary:
    """Tổng hợp kết quả đánh giá qua nhiều seeds."""

    algorithm: str
    is_slippery: bool
    mean_success_rate: float
    std_success_rate: float
    min_success_rate: float
    hole_rate: float
    timeout_rate: float
    seeds_reaching_goal: int
    mean_avg_steps_success: float
    per_seed_results: list[EvalResult]

    @classmethod
    def from_results(cls, results: list[EvalResult]) -> ComparisonSummary:
        """Tính các chỉ số tổng hợp từ kết quả của nhiều seeds."""
        if not results:
            raise ValueError("Danh sách kết quả không được rỗng.")

        algorithm = results[0].algorithm
        is_slippery = results[0].is_slippery

        for result in results:
            if result.algorithm != algorithm:
                raise ValueError("Các kết quả phải thuộc cùng một thuật toán.")

            if result.is_slippery != is_slippery:
                raise ValueError("Các kết quả phải thuộc cùng chế độ môi trường.")

        success_rates = np.array(
            [result.success_rate for result in results]
        )
        hole_rates = np.array(
            [result.hole_rate for result in results]
        )
        timeout_rates = np.array(
            [result.timeout_rate for result in results]
        )

        successful_steps = [
            result.avg_steps_success
            for result in results
            if np.isfinite(result.avg_steps_success)
        ]

        if successful_steps:
            mean_avg_steps_success = float(np.mean(successful_steps))
        else:
            mean_avg_steps_success = float("nan")

        return cls(
            algorithm=algorithm,
            is_slippery=is_slippery,
            mean_success_rate=float(np.mean(success_rates)),
            std_success_rate=float(np.std(success_rates)),
            min_success_rate=float(np.min(success_rates)),
            hole_rate=float(np.mean(hole_rates)),
            timeout_rate=float(np.mean(timeout_rates)),
            seeds_reaching_goal=int(np.sum(success_rates > 0)),
            mean_avg_steps_success=mean_avg_steps_success,
            per_seed_results=results,
        )


class PolicyEvaluator:
    """Đánh giá policy tham lam từ Q-table đã huấn luyện."""

    def __init__(
        self,
        env: FrozenLakeEnv,
        num_episodes: int = 1_000,
        eval_env_seed: int | None = None,
    ) -> None:
        if num_episodes <= 0:
            raise ValueError("num_episodes phải lớn hơn 0.")

        self.env = env
        self.num_episodes = num_episodes
        self.eval_env_seed = eval_env_seed

    def evaluate(
        self,
        q_table: QTable,
        algorithm: str,
        experiment_seed: int,
    ) -> EvalResult:
        """Đánh giá Q-table và tính các chỉ số của policy."""
        episode_rewards = np.zeros(self.num_episodes, dtype=np.float64)
        episode_steps = np.zeros(self.num_episodes, dtype=np.int64)
        episode_outcomes = []

        for episode in range(self.num_episodes):
            if episode == 0:
                state, _ = self.env.reset(seed=self.eval_env_seed)
            else:
                state, _ = self.env.reset()

            total_reward = 0.0
            steps = 0

            while True:
                # Policy greedy: epsilon = 0, chọn action ổn định khi hòa Q-value.
                action = q_table.best_action(state)

                next_state, reward, terminated, truncated, _ = self.env.step(action)

                total_reward += reward
                steps += 1
                state = next_state

                if terminated or truncated:
                    outcome = self.env.classify_outcome(
                        reward, terminated, truncated
                    )
                    assert outcome is not None
                    episode_outcomes.append(outcome)
                    break

            episode_rewards[episode] = total_reward
            episode_steps[episode] = steps

        success_count = episode_outcomes.count("goal")
        hole_count = episode_outcomes.count("hole")
        timeout_count = episode_outcomes.count("timeout")

        successful_steps = [
            episode_steps[i]
            for i in range(self.num_episodes)
            if episode_outcomes[i] == "goal"
        ]

        if successful_steps:
            avg_steps_success = float(np.mean(successful_steps))
        else:
            avg_steps_success = float("nan")

        return EvalResult(
            algorithm=algorithm,
            is_slippery=self.env.info().is_slippery,
            experiment_seed=experiment_seed,
            num_episodes=self.num_episodes,
            success_rate=success_count / self.num_episodes,
            hole_rate=hole_count / self.num_episodes,
            timeout_rate=timeout_count / self.num_episodes,
            avg_steps_success=avg_steps_success,
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            episode_outcomes=episode_outcomes,
        )
