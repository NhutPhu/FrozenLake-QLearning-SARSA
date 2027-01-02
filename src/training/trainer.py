"""M04: Huấn luyện đa seed cho Q-Learning và SARSA trên FrozenLake 4x4."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.agents.q_learning import QLearningAgent
from src.agents.q_table import QTable
from src.agents.sarsa import SARSAAgent
from src.config import ExperimentConfig, derive_seeds
from src.environment.frozen_lake import FrozenLakeEnv


@dataclass
class TrainResult:
    """Kết quả một lần huấn luyện cho một thuật toán và một seed."""

    config: ExperimentConfig
    q_table: QTable
    episode_rewards: np.ndarray
    episode_steps: np.ndarray
    episode_outcomes: list[str]
    epsilon_history: np.ndarray
    execution_time: float


class Trainer:
    """Thực thi vòng lặp huấn luyện tái lập cho Q-Learning và SARSA."""

    def __init__(self, env: FrozenLakeEnv, config: ExperimentConfig) -> None:
        self.env = env
        self.config = config
        self._info = env.info()

    def _build_agent(self, agent_seed: int) -> QLearningAgent | SARSAAgent:
        algorithm = self.config.agent.algorithm
        kwargs = {
            "n_states": self._info.n_states,
            "n_actions": self._info.n_actions,
            "alpha": self.config.agent.alpha,
            "gamma": self.config.agent.gamma,
            "seed": agent_seed,
        }
        if algorithm == "q_learning":
            return QLearningAgent(**kwargs)
        if algorithm == "sarsa":
            return SARSAAgent(**kwargs)
        raise ValueError(
            f"Thuật toán không hợp lệ: {algorithm!r}. Chỉ hỗ trợ 'q_learning' hoặc 'sarsa'."
        )

    def train(self, save_path: str | Path | None = None) -> TrainResult:
        """Huấn luyện agent theo config và tùy chọn lưu Q-table (.npz)."""
        train_cfg = self.config.train
        if train_cfg.episodes <= 0:
            raise ValueError("Số episodes huấn luyện phải dương.")

        output_path: Path | None = None
        if save_path is not None:
            output_path = Path(save_path)
            if output_path.suffix != ".npz":
                raise ValueError(
                    f"Đường dẫn lưu Q-table phải có đuôi '.npz': {output_path}"
                )

        seeds = derive_seeds(self.config.experiment_seed)
        agent = self._build_agent(seeds.agent_seed)
        is_sarsa = isinstance(agent, SARSAAgent)

        episodes = train_cfg.episodes
        episode_rewards = np.zeros(episodes, dtype=np.float64)
        episode_steps = np.zeros(episodes, dtype=np.int64)
        episode_outcomes: list[str] = []
        epsilon_history = np.zeros(episodes, dtype=np.float64)

        epsilon = train_cfg.epsilon_start
        start_time = time.perf_counter()

        for episode in range(episodes):
            # Chỉ cấp seed ở episode đầu để RNG môi trường tiếp tục tiến tự nhiên.
            reset_seed = seeds.train_env_seed if episode == 0 else None
            state, _ = self.env.reset(seed=reset_seed)
            epsilon_history[episode] = epsilon

            if is_sarsa:
                action = agent.select_action(state, epsilon, deterministic=False)

            total_reward = 0.0
            steps = 0
            while True:
                if not is_sarsa:
                    action = agent.select_action(state, epsilon, deterministic=False)

                next_state, reward, terminated, truncated, _ = self.env.step(action)
                total_reward += reward
                steps += 1

                if is_sarsa:
                    # Ngắt bootstrap khi terminated=True; giữ chọn next_action khi truncated=True.
                    next_action = (
                        0
                        if terminated
                        else agent.select_action(next_state, epsilon, deterministic=False)
                    )
                    agent.update(
                        state, action, reward, next_state, next_action, terminated
                    )
                    action = next_action
                else:
                    agent.update(state, action, reward, next_state, terminated)

                state = next_state
                if terminated or truncated:
                    outcome = self.env.classify_outcome(reward, terminated, truncated)
                    assert outcome is not None
                    episode_outcomes.append(outcome)
                    break

            episode_rewards[episode] = total_reward
            episode_steps[episode] = steps
            epsilon = max(train_cfg.epsilon_min, epsilon * train_cfg.epsilon_decay)

        execution_time = time.perf_counter() - start_time

        if output_path is not None:
            agent.save(output_path)

        return TrainResult(
            config=self.config,
            q_table=agent.q_table,
            episode_rewards=episode_rewards,
            episode_steps=episode_steps,
            episode_outcomes=episode_outcomes,
            epsilon_history=epsilon_history,
            execution_time=execution_time,
        )
