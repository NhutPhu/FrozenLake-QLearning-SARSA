"""Cấu hình môi trường, siêu tham số thực nghiệm và sinh seed cho Lab 2."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ENV_ID = "FrozenLake-v1"
MAP_NAME = "4x4"
N_STATES = 16
N_ACTIONS = 4
ACTION_MEANINGS = ("Left", "Down", "Right", "Up")

SEEDS = (42, 43, 44, 45, 46, 47, 48, 49, 50, 51)
EPSILON_DECAY_SWEEP = (0.995, 0.999, 0.9995)
LEARNING_CURVE_WINDOW = 100


@dataclass(frozen=True)
class SeedBundle:
    agent_seed: int
    train_env_seed: int
    eval_env_seed: int


def derive_seeds(experiment_seed: int) -> SeedBundle:
    """Sinh 3 seed độc lập cho agent, môi trường huấn luyện và môi trường đánh giá."""
    children = np.random.SeedSequence(experiment_seed).spawn(3)
    return SeedBundle(
        *(int(c.generate_state(1, dtype=np.uint32)[0]) for c in children)
    )


@dataclass(frozen=True)
class EnvConfig:
    map_name: str = MAP_NAME
    is_slippery: bool = True


@dataclass(frozen=True)
class AgentConfig:
    algorithm: str = "q_learning"
    alpha: float = 0.1
    gamma: float = 0.99


@dataclass(frozen=True)
class TrainConfig:
    episodes: int = 15_000
    epsilon_start: float = 1.0
    epsilon_min: float = 0.01
    epsilon_decay: float = 0.9995


@dataclass(frozen=True)
class EvalConfig:
    num_episodes: int = 1_000


@dataclass(frozen=True)
class ExperimentConfig:
    env: EnvConfig
    agent: AgentConfig
    train: TrainConfig
    eval: EvalConfig
    experiment_seed: int = 42


ENV_CONFIGS: dict[str, ExperimentConfig] = {
    "deterministic": ExperimentConfig(
        env=EnvConfig(is_slippery=False),
        agent=AgentConfig(),
        train=TrainConfig(episodes=2_000, epsilon_decay=0.995),
        eval=EvalConfig(num_episodes=100),
    ),
    "stochastic": ExperimentConfig(
        env=EnvConfig(is_slippery=True),
        agent=AgentConfig(),
        train=TrainConfig(episodes=15_000, epsilon_decay=0.9995),
        eval=EvalConfig(num_episodes=1_000),
    ),
}
