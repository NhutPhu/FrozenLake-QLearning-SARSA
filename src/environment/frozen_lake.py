"""M01: Wrapper gọn cho môi trường FrozenLake-v1 (4x4) của Gymnasium."""

from __future__ import annotations

from dataclasses import dataclass

import gymnasium as gym

from src.config import ACTION_MEANINGS, ENV_ID, EnvConfig


@dataclass(frozen=True)
class EnvInfo:
    env_id: str
    map_name: str
    is_slippery: bool
    n_states: int
    n_actions: int
    action_meanings: tuple[str, ...]
    grid_desc: tuple[str, ...]
    max_steps: int


class FrozenLakeEnv:
    def __init__(
        self,
        is_slippery: bool = True,
        map_name: str = "4x4",
        render_mode: str | None = None,
    ) -> None:
        self._env = gym.make(
            ENV_ID,
            map_name=map_name,
            is_slippery=is_slippery,
            render_mode=render_mode,
        )
        self._info = EnvInfo(
            env_id=ENV_ID,
            map_name=map_name,
            is_slippery=is_slippery,
            n_states=int(self._env.observation_space.n),
            n_actions=int(self._env.action_space.n),
            action_meanings=ACTION_MEANINGS,
            grid_desc=tuple(
                "".join(c.decode("utf-8") for c in row)
                for row in self._env.unwrapped.desc
            ),
            max_steps=int(self._env.spec.max_episode_steps),
        )

    @classmethod
    def from_config(
        cls, config: EnvConfig, render_mode: str | None = None
    ) -> FrozenLakeEnv:
        return cls(config.is_slippery, config.map_name, render_mode)

    def reset(self, seed: int | None = None) -> tuple[int, dict]:
        if seed is not None:
            self._env.action_space.seed(seed)
        state, info = self._env.reset(seed=seed)
        return int(state), info

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        next_state, reward, terminated, truncated, info = self._env.step(int(action))
        return int(next_state), float(reward), bool(terminated), bool(truncated), info

    def sample_action(self) -> int:
        return int(self._env.action_space.sample())

    @staticmethod
    def classify_outcome(reward: float, terminated: bool, truncated: bool) -> str | None:
        if terminated:
            return "goal" if reward > 0 else "hole"
        return "timeout" if truncated else None

    def info(self) -> EnvInfo:
        return self._info

    def close(self) -> None:
        self._env.close()

    def __enter__(self) -> FrozenLakeEnv:
        return self

    def __exit__(self, *args) -> None:
        self.close()
