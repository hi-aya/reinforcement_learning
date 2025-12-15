import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt

ENV_CONFIG = {
    "grid_size": (5, 5),        
    "start_pos": (0, 0),
    "goal_pos": (4, 4),
    "obstacles": [(1, 2), (3, 1)],
    "max_steps": 100,
    "step_penalty": -1.0,
    "goal_reward": 10.0,
}


class GridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(
        self,
        grid_size=(5, 5),
        start_pos=(0, 0),
        goal_pos=(4, 4),
        obstacles=(),
        max_steps=100,
        step_penalty=-1.0,
        goal_reward=10.0,
        render_mode=None,
    ):
        super().__init__()

        self.grid_height, self.grid_width = grid_size
        self.start_pos = np.array(start_pos, dtype=int)
        self.goal_pos = np.array(goal_pos, dtype=int)
        self.obstacles = {tuple(o) for o in obstacles}
        self.max_steps = int(max_steps)
        self.step_penalty = float(step_penalty)
        self.goal_reward = float(goal_reward)

        self.render_mode = render_mode

        self.observation_space = spaces.Discrete(self.grid_height * self.grid_width)
        self.action_space = spaces.Discrete(4)

        self.agent_pos = self.start_pos.copy()
        self.current_step = 0
        self.fig = None
        self.ax = None

    def _pos_to_state(self, pos: np.ndarray) -> int:
        return int(pos[0] * self.grid_width + pos[1])

    def _state_to_pos(self, state: int) -> np.ndarray:
        row = state // self.grid_width
        col = state % self.grid_width
        return np.array([row, col], dtype=int)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = self.start_pos.copy()
        self.current_step = 0

        obs = self._pos_to_state(self.agent_pos)
        info = {}
        return obs, info

    def step(self, action):
        self.current_step += 1

        delta = {
            0: np.array([-1, 0]),  
            1: np.array([0, 1]),   
            2: np.array([1, 0]),   
            3: np.array([0, -1]),  
        }[int(action)]

        new_pos = self.agent_pos + delta

        new_pos[0] = np.clip(new_pos[0], 0, self.grid_height - 1)
        new_pos[1] = np.clip(new_pos[1], 0, self.grid_width - 1)

        if tuple(new_pos) in self.obstacles:
            new_pos = self.agent_pos.copy()

        self.agent_pos = new_pos

        reward = self.step_penalty
        terminated = False
        truncated = False

        if np.array_equal(self.agent_pos, self.goal_pos):
            reward = self.goal_reward
            terminated = True

        if self.current_step >= self.max_steps:
            truncated = True

        obs = self._pos_to_state(self.agent_pos)
        info = {}

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def render(self):
        grid = np.zeros((self.grid_height, self.grid_width))

        for (r, c) in self.obstacles:
            grid[r, c] = -1
        grid[self.goal_pos[0], self.goal_pos[1]] = 2

        grid[self.agent_pos[0], self.agent_pos[1]] = 1

        if self.fig is None or self.ax is None:
            self.fig, self.ax = plt.subplots()

        self.ax.clear()
        im = self.ax.imshow(grid, vmin=-1, vmax=2, origin="upper")

        self.ax.set_xticks(np.arange(-0.5, self.grid_width, 1), minor=True)
        self.ax.set_yticks(np.arange(-0.5, self.grid_height, 1), minor=True)
        self.ax.grid(which="minor", linestyle="-", linewidth=1, color="black")
        self.ax.set_xticks([])
        self.ax.set_yticks([])

        self.ax.set_title("GridWorld (agent=1, goal=2, obstacles=-1)")
        plt.pause(0.01)

        return im

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig = None
            self.ax = None
