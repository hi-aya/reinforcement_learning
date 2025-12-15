import time
from env_gridworld import GridWorldEnv, ENV_CONFIG


class RandomAgent:
    def __init__(self, action_space):
        self.action_space = action_space

    def select_action(self, observation):
        return self.action_space.sample()


def run_episode(env: GridWorldEnv, agent: RandomAgent, max_steps: int = 100, render: bool = True):
    obs, info = env.reset()
    total_reward = 0.0

    for t in range(max_steps):
        if render:
            env.render()

        action = agent.select_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        obs = next_obs

        if terminated:
            print(f"Episode terminated (goal reached) at step {t+1}, total_reward={total_reward}")
            break

        if truncated:
            print(f"Episode truncated (time limit) at step {t+1}, total_reward={total_reward}")
            break

        time.sleep(0.2)

    return total_reward


if __name__ == "__main__":
    ENV_CONFIG["grid_size"] = (5, 5)
    ENV_CONFIG["start_pos"] = (0, 0)
    ENV_CONFIG["goal_pos"] = (4, 4)
    ENV_CONFIG["obstacles"] = [(1, 2), (3, 1)]
    ENV_CONFIG["max_steps"] = 200        
    ENV_CONFIG["step_penalty"] = -0.1
    ENV_CONFIG["goal_reward"] = 10.0
    env = GridWorldEnv(**ENV_CONFIG, render_mode="human")
    agent = RandomAgent(env.action_space)

    num_episodes = 5
    for ep in range(num_episodes):
        print(f"\n=== Episode {ep + 1} ===")
        run_episode(env, agent, max_steps=ENV_CONFIG["max_steps"], render=True)

    env.close()
