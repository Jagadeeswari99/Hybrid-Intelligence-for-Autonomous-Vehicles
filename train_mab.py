# scripts/train_mab.py
import gymnasium as gym
from stable_baselines3 import PPO

# ✅ Define AI Decision Environment
class MultiArmedBanditEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(low=-1, high=1, shape=(3,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(3)
        self.state = np.random.uniform(-1, 1, (3,))
    
    def step(self, action):
        reward = -abs(action - np.random.choice([0, 1, 2]))
        self.state = np.random.uniform(-1, 1, (3,))
        done = np.random.rand() < 0.01
        return self.state, reward, done, {}

    def reset(self):
        self.state = np.random.uniform(-1, 1, (3,))
        return self.state

# ✅ Train Model
env = MultiArmedBanditEnv()
agent = PPO("MlpPolicy", env, verbose=1)
agent.learn(total_timesteps=10000)

# ✅ Save Model
agent.save("models/mab_model.zip")
print("✅ AI Decision Model Trained & Saved!")
