import numpy as np
from env import MiniRacer

EPISODES = 200   # number of games
STEPS = 250      # steps per game


class RandomDriver:
    """Like the paper: random actions (smoothed, so the car actually moves)."""
    def __init__(self, rng):
        self.rng = rng
        self.steer = 0.0

    def act(self, env):
        self.steer = float(np.clip(self.steer + self.rng.normal(0, 0.35), -1, 1))
        gas = float(self.rng.uniform(0.2, 1.0))
        brake = float(self.rng.uniform(0, 1)) if self.rng.random() < 0.08 else 0.0
        return np.array([self.steer, gas, brake], np.float32)


class SloppyPilot:
    """Aims at a point 10 units ahead on the road, with wobbly hands."""
    def __init__(self, rng):
        self.rng = rng
        self.noise = 0.0

    def act(self, env):
        _, i = env.tree.query(env.pos)                       # nearest road point
        target = env.track[(i + 40) % len(env.track)]        # a point further along
        want = np.arctan2(target[1] - env.pos[1], target[0] - env.pos[0])
        err = (want - env.heading + np.pi) % (2 * np.pi) - np.pi   # angle to turn, -pi..pi
        self.noise = 0.9 * self.noise + self.rng.normal(0, 0.25)   # wobble that drifts slowly
        steer = float(np.clip(-2.5 * err + self.noise, -1, 1))
        gas = float(np.clip(self.rng.normal(0.6, 0.3), 0, 1))
        brake = 0.6 if self.rng.random() < 0.04 else 0.0
        return np.array([steer, gas, brake], np.float32)


rng = np.random.default_rng(123)
frames = np.zeros((EPISODES, STEPS + 1, 64, 64, 3), np.uint8)
actions = np.zeros((EPISODES, STEPS, 3), np.float32)

for e in range(EPISODES):
    env = MiniRacer(seed=1000 + e)                           # a new track every game
    driver = RandomDriver(rng) if e % 2 == 0 else SloppyPilot(rng)
    frames[e, 0] = env.reset()
    for t in range(STEPS):
        a = driver.act(env)
        frames[e, t + 1], _ = env.step(a)
        actions[e, t] = a
    if e % 20 == 0:
        print(f"episode {e}/{EPISODES}")

np.savez_compressed("data/rollouts.npz", frames=frames, actions=actions)
print("saved", frames.shape, actions.shape)