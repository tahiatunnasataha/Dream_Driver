import numpy as np
import torch
from env import MiniRacer
from models import ConvVAE, MDNRNN

vae = ConvVAE(); vae.load_state_dict(torch.load("data/vae.pt")); vae.eval()
rnn = MDNRNN(); rnn.load_state_dict(torch.load("data/mdnrnn.pt")); rnn.eval()
W = torch.tensor(np.load("data/controller.npy"), dtype=torch.float32)
rng = np.random.default_rng(0)


def autopilot(env):
    _, i = env.tree.query(env.pos)
    target = env.track[(i + 40) % len(env.track)]
    want = np.arctan2(target[1] - env.pos[1], target[0] - env.pos[0])
    err = (want - env.heading + np.pi) % (2 * np.pi) - np.pi
    return float(np.clip(-2.5 * err, -1, 1))


DRIVERS = {
    "ghost (trained in dream)": lambda env, z, h: float(torch.tanh(W @ torch.cat([z, h, torch.ones(1)]))),
    "go straight":              lambda env, z, h: 0.0,
    "random":                   lambda env, z, h: float(rng.uniform(-1, 1)),
    "autopilot (cheats)":       lambda env, z, h: autopilot(env),
}


@torch.no_grad()
def drive(policy, seed, steps=300):
    env = MiniRacer(seed=seed)
    frame, state, h, on_road = env.reset(), None, torch.zeros(256), 0
    for t in range(steps):
        x = torch.from_numpy(frame).permute(2, 0, 1)[None].float() / 255
        z = vae.encode(x)[0][0]                                   # the eyes look at the REAL frame
        steer = policy(env, z, h)
        a = [steer, 0.5, 0.0]
        _, _, _, state = rnn(z.view(1, 1, -1), torch.tensor(a).view(1, 1, -1), state)
        h = state[0][0, 0]                                        # the memory keeps updating, like in the dream
        frame, offroad = env.step(a)
        on_road += not offroad
    return on_road / steps


for name, policy in DRIVERS.items():
    scores = [drive(policy, seed) for seed in range(7, 27)]     # 20 unseen tracks
    print(f"{name:26s} on the road {100 * np.mean(scores):5.1f}% of the time")