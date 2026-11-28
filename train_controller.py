import math, time
import numpy as np
import torch
import cma
from models import ConvVAE, MDNRNN

vae = ConvVAE(); vae.load_state_dict(torch.load("data/vae.pt")); vae.eval()
rnn = MDNRNN(); rnn.load_state_dict(torch.load("data/mdnrnn.pt")); rnn.eval()

N_PARAMS = 32 + 256 + 1       # weights for z, weights for h, one bias
POP = 16                      # driver variations per generation
STARTS = 4                    # dream episodes per driver (same 4 starts for everyone in a generation)
STEPS = 40                    # short dreams: the dream is reliable for ~25 steps
TAU = 1.15                    # the paper's temperature
GENERATIONS = 60

# starting points: real pictures from the pilot games (odd games, car on the road)
mu = np.load("data/latents.npz")["mu"]
start_pool = torch.tensor(mu[1::2, 5:200:15].reshape(-1, 32))   # ~1,300 real starting scenes

# the ring of pixels around the car (rows 40-52, columns 25-38), minus the car itself
ring = torch.zeros(64, 64, dtype=torch.bool)
ring[40:53, 25:39] = True
ring[44:51, 30:34] = False


def reward(img):
    """Fraction of grey road pixels around the car, for a batch of dream pictures (B, 3, 64, 64)."""
    r, g, b = img[:, 0], img[:, 1], img[:, 2]
    grey = ((r - g).abs() < 0.1) & ((g - b).abs() < 0.1) & (g < 0.6)
    return (grey & ring).sum(dim=(1, 2)).float() / ring.sum()


@torch.no_grad()
def evaluate(solutions, starts, seed):
    """Run all drivers x all starts as ONE batch inside the dream. Returns each driver's average reward."""
    P, R = len(solutions), len(starts)
    W = torch.tensor(np.array(solutions), dtype=torch.float32).repeat_interleave(R, 0)   # (P*R, 289)
    z = starts.repeat(P, 1)                                                                # (P*R, 32)
    B = P * R
    h, state = torch.zeros(B, 256), None
    total = torch.zeros(B)
    gen = torch.Generator().manual_seed(seed)          # same dream luck for every driver (fair comparison)
    for t in range(STEPS):
        feat = torch.cat([z, h, torch.ones(B, 1)], dim=1)
        steer = torch.tanh((W * feat).sum(dim=1))                      # the controller: one line!
        a = torch.stack([steer, torch.full_like(steer, 0.5), torch.zeros_like(steer)], dim=1)
        logits, m, ls, state = rnn(z[:, None], a[:, None], state)
        h = state[0][0]                                                # memory after this step
        pi = torch.softmax(logits[:, 0] / TAU, dim=-1)                 # (B, 32, 5)
        k = torch.multinomial(pi.reshape(-1, 5), 1, generator=gen).view(B, 32, 1)
        mean = m[:, 0].gather(-1, k).squeeze(-1)
        sd = ls[:, 0].exp().gather(-1, k).squeeze(-1)
        z = mean + sd * math.sqrt(TAU) * torch.randn(mean.shape, generator=gen)
        total += reward(vae.decode(z))
    return (total.view(P, R).mean(dim=1) / STEPS).numpy()


es = cma.CMAEvolutionStrategy(np.zeros(N_PARAMS), 0.1, {"popsize": POP, "seed": 1, "verbose": -9})
rng = np.random.default_rng(0)
best, best_score, t0 = None, -1.0, time.time()

for g in range(1, GENERATIONS + 1):
    starts = start_pool[rng.choice(len(start_pool), STARTS, replace=False)]
    solutions = es.ask()                                  # 16 driver variations
    scores = evaluate(solutions, starts, seed=g)
    es.tell(solutions, (-scores).tolist())                # CMA-ES minimises, so give it minus the reward
    if scores.max() > best_score:
        best_score, best = float(scores.max()), np.array(solutions[int(scores.argmax())])
    print(f"generation {g:2d}/{GENERATIONS}   average {scores.mean():.2f}   best {scores.max():.2f}   ({time.time() - t0:.0f}s)")

np.save("data/controller.npy", best)
print(f"saved data/controller.npy  (best dream score {best_score:.2f})")