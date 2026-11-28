import math
import numpy as np
import matplotlib
matplotlib.use("Agg")                     # draw charts to a file, no window
import matplotlib.pyplot as plt
import torch
from env import MiniRacer
from models import ConvVAE, MDNRNN

vae = ConvVAE(); vae.load_state_dict(torch.load("data/vae.pt")); vae.eval()
rnn = MDNRNN(); rnn.load_state_dict(torch.load("data/mdnrnn.pt")); rnn.eval()

ACTIVE = [10, 25, 14, 12, 18]             # your 5 active numbers (from the sliders)
SETTINGS = [0.3, 1.0, 1.15, 2.0, "auto"]
SEEDS = list(range(7, 27))                # 20 tracks never seen in training
STEPS = 100


@torch.no_grad()
def encode(frame):
    x = torch.from_numpy(frame).permute(2, 0, 1)[None].float() / 255
    return vae.encode(x)[0][0]


@torch.no_grad()
def decode(z):
    return vae.decode(z[None])[0]          # (3, 64, 64), values 0..1


def road_mask(img):
    """Grey pixels = road (same rule as isRoad in the browser)."""
    r, g, b = img[0], img[1], img[2]
    return ((r - g).abs() < 0.1) & ((g - b).abs() < 0.1) & (g < 0.6)


def iou(a, b):
    """Overlap of two road areas: 1 = identical, 0 = no overlap."""
    union = (a | b).sum().item()
    return 1.0 if union == 0 else (a & b).sum().item() / union


def autopilot(env):
    _, i = env.tree.query(env.pos)
    target = env.track[(i + 40) % len(env.track)]
    want = np.arctan2(target[1] - env.pos[1], target[0] - env.pos[0])
    err = (want - env.heading + np.pi) % (2 * np.pi) - np.pi
    return float(np.clip(-2.5 * err, -1, 1))


@torch.no_grad()
def dream_step(z, a, state, tau):
    logits, mu, logsig, state = rnn(z.view(1, 1, -1), torch.tensor(a).view(1, 1, -1), state)
    logits, mu, logsig = logits[0, 0], mu[0, 0], logsig[0, 0]
    pi = torch.softmax(logits / tau, dim=-1)                  # (32, 5)
    k = torch.multinomial(pi, 1)
    m = mu.gather(-1, k).squeeze(-1)
    s = logsig.exp().gather(-1, k).squeeze(-1)
    z = m + s * math.sqrt(tau) * torch.randn_like(m)
    return z, state, pi


def unsure_active(pi):
    ent = -(pi * torch.log(pi + 1e-12)).sum(-1)               # uncertainty of each of the 32 numbers
    return (ent[ACTIVE].mean() / math.log(5)).item()          # 0 = sure, 1 = completely unsure


def auto_tau(tau, u):
    target = 1.6 - 2.0 * u                                    # same rule as the browser
    return float(np.clip(0.8 * tau + 0.2 * target, 0.2, 2.0))


def run(setting):
    scores = np.zeros((len(SEEDS), STEPS))
    taus = []
    for n, seed in enumerate(SEEDS):
        torch.manual_seed(seed)                               # same randomness for every setting
        env = MiniRacer(seed=seed)
        real = env.reset()
        z, state = encode(real), None
        tau = 1.0 if setting == "auto" else setting
        u = 0.3
        for t in range(STEPS):
            a = [autopilot(env), 0.3, 0.0]
            if setting == "auto":
                tau = auto_tau(tau, u)
                taus.append(tau)
            z, state, pi = dream_step(z, a, state, tau)
            u = unsure_active(pi)
            real, _ = env.step(a)
            scores[n, t] = iou(road_mask(decode(z)), road_mask(decode(encode(real))))
    return scores, taus


results = {}
for setting in SETTINGS:
    scores, taus = run(setting)
    results[setting] = scores
    m = scores.mean(axis=0)                                   # average over the 20 tracks
    extra = f"   (auto τ averaged {np.mean(taus):.2f})" if taus else ""
    print(f"τ = {str(setting):5s}  road match  steps 1-25: {m[:25].mean():.2f}   "
          f"26-50: {m[25:50].mean():.2f}   51-100: {m[50:].mean():.2f}{extra}")

for setting, scores in results.items():
    plt.plot(scores.mean(axis=0), label=f"τ = {setting}")
plt.xlabel("dream step"); plt.ylabel("road match with reality (IoU)")
plt.title("Does the dream road stay where the real road is?")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig("data/tau_experiment.png", dpi=120)
print("saved data/tau_experiment.png")