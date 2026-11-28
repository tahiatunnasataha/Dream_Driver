import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import torch
from env import MiniRacer
from models import ConvVAE, MDNRNN

for k in ["keymap.back", "keymap.forward", "keymap.home", "keymap.save", "keymap.quit"]:
    plt.rcParams[k] = []                  # free up keys that matplotlib normally uses

# ---- load the trained eyes and imagination ----
vae = ConvVAE(); vae.load_state_dict(torch.load("data/vae.pt")); vae.eval()
rnn = MDNRNN(); rnn.load_state_dict(torch.load("data/mdnrnn.pt")); rnn.eval()


@torch.no_grad()
def encode(frame):
    """picture -> 32 numbers"""
    x = torch.from_numpy(frame).permute(2, 0, 1)[None].float() / 255
    return vae.encode(x)[0][0]


@torch.no_grad()
def decode(z):
    """32 numbers -> picture"""
    return (vae.decode(z[None])[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def sample(logits, mu, logsig, tau):
    """Pick one of the 5 futures for each of the 32 numbers, at temperature tau (like the paper)."""
    pi = torch.softmax(logits / tau, dim=-1)
    k = torch.multinomial(pi, 1)
    m = mu.gather(-1, k).squeeze(-1)
    s = logsig.exp().gather(-1, k).squeeze(-1)
    return m + s * math.sqrt(tau) * torch.randn_like(m)


# ---- set up reality and the dream ----
env = MiniRacer(seed=7)          # a track it has NEVER seen (training used seeds 1000-1199)
S = {"real": env.reset(), "tau": 1.0, "steps": 0, "state": None}
S["z"] = encode(S["real"])
TAUS = {"1": 0.3, "2": 1.0, "3": 1.15, "4": 2.0}
S["auto"] = True                 # NEW: autopilot on at start
keys = set()


def autopilot():                 # NEW: whole function
    """Steer toward a point further along the real road."""
    _, i = env.tree.query(env.pos)
    target = env.track[(i + 40) % len(env.track)]
    want = np.arctan2(target[1] - env.pos[1], target[0] - env.pos[0])
    err = (want - env.heading + np.pi) % (2 * np.pi) - np.pi
    return float(np.clip(-2.5 * err, -1, 1))


def wake():
    """Reset the dream to what reality looks like right now."""
    S["z"], S["state"], S["steps"] = encode(S["real"]), None, 0


def on_press(e):
    keys.add(e.key)
    if e.key in ("r", "R"):
        wake()
    if e.key in ("a", "A"):      # NEW: switch autopilot on/off
        S["auto"] = not S["auto"]
    if e.key in TAUS:
        S["tau"] = TAUS[e.key]


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5.4))
im1 = ax1.imshow(S["real"], interpolation="nearest")
im2 = ax2.imshow(decode(S["z"]), interpolation="nearest")
ax1.axis("off"); ax2.axis("off")
ax1.set_title("Reality")
fig.suptitle("Arrows: drive    A: autopilot    1-4: temperature    R: wake up")   # NEW text
fig.canvas.mpl_connect("key_press_event", on_press)
fig.canvas.mpl_connect("key_release_event", lambda e: keys.discard(e.key))


@torch.no_grad()
def update(_):
    steer = autopilot() if S["auto"] else ("right" in keys) - ("left" in keys)   # NEW
    gas = 1.0 if "up" in keys else 0.3
    brake = 1.0 if "down" in keys else 0.0
    a = [float(steer), gas, brake]

    # the dream: imagination predicts, we sample, the decoder draws
    logits, mu, logsig, S["state"] = rnn(S["z"].view(1, 1, -1),
                                         torch.tensor(a).view(1, 1, -1), S["state"])
    S["z"] = sample(logits[0, 0], mu[0, 0], logsig[0, 0], S["tau"])
    S["steps"] += 1

    # reality: the real game, same action
    S["real"], _ = env.step(a)

    im1.set_data(S["real"])
    im2.set_data(decode(S["z"]))
    ax2.set_title(f"Dream   τ={S['tau']}   step {S['steps']}   {'AUTO' if S['auto'] else ''}")   # NEW
    return [im1, im2]


anim = FuncAnimation(fig, update, interval=66, cache_frame_data=False)   # ~15 steps per second
plt.show()