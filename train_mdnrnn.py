import time
import numpy as np
import torch
from models import MDNRNN, mdn_loss

ITERS = 4000    # training steps
SEQ = 64        # each training example is a 64-step piece of a game
BATCH = 32      # pieces per step

lat = np.load("data/latents.npz")
MU, LV = lat["mu"], lat["logvar"]                  # (200 games, 251 steps, 32)
ACT = np.load("data/rollouts.npz")["actions"]      # (200 games, 250 steps, 3)
E, T1, Z = MU.shape
rng = np.random.default_rng(0)
torch.manual_seed(0)

model = MDNRNN()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
losses, t0 = [], time.time()

for it in range(1, ITERS + 1):
    # pick 32 random games and a random 64-step window in each
    e = rng.integers(E, size=BATCH)
    s = rng.integers(T1 - 1 - SEQ, size=BATCH)
    idx = s[:, None] + np.arange(SEQ + 1)          # 65 time steps per window
    mu, lv = MU[e[:, None], idx], LV[e[:, None], idx]
    z = mu + np.exp(0.5 * lv) * rng.standard_normal(mu.shape)   # sample z like the paper
    a = ACT[e[:, None], idx[:, :-1]]
    z = torch.tensor(z, dtype=torch.float32)
    a = torch.tensor(a, dtype=torch.float32)

    # input: z_0..z_63 with actions; target: z_1..z_64 (everything shifted one step)
    logits, m, ls, _ = model(z[:, :-1], a)
    loss = mdn_loss(logits, m, ls, z[:, 1:])

    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # keep steps from exploding
    opt.step()
    losses.append(loss.item())
    if it % 200 == 0:
        print(f"step {it}/{ITERS}  loss {np.mean(losses[-200:]):.3f}  ({time.time() - t0:.0f}s)")

torch.save(model.state_dict(), "data/mdnrnn.pt")
print("saved data/mdnrnn.pt")