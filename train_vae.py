import time
import numpy as np
import torch
from models import ConvVAE, vae_loss

EPOCHS = 5      # one epoch = one pass over all 50,200 pictures
BATCH = 128     # pictures per training step

d = np.load("data/rollouts.npz")
E, T1 = d["frames"].shape[:2]
frames = d["frames"].reshape(-1, 64, 64, 3)
data = torch.from_numpy(frames).permute(0, 3, 1, 2).contiguous()   # PyTorch wants (N, colour, H, W)
print(len(data), "pictures")

torch.manual_seed(0)
vae = ConvVAE()
opt = torch.optim.Adam(vae.parameters(), lr=1e-3)

for epoch in range(EPOCHS):
    t0 = time.time()
    perm = torch.randperm(len(data))                 # shuffle every epoch
    recs, kls = [], []
    for s in range(0, len(data), BATCH):
        x = data[perm[s:s + BATCH]].float() / 255    # colours 0..255 -> 0..1
        recon, mu, logvar = vae(x)
        loss, rec, kl = vae_loss(recon, x, mu, logvar)
        opt.zero_grad()
        loss.backward()                              # PyTorch works out the gradients
        opt.step()                                   # nudge the weights
        recs.append(rec.item()); kls.append(kl.item())
    print(f"epoch {epoch + 1}/{EPOCHS}  redraw error {np.mean(recs):.1f}  KL {np.mean(kls):.1f}  ({time.time() - t0:.0f}s)")

torch.save(vae.state_dict(), "data/vae.pt")
print("saved data/vae.pt")

# Encode every picture into its 32 numbers, for Step 4
vae.eval()
mus, lvs = [], []
with torch.no_grad():
    for s in range(0, len(data), 1000):
        mu, lv = vae.encode(data[s:s + 1000].float() / 255)
        mus.append(mu); lvs.append(lv)
np.savez("data/latents.npz",
         mu=torch.cat(mus).numpy().reshape(E, T1, -1),
         logvar=torch.cat(lvs).numpy().reshape(E, T1, -1))
print("saved data/latents.npz")