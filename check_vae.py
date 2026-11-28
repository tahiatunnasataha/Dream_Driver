import numpy as np
import torch
from PIL import Image
from models import ConvVAE

vae = ConvVAE()
vae.load_state_dict(torch.load("data/vae.pt"))
vae.eval()

frames = np.load("data/rollouts.npz")["frames"]
picks = frames[[1, 3, 10, 51, 90, 120, 151, 199], [20, 100, 200, 50, 150, 240, 80, 10]]   # 8 pictures
x = torch.from_numpy(picks).permute(0, 3, 1, 2).float() / 255
with torch.no_grad():
    mu, _ = vae.encode(x)                  # picture -> 32 numbers
    redrawn = vae.decode(mu)               # 32 numbers -> picture
redrawn = (redrawn.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)

top = np.concatenate(list(picks), axis=1)       # originals
bottom = np.concatenate(list(redrawn), axis=1)  # redrawn from 32 numbers
grid = np.concatenate([top, bottom], axis=0)
Image.fromarray(grid).resize((grid.shape[1] * 3, grid.shape[0] * 3), Image.NEAREST).save("data/vae_check.png")
print("saved data/vae_check.png")
print("z of the first picture:", mu[0].numpy().round(2))