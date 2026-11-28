import numpy as np
from PIL import Image

d = np.load("data/rollouts.npz")
frames = d["frames"]

for e, name in [(0, "random"), (1, "pilot")]:
    imgs = [Image.fromarray(f).resize((256, 256), Image.NEAREST) for f in frames[e]]
    imgs[0].save(f"data/episode_{name}.gif", save_all=True,
                 append_images=imgs[1:], duration=50, loop=0)
    print(f"saved data/episode_{name}.gif")

a = d["actions"]
print("average steer, gas, brake:", a.mean(axis=(0, 1)).round(2))