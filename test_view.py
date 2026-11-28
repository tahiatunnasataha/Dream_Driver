import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from env import make_track, render

track = make_track(seed=1)
tree = cKDTree(track)

views = []
for i in [0, 300, 600, 900]:                       # four places along the track
    p0, p1 = track[i], track[i + 4]
    heading = np.arctan2(p1[1] - p0[1], p1[0] - p0[0])  # face along the road
    views.append(render(tree, p0, heading))

strip = np.concatenate(views, axis=1)              # side by side
Image.fromarray(strip).resize((strip.shape[1] * 4, 256), Image.NEAREST).save("data/views.png")
print("saved data/views.png")