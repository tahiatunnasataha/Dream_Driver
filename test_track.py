import matplotlib.pyplot as plt
from env import make_track

for seed in range(4):
    t = make_track(seed)
    plt.plot(t[:, 0], t[:, 1], label=f"seed {seed}")
plt.axis("equal")
plt.legend()
plt.title("Four random tracks")
plt.show()