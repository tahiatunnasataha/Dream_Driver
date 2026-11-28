import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from env import MiniRacer

plt.rcParams["keymap.back"] = []      # stop matplotlib using arrow keys for its own menu
plt.rcParams["keymap.forward"] = []

env = MiniRacer(seed=1)
frame = env.reset()
keys = set()                          # which keys are held down right now

fig, ax = plt.subplots(figsize=(5, 5))
im = ax.imshow(frame, interpolation="nearest")
ax.axis("off")

fig.canvas.mpl_connect("key_press_event", lambda e: keys.add(e.key))
fig.canvas.mpl_connect("key_release_event", lambda e: keys.discard(e.key))

def update(_):
    steer = ("right" in keys) - ("left" in keys)      # +1, 0 or -1
    gas = 1.0 if "up" in keys else 0.3                 # gentle cruise when no key
    brake = 1.0 if "down" in keys else 0.0
    frame, offroad = env.step([steer, gas, brake])
    im.set_data(frame)
    ax.set_title(f"speed {env.speed:.1f}" + ("   OFF ROAD!" if offroad else ""))
    return [im]

anim = FuncAnimation(fig, update, interval=50, cache_frame_data=False)  # 20 steps per second
plt.show()