import numpy as np
from scipy.spatial import cKDTree 

IMG = 64              # picture size
SCALE = 0.8           # world units per pixel
CAR_X, CAR_Y = 32, 46 # where the car sits on screen
ROAD_W = 7.0          # half-width of the road
CURB_W = 1.2          # width of the curb at the road edge
TILE = 10.0           # size of grass checker squares

# For every pixel: how far forward and right of the car it is (fixed, so compute once)
_py, _px = np.mgrid[0:IMG, 0:IMG]
FWD = ((CAR_Y - _py) * SCALE).ravel()
RIGHT = ((_px - CAR_X) * SCALE).ravel()


def render(tree, pos, heading):
    """Draw the 64x64 view from a car at `pos`, facing `heading` (radians)."""
    c, s = np.cos(heading), np.sin(heading)
    # turn (forward, right) offsets into world coordinates
    wx = pos[0] + FWD * c + RIGHT * s
    wy = pos[1] + FWD * s - RIGHT * c
    d, idx = tree.query(np.stack([wx, wy], axis=1))   # distance to nearest road point

    img = np.zeros((IMG * IMG, 3), np.uint8)
    checker = (np.floor(wx / TILE) + np.floor(wy / TILE)).astype(int) % 2
    img[:] = (102, 204, 102)                      # grass
    img[checker == 1] = (102, 230, 102)           # lighter grass squares
    stripe = (idx // 16) % 2 == 0
    img[(d < ROAD_W) & stripe] = (200, 40, 40)    # red curb
    img[(d < ROAD_W) & ~stripe] = (230, 230, 230) # white curb
    img[d < ROAD_W - CURB_W] = (107, 107, 107)    # road on top
    img = img.reshape(IMG, IMG, 3)
    img[CAR_Y - 2:CAR_Y + 5, CAR_X - 2:CAR_X + 2] = (204, 0, 0)  # the car
    return img

def make_track(seed=0, R=120.0, spacing=0.25):
    """A random closed loop: a circle whose radius wobbles smoothly."""
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2 * np.pi, 20000, endpoint=False)

    # radius = circle + 4 smooth waves with random size and position
    r = np.full_like(th, R)
    for k in range(2, 6):
        amp = rng.uniform(0.04, 0.12) / (k / 2)
        r += R * amp * np.cos(k * th + rng.uniform(0, 2 * np.pi))
    pts = np.stack([r * np.cos(th), r * np.sin(th)], axis=1)

    # re-place the points so they are evenly spaced along the road
    closed = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    dist = np.concatenate([[0], np.cumsum(seg)])
    n = int(dist[-1] / spacing)
    t = np.linspace(0, dist[-1], n, endpoint=False)
    x = np.interp(t, dist, closed[:, 0])
    y = np.interp(t, dist, closed[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)

class MiniRacer:
    """The game: a track, a car, and rules for how actions move the car."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.track = make_track(seed)
        self.tree = cKDTree(self.track)
        self.reset()

    def reset(self):
        """Put the car at a random spot on the road, facing along it."""
        n = len(self.track)
        i = int(self.rng.integers(n))
        p0, p1 = self.track[i], self.track[(i + 4) % n]
        self.pos = p0.astype(np.float64)
        self.heading = float(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
        self.speed = 1.0
        return render(self.tree, self.pos, self.heading)

    def step(self, action):
        """Apply one action [steer, gas, brake]; return the new view and offroad flag."""
        steer, gas, brake = action
        d, _ = self.tree.query(self.pos)
        offroad = d > ROAD_W

        # speed: gas pushes, brake and friction slow down, grass slows down more
        self.speed += 0.08 * gas - 0.15 * brake - 0.01 * self.speed
        if offroad:
            self.speed -= 0.04 * self.speed
        self.speed = float(np.clip(self.speed, 0.0, 3.0))

        # steering: turning only works when the car is moving
        self.heading -= 0.045 * steer * min(1.0, self.speed / 0.5)

        # move forward in the direction the car faces
        self.pos += self.speed * np.array([np.cos(self.heading), np.sin(self.heading)])
        return render(self.tree, self.pos, self.heading), offroad