# 🏎️ Dream Driver

**A car that learns to drive inside its own dream.** A from-scratch reproduction of
[World Models (Ha & Schmidhuber, 2018)](https://arxiv.org/abs/1803.10122) on a home-made racing game.

▶️ **[Play it in your browser](https://tahiatunnasataha.github.io/Dream_Driver/)**: every frame on screen is imagined by the model; there is no game engine.

![Real camera views from the game](data/views.png)

## How it works

| Part | What it does | File |
|---|---|---|
| Game | Top-down racing game with a car-mounted camera (like Gym's CarRacing) | `env.py` |
| Data | 200 episodes × 250 steps of random + sloppy driving (50,200 frames) | `collect.py` |
| **V** (eyes) | ConvVAE: 64×64 frame → 32 numbers → frame | `models.py`, `train_vae.py` |
| **M** (imagination) | MDN-RNN: LSTM (256) + mixture of 5 Gaussians predicts the next 32 numbers | `train_mdnrnn.py` |
| **C** (driver) | 289-number linear controller trained **only inside the dream** with CMA-ES | `train_controller.py` |
| Browser app | Hand-written JavaScript engine (matches PyTorch to ~1e-8) | `web/` |

## Results

**1. The eyes use only 5 of their 32 numbers.** z25 = "is there a road?", z10 = road position,
z14 / z12 = curve and tilt. The other 27 barely change the picture.

![VAE reconstructions: real frames (top) and redrawn from 32 numbers (bottom)](data/vae_check.png)

**2. The dream matches reality for about 25 steps.** Road overlap (IoU) between dream and reality
over 20 unseen tracks. Low temperature collapses into a "straight road forever" attractor fastest;
temperature cannot fix wrong predictions.

![Temperature experiment](data/tau_experiment.png)

**3. Skills learned in the dream transfer to reality.** On 20 unseen real tracks, 300 steps each:

| Driver | Knows | On the road |
|---|---|---|
| **Ghost (trained only in the dream)** | nothing real | **99.5%** |
| Autopilot | the exact track | 92.3% |
| Random | nothing | 12.4% |
| Go straight | nothing | 11.5% |

## Run it yourself

```bash
pip install -r requirements.txt
python play.py              # drive the real game
python dream.py             # drive inside the dream (uses the trained models in data/)
python test_controller.py   # watch the ghost's real-game score
```

To retrain everything from scratch:

```bash
python collect.py           # record driving data (~5 min)
python train_vae.py         # train the eyes
python train_mdnrnn.py      # train the imagination
python train_controller.py  # train the ghost driver inside the dream
python export.py            # export for the browser
python export_controller.py
python -m http.server 8000  # then open http://localhost:8000/web/
```

## App features
Dream vs. temperature · auto wake-up · paint-the-dream sliders · live mixture view ·
exact record & replay · touch controls · race the ghost.
