import base64, json, os
import numpy as np
import torch
from models import ConvVAE, MDNRNN

vae = ConvVAE(); vae.load_state_dict(torch.load("data/vae.pt")); vae.eval()
rnn = MDNRNN(); rnn.load_state_dict(torch.load("data/mdnrnn.pt")); rnn.eval()


def pack(t):
    """A tensor -> {"shape": [...], "data": base64 text of its float32 bytes}"""
    a = t.detach().numpy().astype(np.float32)
    return {"shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode()}


weights = {}
for k, v in vae.state_dict().items():
    if k.startswith(("fc", "dec")):           # only the decoder half of the VAE
        weights["vae." + k] = pack(v)
for k, v in rnn.state_dict().items():         # the whole imagination
    weights["rnn." + k] = pack(v)

# anchors: real road pictures as z codes (odd games = pilot = on the road)
mu = np.load("data/latents.npz")["mu"]
anchors = mu[1::2][:, [5, 120]].reshape(-1, 32)[:24]

# test values: what PyTorch outputs, so we can check the JavaScript gives the same
with torch.no_grad():
    z = torch.tensor(anchors[0])
    img = vae.decode(z[None])[0]                             # (3, 64, 64)
    x = torch.cat([z, torch.tensor([0.0, 0.5, 0.0])]).view(1, 1, -1)
    raw = rnn.mdn(rnn.lstm(x)[0])[0, 0]                      # one imagination step, raw output
test = {"z": anchors[0].tolist(), "action": [0.0, 0.5, 0.0],
        "img_first10": img.flatten()[:10].tolist(), "img_sum": float(img.sum()),
        "rnn_first10": raw[:10].tolist()}

os.makedirs("web", exist_ok=True)
with open("web/model.json", "w") as f:
    json.dump({"z": 32, "K": 5, "hidden": 256, "weights": weights,
               "anchors": anchors.round(4).tolist(), "test": test}, f)
print("saved web/model.json", round(os.path.getsize("web/model.json") / 1e6, 1), "MB")