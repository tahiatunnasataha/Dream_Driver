import torch
import torch.nn as nn
import torch.nn.functional as F
import math

Z_DIM = 32   # size of the "short note"


class ConvVAE(nn.Module):
    """The eyes: picture -> 32 numbers -> picture. Same layers as the paper."""

    def __init__(self, z=Z_DIM):
        super().__init__()
        # 64x64 -> 31 -> 14 -> 6 -> 2 pixels; channels 3 -> 32 -> 64 -> 128 -> 256
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2), nn.ReLU(),
            nn.Conv2d(128, 256, 4, stride=2), nn.ReLU(),
            nn.Flatten())                       # 256 * 2 * 2 = 1024 numbers
        self.mu = nn.Linear(1024, z)            # the guess
        self.logvar = nn.Linear(1024, z)        # how unsure the guess is
        self.fc = nn.Linear(z, 1024)
        # 1x1 -> 5 -> 13 -> 30 -> 64 pixels
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(1024, 128, 5, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 5, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 6, stride=2), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 6, stride=2), nn.Sigmoid())   # colours between 0 and 1

    def encode(self, x):
        h = self.enc(x)
        return self.mu(h), self.logvar(h)

    def decode(self, z):
        return self.dec(self.fc(z).view(-1, 1024, 1, 1))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)   # pick z randomly near the guess
        return self.decode(z), mu, logvar


def vae_loss(recon, x, mu, logvar, kl_tolerance=0.5):
    """Redraw error + KL (keeps z tidy). The paper stops pushing KL below 0.5 per number."""
    rec = F.mse_loss(recon, x, reduction="sum") / x.shape[0]
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)).mean()
    loss = rec + torch.clamp(kl, min=kl_tolerance * mu.shape[1])
    return loss, rec, kl

class MDNRNN(nn.Module):
    """The imagination: (z now, action now, memory) -> 5 possible futures for each number of z next."""

    def __init__(self, z=Z_DIM, actions=3, hidden=256, k=5):
        super().__init__()
        self.z, self.k = z, k
        self.lstm = nn.LSTM(z + actions, hidden, batch_first=True)   # the memory
        self.mdn = nn.Linear(hidden, 3 * k * z)                       # for each number: k probs, k means, k spreads

    def forward(self, z, a, state=None):
        h, state = self.lstm(torch.cat([z, a], dim=-1), state)
        out = self.mdn(h).view(*h.shape[:2], self.z, 3, self.k)
        logits = out[..., 0, :]                  # how likely each of the 5 futures is (before softmax)
        mu = out[..., 1, :]                      # the 5 predicted values
        logsig = out[..., 2, :].clamp(-6, 4)     # how spread out each one is (log scale)
        return logits, mu, logsig, state


def mdn_loss(logits, mu, logsig, target):
    """How surprised the model is by what really happened (lower = better predictions)."""
    y = target.unsqueeze(-1)
    logpi = F.log_softmax(logits, dim=-1)
    logN = -0.5 * ((y - mu) / logsig.exp()) ** 2 - logsig - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(logpi + logN, dim=-1).mean()