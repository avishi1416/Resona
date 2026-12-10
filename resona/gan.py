"""Stage 4: conditional DCGAN that generates (1, 64, 128) normalised log-mels for a chosen emotion.

Fairness rule: one GAN per data fraction (25/50/100%), trained only on that fraction's real
training subset, so the GAN never sees real data the classifier is not allowed to see.

Data are scaled to [-1, 1] (tanh output) with the subset's min/max, saved next to the generator.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm

from . import config as C
from . import data
from .train import fraction_indices, get_device, set_seed


class Generator(nn.Module):
    def __init__(self, latent=C.LATENT, n_classes=C.N_CLASSES, emb_dim=50):
        super().__init__()
        self.emb = nn.Embedding(n_classes, emb_dim)  # emotion label -> vector, joined to z
        self.fc = nn.Sequential(nn.Linear(latent + emb_dim, 512 * 4 * 8),
                                nn.BatchNorm1d(512 * 4 * 8), nn.ReLU())

        def up(c_in, c_out):  # doubles height and width
            return [nn.ConvTranspose2d(c_in, c_out, 4, 2, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU()]

        self.net = nn.Sequential(*up(512, 256), *up(256, 128), *up(128, 64),  # 4x8 -> 32x64
                                 nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh())  # -> 1x64x128

    def forward(self, z, y):
        h = self.fc(torch.cat([z, self.emb(y)], dim=1))
        return self.net(h.view(-1, 512, 4, 8))


class Discriminator(nn.Module):
    def __init__(self, n_classes=C.N_CLASSES):
        super().__init__()
        self.label_map = nn.Embedding(n_classes, C.N_MELS * C.N_FRAMES)  # label -> extra 64x128 channel

        def down(c_in, c_out):  # halves height and width; spectral norm keeps D smooth/stable
            return [spectral_norm(nn.Conv2d(c_in, c_out, 4, 2, 1)), nn.LeakyReLU(0.2)]

        self.net = nn.Sequential(*down(2, 64), *down(64, 128), *down(128, 256), *down(256, 512),
                                 nn.Flatten(), spectral_norm(nn.Linear(512 * 4 * 8, 1)))

    def forward(self, x, y):
        m = self.label_map(y).view(-1, 1, C.N_MELS, C.N_FRAMES)
        return self.net(torch.cat([x, m], dim=1)).squeeze(1)  # real/fake logit


def to_unit(X, minmax):
    lo, hi = minmax
    return (2 * (X - lo) / (hi - lo) - 1).astype(np.float32)


def from_unit(X, minmax):
    lo, hi = minmax
    return ((X + 1) / 2 * (hi - lo) + lo).astype(np.float32)


def tag(frac):
    return f"f{int(round(frac * 100))}"


def train_gan(X, y, epochs=None, seed=0, verbose=True):
    """Train one conditional GAN on normalised log-mels X (N,1,64,128). Returns (G, minmax)."""
    epochs = epochs or C.GAN_EPOCHS
    set_seed(seed)
    dev = get_device()
    minmax = np.array([X.min(), X.max()], dtype=np.float32)
    Xt = torch.from_numpy(to_unit(X, minmax)).to(dev)
    yt = torch.from_numpy(y).long().to(dev)
    G, D = Generator().to(dev), Discriminator().to(dev)
    opt_g = torch.optim.Adam(G.parameters(), lr=C.GAN_LR, betas=C.GAN_BETAS)
    opt_d = torch.optim.Adam(D.parameters(), lr=C.GAN_LR, betas=C.GAN_BETAS)
    bce = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(seed)

    for ep in range(1, epochs + 1):
        perm = torch.randperm(len(Xt), generator=gen).to(dev)
        for i in range(0, len(perm), C.GAN_BATCH):
            b = perm[i:i + C.GAN_BATCH]
            if len(b) < 2:  # BatchNorm cannot train on a single sample
                continue
            real, lab = Xt[b], yt[b]
            ones, zeros = torch.full((len(b),), 0.9, device=dev), torch.zeros(len(b), device=dev)
            fake = G(torch.randn(len(b), C.LATENT, device=dev), lab)

            # Discriminator: real -> 1 (0.9, one-sided label smoothing), fake -> 0
            d_loss = bce(D(real, lab), ones) + bce(D(fake.detach(), lab), zeros)
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            # Generator: make D call the fakes real
            g_loss = bce(D(fake, lab), torch.ones_like(ones))
            opt_g.zero_grad()
            g_loss.backward()
            opt_g.step()
        if verbose and (ep % 10 == 0 or ep == epochs):
            C.log(f"  GAN epoch {ep}/{epochs}: D loss {d_loss.item():.3f}, G loss {g_loss.item():.3f}")
    return G.eval(), minmax


@torch.no_grad()
def generate(G, labels, minmax, seed=0, batch=256):
    """Synthetic normalised log-mels (N,1,64,128) for the given label array."""
    dev = next(G.parameters()).device
    G.eval()
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, len(labels), batch):
        lab = torch.as_tensor(labels[i:i + batch]).long()
        z = torch.randn(len(lab), C.LATENT, generator=g)
        out.append(G(z.to(dev), lab.to(dev)).cpu().numpy())
    X = np.concatenate(out) if out else np.zeros((0, 1, C.N_MELS, C.N_FRAMES), np.float32)
    return from_unit(X, minmax)


def load_generator(frac):
    ck = torch.load(C.CKPT / f"gan_{tag(frac)}.pt", map_location=get_device())
    G = Generator().to(get_device())
    G.load_state_dict(ck["state"])
    return G.eval(), np.array(ck["minmax"], dtype=np.float32)


def save_sample_grid(G, minmax, path, per_class=4):
    """Figure: 4 generated spectrograms per emotion (rows = emotions)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = np.repeat(np.arange(C.N_CLASSES), per_class)
    X = generate(G, labels, minmax, seed=123)
    fig, axes = plt.subplots(C.N_CLASSES, per_class, figsize=(2.2 * per_class, 1.4 * C.N_CLASSES))
    for k, ax in enumerate(axes.flat):
        ax.imshow(X[k, 0], origin="lower", aspect="auto", cmap="magma")
        ax.set_xticks([]), ax.set_yticks([])
        if k % per_class == 0:
            ax.set_ylabel(C.EMOTIONS[labels[k]], fontsize=8)
    fig.suptitle(path.stem)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_gans():
    """Train (or reuse) one GAN per data fraction; save checkpoint, min/max and a sample grid."""
    Xtr, ytr, _ = data.load("train")
    C.CKPT.mkdir(parents=True, exist_ok=True)
    for frac in C.FRACTIONS:
        path = C.CKPT / f"gan_{tag(frac)}.pt"
        if path.exists():
            C.log(f"GAN {tag(frac)} already trained, reusing")
            continue
        idx = fraction_indices(ytr, frac)
        C.log(f"training GAN {tag(frac)} on {len(idx)} real samples")
        G, minmax = train_gan(Xtr[idx], ytr[idx])
        torch.save({"state": G.state_dict(), "minmax": minmax.tolist()}, path)
        np.save(C.DATA / f"gan_minmax_{tag(frac)}.npy", minmax)
        save_sample_grid(G, minmax, C.FIGURES / f"gan_samples_{tag(frac)}.png")
