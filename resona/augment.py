"""Training-time augmentation on batches of normalised log-mels, shape (B, 1, 64, 128).

All ops are vectorised torch ops, so they run on the GPU with the batch.
Masked/shifted-in values are 0, which equals the band mean after normalisation.
"""
import torch


def _band_mask(B, size, max_width, device):
    """Boolean mask (B, size): one random band of width 0..max_width per sample."""
    width = torch.randint(0, max_width + 1, (B, 1), device=device)
    start = (torch.rand(B, 1, device=device) * (size - width + 1)).long()
    idx = torch.arange(size, device=device).unsqueeze(0)
    return (idx >= start) & (idx < start + width)


def spec_augment(x, n_freq=2, max_f=8, n_time=2, max_t=16):
    """SpecAugment: zero 2 random frequency bands (<= 8 mels) and 2 time bands (<= 16 frames)."""
    B, _, H, W = x.shape
    mask = torch.zeros(B, H, W, dtype=torch.bool, device=x.device)
    for _ in range(n_freq):
        mask |= _band_mask(B, H, max_f, x.device)[:, :, None]
    for _ in range(n_time):
        mask |= _band_mask(B, W, max_t, x.device)[:, None, :]
    return x.masked_fill(mask[:, None], 0.0)


def time_shift(x, max_shift=10):
    """Shift each sample left/right by up to 10 frames, filling the gap with 0."""
    B, _, H, W = x.shape
    shift = torch.randint(-max_shift, max_shift + 1, (B, 1), device=x.device)
    src = torch.arange(W, device=x.device).unsqueeze(0) - shift  # source frame for each output frame
    valid = (src >= 0) & (src < W)
    idx = src.clamp(0, W - 1)[:, None, None, :].expand(B, 1, H, W)
    return torch.gather(x, 3, idx) * valid[:, None, None, :]


def augment(x, noise_std=0.05):
    """The full train-only augmentation: time shift -> SpecAugment -> Gaussian noise."""
    x = spec_augment(time_shift(x))
    return x + noise_std * torch.randn_like(x)
