"""Grad-CAM for the CNN: which time-frequency regions pushed the model towards its prediction.

Used by the analysis figures and by the demo (panel 04, "where the model listened").
Only needs torch, so the demo can import it without librosa.
"""
import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model, x, target=None):
    """x: (B, 1, 64, 128) tensor. Returns (cams (B, 64, 128) in 0..1, predicted/target classes)."""
    model.eval()
    store = {}

    def fwd_hook(_, __, out):
        store["act"] = out
        out.register_hook(lambda g: store.__setitem__("grad", g))

    handle = model.last_conv.register_forward_hook(fwd_hook)
    try:
        x = x.clone().requires_grad_(True)  # makes sure gradients flow even in eval mode
        logits = model(x)
        target = logits.argmax(1) if target is None else torch.as_tensor(target)
        model.zero_grad()
        logits[torch.arange(len(x)), target].sum().backward()
    finally:
        handle.remove()
    act, grad = store["act"].detach(), store["grad"].detach()
    weights = grad.mean(dim=(2, 3), keepdim=True)          # importance of each channel
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # weighted sum of feature maps
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin(dim=(1, 2), keepdim=True)
    cam = cam / cam.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return cam.cpu().numpy(), target.cpu().numpy()


def time_profile(cam, n_buckets=32):
    """(64, 128) CAM -> n_buckets values in 0..1 along time (average over frequency)."""
    t = cam.mean(axis=0)
    t = t[: len(t) // n_buckets * n_buckets].reshape(n_buckets, -1).mean(axis=1)
    t = t - t.min()
    return (t / t.max() if t.max() > 0 else t).astype(np.float32)
