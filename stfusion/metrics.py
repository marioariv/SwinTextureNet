"""Image-quality and segmentation metrics (per image)."""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim


def _range(hr, mode, fixed=1.0):
    if mode == "hr":  # notebook convention (inferencia.ipynb): dynamic range of the HR slice
        dr = float(hr.max() - hr.min())
        return dr if dr > 0 else 1.0
    if mode == "fixed":  # paper text: R = 1.0
        return float(fixed)
    raise ValueError(mode)


def image_metrics(hr, pred, range_mode="hr", fixed_range=1.0):
    """hr, pred: 2-D float arrays. Returns dict(psnr, ssim, mse, mae)."""
    hr = hr.astype(np.float64)
    pred = pred.astype(np.float64)
    dr = _range(hr, range_mode, fixed_range)
    mse = float(np.mean((hr - pred) ** 2))
    return dict(
        psnr=float(_psnr(hr, pred, data_range=dr)) if mse > 0 else float("inf"),
        ssim=float(_ssim(hr, pred, data_range=dr)),
        mse=mse,
        mae=float(np.mean(np.abs(hr - pred))),
    )


def seg_metrics_per_image(logits, target, thr=0.5, smooth=1.0):
    """Dice / IoU per image. logits, target: [B,1,H,W] tensors.

    Applies a sigmoid before thresholding (the notebook thresholded raw logits at 0.5,
    i.e. probability > 0.62, and pooled the whole batch into one score).
    """
    pred = (torch.sigmoid(logits) > thr).float().flatten(1)
    t = (target > 0.5).float().flatten(1)
    inter = (pred * t).sum(1)
    ps, ts = pred.sum(1), t.sum(1)
    dice = (2 * inter + smooth) / (ps + ts + smooth)
    iou = (inter + smooth) / (ps + ts - inter + smooth)
    return dice.cpu().numpy(), iou.cpu().numpy(), inter.cpu().numpy(), ps.cpu().numpy(), ts.cpu().numpy()
