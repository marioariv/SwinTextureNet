"""PSNR-based reference retrieval shared by STFusionNet and SwinTextureNetRef."""
import torch


def pairwise_mse(x, refs, chunk=4096):
    """MSE between every input and every reference.

    x: [N, C, H, W], refs: [M, C, H, W] -> [N, M]
    Uses ||a-b||^2 = ||a||^2 + ||b||^2 - 2ab (same result as the notebook's broadcasted
    version, without materialising an N x M x C x H x W tensor).
    """
    a = x.flatten(1).float()
    b = refs.flatten(1).float().to(a.device)
    d = a.shape[1]
    a2 = (a * a).sum(1, keepdim=True)
    out = []
    for s in range(0, b.shape[0], chunk):
        bb = b[s:s + chunk]
        out.append((a2 + (bb * bb).sum(1)[None, :] - 2.0 * a @ bb.T) / d)
    return torch.cat(out, 1).clamp_min(0.0)


def batch_psnr(mse, data_range=1.0):
    mse = torch.clamp(mse, min=1e-10)
    return 20 * torch.log10(torch.tensor(data_range, device=mse.device)) - 10 * torch.log10(mse)


@torch.no_grad()
def select_most_similar(x, refs_lowres, refs_out, ref_group=None, exclude=None):
    """Return (indices, refs_out[indices]) of the reference with highest PSNR vs ``x``.

    ref_group: [M] patient id of every reference; exclude: [N] patient id of every input.
    References of the input's own patient are never selected (needed when the reference
    pool contains training patients: otherwise a training slice would retrieve itself).
    """
    psnr = batch_psnr(pairwise_mse(x, refs_lowres))
    if exclude is not None and ref_group is not None:
        same = ref_group.to(psnr.device)[None, :] == exclude.to(psnr.device)[:, None]
        psnr = psnr.masked_fill(same, float("-inf"))
    idx = psnr.argmax(dim=1)
    return idx, refs_out[idx].to(dtype=x.dtype)
