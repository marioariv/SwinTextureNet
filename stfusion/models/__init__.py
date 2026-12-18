"""Model registry.

Canonical names (used in configs, run folders and result tables) and the label
each one has in the paper:

    SRCNN              SRCNN
    SRCNNSE            SRCNN + SE        (not in the paper tables)
    EDSR               EDSR
    SRResNet           SRResNet
    RCAN               RCAN
    SwinIR             SwinIR
    STFusionNet        CTextureFusion
    SwinIR_boost       SwinTextureNet (ours)    <- numbers in the paper come from this one
    SwinTextureNetRef  SwinTextureNet + reference channel (design described in the paper)
    SwinCTextureFusion CTextureFusion topology with Swin stages (the design drawn in Figure 1),
                       + ablations _randref (random reference), _noref (no reference branch), _noedge
    Bicubic            Bicubic interpolation (non-trainable baseline)
"""
import torch

from . import cnn, rcan, stfusion, swin_ctf, swinir, unet
from .cnn import Bicubic, EDSRModel, SRCNN, SRCNNSE, SRResNetDense
from .rcan import RCAN
from .stfusion import STFusionNet
from .swin_ctf import VARIANTS as SWIN_CTF_VARIANTS, SwinCTextureFusion
from .swinir import SwinIR, SwinIR_boost, SwinTextureNetRef, SwinTextureNetTT, swin_img_size
from .unet import UNet

PAPER_LABELS = {
    "Bicubic": "Bicubic",
    "SRCNN": "SRCNN",
    "SRCNNSE": "SRCNN-SE",
    "EDSR": "EDSR",
    "SRResNet": "SRResNet",
    "RCAN": "RCAN",
    "SwinIR": "SwinIR",
    "STFusionNet": "CTextureFusion",
    "SwinIR_boost": "SwinTextureNet",
    "SwinTextureNetRef": "SwinTextureNet+Ref",
    "SwinTextureNetTT": "SwinTextureNet v2",
    "SwinCTextureFusion": "Swin-CTextureFusion",
    "SwinCTextureFusion_randref": "Swin-CTextureFusion (random ref.)",
    "SwinCTextureFusion_noref": "Swin-CTextureFusion w/o ref.",
    "SwinCTextureFusion_noedge": "Swin-CTextureFusion w/o edge maps",
}

# Model names whose constructor needs the reference set.
NEEDS_REFERENCES = {"STFusionNet", "SwinTextureNetRef", "SwinTextureNetTT", "SwinCTextureFusion",
                    "SwinCTextureFusion_randref", "SwinCTextureFusion_noedge"}
NON_TRAINABLE = {"Bicubic"}

# File stems produced by the original notebook -> canonical name.
LEGACY_FILE_NAMES = {
    "model_SWINIR": "SwinIR",
    "model_SWINIR_boost": "SwinIR_boost",
    "model_SRCNN": "SRCNN",
    "model_EDSR": "EDSR",
    "model_SRResNet": "SRResNet",
    "model_SRCNNSE": "SRCNNSE",
    "model_RCAN": "RCAN",
    "model_STFusionNet": "STFusionNet",
}


def _swin_kwargs(params, scale, hr_size):
    p = dict(window_size=8, depths=[6, 4, 4, 6], embed_dim=80, num_heads=[4, 8, 8, 4], mlp_ratio=4,
             img_range=1.0, upsampler='pixelshuffledirect')
    p.update(params or {})
    p.setdefault('img_size', swin_img_size(hr_size, scale, p['window_size']))
    p['upscale'] = scale
    return p


def build_model(name, params=None, scale=4, hr_size=256, refs=None):
    """Instantiate a model by canonical name.

    refs: dict with 'hr' [M,1,H,W] and 'lr' [M,1,h,w] float tensors (needed by NEEDS_REFERENCES) and
          optionally 'group' [M] (patient id of each reference, used to exclude the input's own patient).
    """
    params = dict(params or {})
    if name in NEEDS_REFERENCES and refs is None:
        raise ValueError(f"{name} needs the reference set (refs={{'hr':..., 'lr':...}}).")
    if name == "UNet":
        return UNet(**params)
    if name == "Bicubic":
        return Bicubic(scale)
    if name == "SRCNN":
        return SRCNN(scale_factor=scale)
    if name == "SRCNNSE":
        assert scale == 4, "SRCNNSE is hard-wired to x4"
        return SRCNNSE()
    if name == "EDSR":
        return EDSRModel(num_filters=params.get('num_filters', 64),
                         num_of_residual_blocks=params.get('num_of_residual_blocks', 32), scale_factor=scale)
    if name == "SRResNet":
        assert scale == 4, "SRResNet is hard-wired to x4"
        return SRResNetDense()
    if name == "RCAN":
        return RCAN(scale=scale, **params)
    if name == "SwinIR":
        return SwinIR(**_swin_kwargs(params, scale, hr_size))
    if name == "SwinIR_boost":
        return SwinIR_boost(**_swin_kwargs(params, scale, hr_size))
    if name == "SwinTextureNetRef":
        return SwinTextureNetRef(refs['lr'], refs.get('group'), **_swin_kwargs(params, scale, hr_size))
    if name == "SwinTextureNetTT":
        p = dict(params)
        tt = {k: p.pop(k) for k in ("top_k", "tex_dim", "match_dim", "query_chunk") if k in p}
        return SwinTextureNetTT(refs['hr'], refs['lr'], refs.get('group'), **tt, **_swin_kwargs(p, scale, hr_size))
    if name in SWIN_CTF_VARIANTS:
        p = dict(params)
        p.update(SWIN_CTF_VARIANTS[name])
        p["lr_size"] = hr_size // scale
        r = refs or {}
        return SwinCTextureFusion(r.get('hr'), r.get('lr'), r.get('group'), upscale=scale, **p)
    if name == "STFusionNet":
        return STFusionNet(refs['hr'], refs['lr'], scale_factor=scale, ref_group=refs.get('group'))
    raise KeyError(f"Unknown model '{name}'. Available: {sorted(PAPER_LABELS)}")


ALL_SR_MODELS = ["SRCNN", "SRCNNSE", "EDSR", "SRResNet", "RCAN", "SwinIR", "STFusionNet", "SwinIR_boost",
                 "SwinTextureNetRef", "SwinTextureNetTT", "SwinCTextureFusion", "SwinCTextureFusion_randref",
                 "SwinCTextureFusion_noref", "SwinCTextureFusion_noedge"]


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def legacy_class_map():
    """Every class name that may appear as ``__main__.<name>`` in a notebook pickle."""
    names = {}
    for mod in (cnn, rcan, swinir, stfusion, unet):
        for k, v in vars(mod).items():
            if isinstance(v, type) and issubclass(v, torch.nn.Module):
                names[k] = v
    return names
