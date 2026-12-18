"""SwinCTextureFusion: the CTextureFusion (STFusionNet) topology with Swin transformer stages
instead of its convolution / attention blocks. This is the architecture drawn in Figure 1 of the paper.

    LR x (64x64) ----------------------------+
       |                                     |
       +-- similarity module (PSNR, LR vs LR refs; never the input's own patient) --> HR reference r (256x256)
       |                                                                              |
    [edge(x), x, contrast(x)]                                          [edge(r), r, contrast(r)]
       |                                                                 |                 |
    Conv2D -> Swin stage 1 (64x64)                              Conv2D -> Maxpool     Conv2D (256x256)
       |                                                                 | (128x128)       |
    Upscaling x2 ------------------------------> concat -> Conv -> Swin stage 2 (128x128)  |
                                                                  |                        |
                                                             Upscaling x2 --> concat -> Conv -> Swin stage 3 (256x256)
                                                                                                 |
                                                                              Conv2D (+ bicubic(x)) --> SR (256x256)

A Swin stage is the SwinIR body: shallow conv -> RSTBs -> LayerNorm -> conv, with a residual connection.
The references are the same as STFusionNet's: HR slices, selected by PSNR at LR resolution.

Ablations (registered as separate model names so they get their own runs and table rows):
    ref_mode="psnr"    full model (most similar reference)
    ref_mode="random"  random reference from another patient (if it scores like "psnr", the reference is ignored)
    ref_mode="none"    no reference branch at all (same input branch and Swin stages)
    edge_maps=False    raw image only (1 channel) in both branches instead of [edge, image, contrast]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .retrieval import select_most_similar
from .stfusion import contrast_increase_filter, edge_detection_filter
from .swinir import RSTB, PatchEmbed, PatchUnEmbed


class SwinStage(nn.Module):
    """conv_in -> RSTBs -> norm -> conv_after, with a residual connection (as the SwinIR body)."""

    def __init__(self, in_ch, dim, resolution, depths, num_heads, window_size=8, mlp_ratio=4., drop_path_rate=0.1,
                 use_checkpoint=False):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, dim, 3, 1, 1)
        res = (resolution, resolution)
        self.patch_embed = PatchEmbed(img_size=res, patch_size=1, in_chans=dim, embed_dim=dim, norm_layer=nn.LayerNorm)
        self.patch_unembed = PatchUnEmbed(img_size=res, patch_size=1, in_chans=dim, embed_dim=dim)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList([
            RSTB(dim=dim, input_resolution=res, depth=d, num_heads=h, window_size=window_size, mlp_ratio=mlp_ratio,
                 drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])], use_checkpoint=use_checkpoint,
                 img_size=res, patch_size=1)
            for i, (d, h) in enumerate(zip(depths, num_heads))])
        self.norm = nn.LayerNorm(dim)
        self.conv_after = nn.Conv2d(dim, dim, 3, 1, 1)

    def forward(self, x):
        x = self.conv_in(x)
        size = (x.shape[2], x.shape[3])
        t = self.patch_embed(x)
        for layer in self.layers:
            t = layer(t, size)
        return self.conv_after(self.patch_unembed(self.norm(t), size)) + x


def upscale2(in_ch, out_ch):
    return nn.Sequential(nn.Conv2d(in_ch, 4 * out_ch, 3, 1, 1), nn.PixelShuffle(2), nn.LeakyReLU(0.1, inplace=True))


class SwinCTextureFusion(nn.Module):
    """
    ref_hr: [M, 1, H, W] HR reference slices; ref_lr: [M, 1, h, w] the same slices at LR (retrieval only).
    dims / depths / num_heads: one entry per Swin stage (LR, x2, x4 resolution). The stage at x4 sees 16x more
    tokens than the first one, so it is kept narrow and shallow.
    """

    def __init__(self, ref_hr=None, ref_lr=None, ref_group=None, upscale=4, lr_size=64, ref_mode="psnr",
                 edge_maps=True, dims=(64, 48, 32), depths=((6, 6, 6), (4, 4), (2, 2)),
                 num_heads=((4, 4, 4), (4, 4), (4, 4)), ref_dims=(32, 16), window_size=8, mlp_ratio=4.,
                 drop_path_rate=0.1, global_residual=True, use_checkpoint=False, seed=1234, **_ignored):
        super().__init__()
        assert upscale == 4, "SwinCTextureFusion is built for x4 (two x2 stages, as in Figure 1)"
        assert ref_mode in ("psnr", "random", "none"), ref_mode
        self.ref_mode, self.edge_maps, self.global_residual = ref_mode, bool(edge_maps), bool(global_residual)
        self.upscale, self.window_size = upscale, window_size
        self.uses_references = ref_mode != "none"
        if self.uses_references:
            if ref_hr is None or ref_lr is None:
                raise ValueError("SwinCTextureFusion needs ref_hr and ref_lr unless ref_mode='none'")
            # Non-persistent (as STFusionNet / SwinTextureNetRef): rebuilt from the processed data when loading.
            self.register_buffer("ct_ref_normal", ref_hr.float(), persistent=False)
            self.register_buffer("ct_ref_downsampled", ref_lr.float(), persistent=False)
            g = ref_group if ref_group is not None else torch.full((ref_lr.shape[0],), -1, dtype=torch.long)
            self.register_buffer("ref_group", torch.as_tensor(g, dtype=torch.long), persistent=False)
        self._gen = torch.Generator().manual_seed(seed)   # ref_mode="random": reproducible draws

        # fixed (non-trainable) edge and contrast filters, as in CTextureFusion
        self.edge_filter = nn.Conv2d(1, 1, 3, padding=1, bias=False)
        self.contrast_filter = nn.Conv2d(1, 1, 3, padding=1, bias=False)
        with torch.no_grad():
            self.edge_filter.weight.copy_(edge_detection_filter())
            self.contrast_filter.weight.copy_(contrast_increase_filter())
        for p in list(self.edge_filter.parameters()) + list(self.contrast_filter.parameters()):
            p.requires_grad = False
        in_ch = 3 if self.edge_maps else 1

        d1, d2, d3 = dims
        r1, r2 = ref_dims if self.uses_references else (0, 0)
        kw = dict(window_size=window_size, mlp_ratio=mlp_ratio, drop_path_rate=drop_path_rate,
                  use_checkpoint=use_checkpoint)
        pad = (-lr_size) % window_size
        s1 = lr_size + pad
        # input branch
        self.stage1 = SwinStage(in_ch, d1, s1, list(depths[0]), list(num_heads[0]), **kw)
        self.up1 = upscale2(d1, d2)
        # reference branch, first entry: Conv2D -> Maxpool (HR -> x2 resolution)
        if self.uses_references:
            self.ref_conv1 = nn.Sequential(nn.Conv2d(in_ch, r1, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True))
            self.ref_pool = nn.MaxPool2d(2, 2)
            self.ref_conv2 = nn.Sequential(nn.Conv2d(in_ch, r2, 3, 1, 1), nn.LeakyReLU(0.1, inplace=True))
        self.stage2 = SwinStage(d2 + r1, d2, 2 * s1, list(depths[1]), list(num_heads[1]), **kw)
        self.up2 = upscale2(d2, d3)
        self.stage3 = SwinStage(d3 + r2, d3, 4 * s1, list(depths[2]), list(num_heads[2]), **kw)
        self.conv_last = nn.Conv2d(d3, 1, 3, 1, 1)

    # ------------------------------------------------------------------ helpers
    def _maps(self, img):
        if not self.edge_maps:
            return img
        return torch.cat([self.edge_filter(img), img, self.contrast_filter(img)], dim=1)

    @torch.no_grad()
    def select_reference(self, x, exclude=None):
        """Index and HR image of the reference used for each input (see ref_mode)."""
        if self.ref_mode == "psnr":
            idx, ref = select_most_similar(x, self.ct_ref_downsampled, self.ct_ref_normal, self.ref_group, exclude)
            return idx, ref
        # random reference, never of the input's own patient
        score = torch.rand(x.shape[0], self.ct_ref_normal.shape[0], generator=self._gen).to(x.device)
        if exclude is not None:
            same = self.ref_group.to(x.device)[None, :] == exclude.to(x.device)[:, None]
            score = score.masked_fill(same, -1.0)
        idx = score.argmax(dim=1)
        return idx, self.ct_ref_normal[idx].to(dtype=x.dtype)

    # ------------------------------------------------------------------ forward
    def forward(self, x, exclude=None):
        H, W = x.shape[2:]
        ws = self.window_size
        ph, pw = (-H) % ws, (-W) % ws
        xp = F.pad(x, (0, pw, 0, ph), mode="reflect") if (ph or pw) else x

        f = self.up1(self.stage1(self._maps(xp)))                      # [N, d2, 2h, 2w]
        if self.uses_references:
            _, ref = self.select_reference(x, exclude)
            if ph or pw:
                ref = F.pad(ref, (0, pw * self.upscale, 0, ph * self.upscale), mode="reflect")
            rm = self._maps(ref)                                       # [N, 3, 4h, 4w]
            f = torch.cat([f, self.ref_pool(self.ref_conv1(rm))], dim=1)
        f = self.up2(self.stage2(f))                                   # [N, d3, 4h, 4w]
        if self.uses_references:
            f = torch.cat([f, self.ref_conv2(rm)], dim=1)
        out = self.conv_last(self.stage3(f))
        if self.global_residual:
            out = out + F.interpolate(xp, scale_factor=self.upscale, mode="bicubic", align_corners=False)
        return out[:, :, :H * self.upscale, :W * self.upscale]


# canonical name -> constructor overrides (the ablations)
VARIANTS = {
    "SwinCTextureFusion": dict(ref_mode="psnr"),
    "SwinCTextureFusion_randref": dict(ref_mode="random"),
    "SwinCTextureFusion_noref": dict(ref_mode="none"),
    "SwinCTextureFusion_noedge": dict(ref_mode="psnr", edge_maps=False),
}
