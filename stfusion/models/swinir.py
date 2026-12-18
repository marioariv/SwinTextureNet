"""SwinIR (Liang et al., 2021) and the multi-stage variant ``SwinIR_boost`` (SwinTextureNet).

Code adapted from the official SwinIR implementation, as used in the notebook.
Class and attribute names are unchanged so the original checkpoints load.

``SwinIR_boost`` is the model reported as *SwinTextureNet* in the paper:
instead of a single x4 pixel-shuffle at the end, it runs ``upscale // 2``
cascaded stages, each one = shallow conv -> RSTBs -> conv -> x2 pixel-shuffle.

``SwinTextureNetRef`` additionally implements the reference-fusion branch
described in the paper (Sec. "Reference fusion"): the most similar reference
slice (by PSNR) is concatenated to the LR input as a 2nd channel.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint

try:  # timm >= 0.9
    from timm.layers import DropPath, to_2tuple, trunc_normal_
except ImportError:  # pragma: no cover
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_

from .retrieval import batch_psnr, pairwise_mse, select_most_similar


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


def window_partition(x, window_size):
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)


def window_reverse(windows, window_size, H, W):
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    """Window based multi-head self attention with relative position bias."""

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5

        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))
        coords_flatten = torch.flatten(coords, 1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += self.window_size[0] - 1
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        self.register_buffer("relative_position_index", relative_coords.sum(-1))

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)

    # Fused attention (torch SDPA, memory-efficient kernel) computes the same softmax(q k^T * scale + bias + mask) v
    # as the literal code below (max abs diff ~1e-6 in fp32) and is faster. Toggle with `--attention literal|fused`.
    fused = False

    def forward(self, x, mask=None):
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if WindowAttention.fused and (self.attn_drop.p == 0 or not self.training):
            rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(N, N, -1)
            bias = rpb.permute(2, 0, 1).unsqueeze(0).to(q.dtype)          # [1, nH, N, N]
            if mask is not None:
                nW = mask.shape[0]
                bias = (bias + mask.to(q.dtype).unsqueeze(1)).unsqueeze(0)  # [1, nW, nH, N, N]
                bias = bias.expand(B_ // nW, -1, -1, -1, -1).reshape(B_, self.num_heads, N, N)
            else:
                bias = bias.expand(B_, -1, -1, -1)
            hd = q.shape[-1]
            pad = (-hd) % 8  # memory-efficient kernel needs head_dim % 8 == 0; zero-padding is exact
            if pad:
                q, k, v = (F.pad(t, (0, pad)) for t in (q, k, v))
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, scale=self.scale)[..., :hd]
            x = x.transpose(1, 2).reshape(B_, N, C)
            return self.proj_drop(self.proj(x))
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        rpb = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)
        attn = attn + rpb.permute(2, 0, 1).contiguous().unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.attn_drop(self.softmax(attn))
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
                                    qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        attn_mask = self.calculate_mask(self.input_resolution) if self.shift_size > 0 else None
        self.register_buffer("attn_mask", attn_mask)
        self._mask_cache = {}

    def calculate_mask(self, x_size):
        H, W = x_size
        img_mask = torch.zeros((1, H, W, 1))
        slices = (slice(0, -self.window_size), slice(-self.window_size, -self.shift_size), slice(-self.shift_size, None))
        cnt = 0
        for h in slices:
            for w in slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size).view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))

    def _get_mask(self, x_size, device):
        # The original recomputes the mask on CPU every forward when the input size differs from
        # `input_resolution`; caching gives identical results and is much faster.
        cache = self.__dict__.setdefault('_mask_cache', {})
        key = (tuple(x_size), str(device))
        if key not in cache:
            cache[key] = self.calculate_mask(x_size).to(device)
        return cache[key]

    def forward(self, x, x_size):
        H, W = x_size
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)
        shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2)) if self.shift_size > 0 else x
        x_windows = window_partition(shifted_x, self.window_size).view(-1, self.window_size * self.window_size, C)
        if tuple(self.input_resolution) == tuple(x_size):
            attn_windows = self.attn(x_windows, mask=self.attn_mask)
        else:
            mask = self._get_mask(x_size, x.device) if self.shift_size > 0 else None
            attn_windows = self.attn(x_windows, mask=mask)
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)
        x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2)) if self.shift_size > 0 else shifted_x
        x = shortcut + self.drop_path(x.view(B, H * W, C))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution, depth, num_heads, window_size, mlp_ratio=4., qkv_bias=True,
                 qk_scale=None, drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, downsample=None,
                 use_checkpoint=False):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution, num_heads=num_heads,
                                 window_size=window_size, shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop,
                                 attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer)
            for i in range(depth)])
        self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer) if downsample else None

    def forward(self, x, x_size):
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = checkpoint.checkpoint(blk, x, x_size, use_reentrant=False)
            else:
                x = blk(x, x_size)
        if self.downsample is not None:
            x = self.downsample(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=1, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        x = x.flatten(2).transpose(1, 2)
        if self.norm is not None:
            x = self.norm(x)
        return x


class PatchUnEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=1, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]
        self.in_chans = in_chans
        self.embed_dim = embed_dim

    def forward(self, x, x_size):
        B, HW, C = x.shape
        return x.transpose(1, 2).view(B, self.embed_dim, x_size[0], x_size[1])


class RSTB(nn.Module):
    """Residual Swin Transformer Block."""

    def __init__(self, dim, input_resolution, depth, num_heads, window_size, mlp_ratio=4., qkv_bias=True,
                 qk_scale=None, drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, downsample=None,
                 use_checkpoint=False, img_size=224, patch_size=4, resi_connection='1conv'):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.residual_group = BasicLayer(dim=dim, input_resolution=input_resolution, depth=depth,
                                         num_heads=num_heads, window_size=window_size, mlp_ratio=mlp_ratio,
                                         qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop, attn_drop=attn_drop,
                                         drop_path=drop_path, norm_layer=norm_layer, downsample=downsample,
                                         use_checkpoint=use_checkpoint)
        if resi_connection == '1conv':
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        elif resi_connection == '3conv':
            self.conv = nn.Sequential(nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                      nn.Conv2d(dim // 4, dim // 4, 1, 1, 0),
                                      nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                      nn.Conv2d(dim // 4, dim, 3, 1, 1))
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim)
        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=patch_size, in_chans=0, embed_dim=dim)

    def forward(self, x, x_size):
        return self.patch_embed(self.conv(self.patch_unembed(self.residual_group(x, x_size), x_size))) + x


class Upsample(nn.Sequential):
    def __init__(self, scale, num_feat):
        m = []
        if (scale & (scale - 1)) == 0:
            for _ in range(int(math.log(scale, 2))):
                m.append(nn.Conv2d(num_feat, 4 * num_feat, 3, 1, 1))
                m.append(nn.PixelShuffle(2))
        elif scale == 3:
            m.append(nn.Conv2d(num_feat, 9 * num_feat, 3, 1, 1))
            m.append(nn.PixelShuffle(3))
        else:
            raise ValueError(f'scale {scale} is not supported. Supported scales: 2^n and 3.')
        super().__init__(*m)


class UpsampleOneStep(nn.Sequential):
    def __init__(self, scale, num_feat, num_out_ch, input_resolution=None):
        self.num_feat = num_feat
        self.input_resolution = input_resolution
        super().__init__(nn.Conv2d(num_feat, (scale ** 2) * num_out_ch, 3, 1, 1), nn.PixelShuffle(scale))


def compile_swin_blocks(model):
    """torch.compile every SwinTransformerBlock.forward (state_dict keys stay unchanged)."""
    import torch._dynamo
    # every block has its own drop_path rate -> one graph per block; the default limit (8) is too low
    torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 64)
    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
    n = 0
    for m in model.modules():
        if isinstance(m, SwinTransformerBlock):
            m.forward = torch.compile(m.forward, dynamic=False)
            n += 1
    return n


def swin_img_size(hr_size=256, upscale=4, window_size=8):
    """Replicates the notebook's ``img_size`` formula: (256 // 4 // 8 + 1) * 8 = 72."""
    s = (hr_size // upscale // window_size + 1) * window_size
    return (s, s)


# =============================================================================== SwinIR
class SwinIR(nn.Module):
    """SwinIR with the lightweight ``pixelshuffledirect`` upsampler (only one supported here)."""

    def __init__(self, img_size=64, patch_size=1, in_chans=1, embed_dim=96, depths=(6, 6, 6, 6),
                 num_heads=(6, 6, 6, 6), window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, norm_layer=nn.LayerNorm, ape=False,
                 patch_norm=True, use_checkpoint=False, upscale=2, img_range=1., upsampler='pixelshuffledirect',
                 resi_connection='1conv', **kwargs):
        super().__init__()
        if upsampler != 'pixelshuffledirect':
            raise NotImplementedError("Only upsampler='pixelshuffledirect' is implemented (as in the paper).")
        depths, num_heads = list(depths), list(num_heads)
        num_in_ch = num_out_ch = in_chans
        self.img_range = img_range
        self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        self.window_size = window_size

        self.conv_first = nn.Conv2d(num_in_ch, embed_dim, 3, 1, 1)
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=embed_dim,
                                      embed_dim=embed_dim, norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution
        self.patch_unembed = PatchUnEmbed(img_size=img_size, patch_size=patch_size, in_chans=embed_dim,
                                          embed_dim=embed_dim)
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            self.layers.append(RSTB(dim=embed_dim, input_resolution=(patches_resolution[0], patches_resolution[1]),
                                    depth=depths[i_layer], num_heads=num_heads[i_layer], window_size=window_size,
                                    mlp_ratio=self.mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                    drop=drop_rate, attn_drop=attn_drop_rate,
                                    drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                                    norm_layer=norm_layer, downsample=None, use_checkpoint=use_checkpoint,
                                    img_size=img_size, patch_size=patch_size, resi_connection=resi_connection))
        self.norm = norm_layer(self.num_features)
        self.conv_after_body = nn.Conv2d(embed_dim, embed_dim, 3, 1, 1)
        self.upsample = UpsampleOneStep(upscale, embed_dim, num_out_ch, (patches_resolution[0], patches_resolution[1]))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')

    def forward_features(self, x):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)
        for layer in self.layers:
            x = layer(x, x_size)
        x = self.norm(x)
        return self.patch_unembed(x, x_size)

    def forward(self, x):
        H, W = x.shape[2:]
        x = self.check_image_size(x)
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range
        x = self.conv_first(x)
        x = self.conv_after_body(self.forward_features(x)) + x
        x = self.upsample(x)
        x = x / self.img_range + self.mean
        return x[:, :, :H * self.upscale, :W * self.upscale]


# ======================================================================== SwinIR_boost
class SwinIR_boost(nn.Module):
    """Multi-stage SwinIR (``upscale // 2`` cascaded x2 stages). Reported as SwinTextureNet.

    ``in_chans`` is the number of input channels of the *first* stage (1 = LR only,
    2 = LR + reference). ``out_chans`` is the number of output channels of every stage.
    With ``in_chans == out_chans == 1`` this is exactly the notebook model.
    """

    def __init__(self, img_size=64, patch_size=1, in_chans=1, embed_dim=96, depths=(6, 6, 6, 6),
                 num_heads=(6, 6, 6, 6), window_size=7, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, norm_layer=nn.LayerNorm, ape=False,
                 patch_norm=True, use_checkpoint=False, upscale=2, img_range=1., upsampler='pixelshuffledirect',
                 resi_connection='1conv', out_chans=None, **kwargs):
        super().__init__()
        if upsampler != 'pixelshuffledirect':
            raise NotImplementedError("Only upsampler='pixelshuffledirect' is implemented (as in the paper).")
        depths, num_heads = list(depths), list(num_heads)
        out_chans = out_chans or in_chans
        self.img_range = img_range
        self.mean = torch.zeros(1, 1, 1, 1)
        self.upscale = upscale
        self.upsampler = upsampler
        self.window_size = window_size
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = embed_dim
        self.mlp_ratio = mlp_ratio

        self.conv_first = nn.ModuleList()
        self.patch_embed = nn.ModuleList()
        self.patch_unembed = nn.ModuleList()
        self.absolute_pos_embed = nn.ParameterList()
        self.pos_drop = nn.ModuleList()
        self.layers = nn.ModuleList()
        self.norm = nn.ModuleList()
        self.conv_after_body = nn.ModuleList()
        self.upsample = nn.ModuleList()

        for stage, _ in enumerate(range(0, upscale, 2)):
            stage_in = in_chans if stage == 0 else out_chans
            self.conv_first.append(nn.Conv2d(stage_in, embed_dim, 3, 1, 1))
            patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, in_chans=embed_dim,
                                     embed_dim=embed_dim, norm_layer=norm_layer if patch_norm else None)
            self.patch_embed.append(patch_embed)
            self.patch_unembed.append(PatchUnEmbed(img_size=img_size, patch_size=patch_size, in_chans=embed_dim,
                                                   embed_dim=embed_dim))
            if ape:
                pos_embed = nn.Parameter(torch.zeros(1, patch_embed.num_patches, embed_dim))
                trunc_normal_(pos_embed, std=.02)
                self.absolute_pos_embed.append(pos_embed)
            self.pos_drop.append(nn.Dropout(p=drop_rate))

            layer_list = nn.ModuleList()
            dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
            for i_layer in range(len(depths)):
                layer_list.append(RSTB(dim=embed_dim,
                                       input_resolution=(patch_embed.patches_resolution[0],
                                                         patch_embed.patches_resolution[1]),
                                       depth=depths[i_layer], num_heads=num_heads[i_layer],
                                       window_size=window_size, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                                       qk_scale=qk_scale, drop=drop_rate, attn_drop=attn_drop_rate,
                                       drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                                       norm_layer=norm_layer, downsample=None, use_checkpoint=use_checkpoint,
                                       img_size=img_size, patch_size=patch_size, resi_connection=resi_connection))
            self.layers.append(layer_list)
            self.norm.append(norm_layer(embed_dim))
            self.conv_after_body.append(nn.Conv2d(embed_dim, embed_dim, 3, 1, 1))
            self.upsample.append(UpsampleOneStep(2, embed_dim, out_chans,
                                                 (patch_embed.patches_resolution[0],
                                                  patch_embed.patches_resolution[1])))
        # NB: the notebook version did NOT call `self.apply(_init_weights)` here; kept as is.

    def check_image_size(self, x):
        _, _, h, w = x.size()
        mod_pad_h = (self.window_size - h % self.window_size) % self.window_size
        mod_pad_w = (self.window_size - w % self.window_size) % self.window_size
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), 'reflect')

    def forward_features(self, x, i):
        x_size = (x.shape[2], x.shape[3])
        x = self.patch_embed[i](x)
        if self.ape:
            x = x + self.absolute_pos_embed[i]
        x = self.pos_drop[i](x)
        for layer in self.layers[i]:
            x = layer(x, x_size)
        x = self.norm[i](x)
        return self.patch_unembed[i](x, x_size)

    def forward(self, x):
        H, W = x.shape[2:]
        x = self.check_image_size(x)
        self.mean = self.mean.type_as(x)
        x = (x - self.mean) * self.img_range
        for i in range(len(self.conv_first)):
            x = self.conv_first[i](x)
            x = self.forward_features(x, i) + x
            x = self.conv_after_body[i](x)
            x = self.upsample[i](x)
            x = self.check_image_size(x)
        x = x / self.img_range + self.mean
        return x[:, :, :H * self.upscale, :W * self.upscale]


class SwinTextureNetRef(nn.Module):
    """SwinIR_boost + PSNR-based reference retrieval, reference fed as 2nd input channel.

    This is the reference-fusion design described in the paper (Sec. 3.4, ``in_chans=2``).
    It is NOT the model that produced the notebook numbers (that one is ``SwinIR_boost``
    with ``in_chans=1``); train it to test the reference-branch claim / run the ablation.

    ``ref_lr``: [M, 1, h, w] candidate references at LR resolution (same degradation as inputs).
    """

    uses_references = True

    def __init__(self, ref_lr, ref_group=None, **swin_kwargs):
        super().__init__()
        # Non-persistent: the reference pool can be large (all training patients), so it is not stored in
        # every checkpoint; it is rebuilt from the processed data when the model is loaded.
        self.register_buffer('ct_ref_downsampled', ref_lr.float(), persistent=False)
        g = ref_group if ref_group is not None else torch.full((ref_lr.shape[0],), -1, dtype=torch.long)
        self.register_buffer('ref_group', torch.as_tensor(g, dtype=torch.long), persistent=False)
        swin_kwargs = dict(swin_kwargs)
        swin_kwargs.update(in_chans=2, out_chans=1)
        self.backbone = SwinIR_boost(**swin_kwargs)

    def forward(self, x, exclude=None):
        _, ref = select_most_similar(x, self.ct_ref_downsampled, self.ct_ref_downsampled, self.ref_group, exclude)
        return self.backbone(torch.cat([x, ref], dim=1))


class SwinTextureNetTT(nn.Module):
    """SwinTextureNet v2: SwinIR + patch-wise texture transfer from high-resolution reference slices.

    1. Global retrieval: the ``top_k`` pool slices with the highest PSNR against the LR input (never of the
       input's own patient, see ``select_most_similar``).
    2. Patch matching (as in texture-transformer RefSR, e.g. TTSR): for every 3x3 neighbourhood of the LR
       input, the most similar 3x3 neighbourhood anywhere in the LR references (cosine similarity of learned
       features). Matching is translation-invariant, so the references do not need to be aligned.
    3. Texture transfer: the HIGH-resolution content of the matched location (4x4 HR pixels per LR position,
       encoded with pixel-unshuffle) is copied, weighted by the match confidence, and fused into SwinIR's
       shallow and deep features through zero-initialised convolutions (training starts exactly as SwinIR).

    Without the texture branch the network is the plain ``SwinIR`` baseline, which is the ablation.
    """
    uses_references = True

    def __init__(self, ref_hr, ref_lr, ref_group=None, top_k=3, tex_dim=64, match_dim=32, query_chunk=1024,
                 **swin_kwargs):
        super().__init__()
        self.register_buffer('ct_ref_normal', ref_hr.float(), persistent=False)
        self.register_buffer('ct_ref_downsampled', ref_lr.float(), persistent=False)
        g = ref_group if ref_group is not None else torch.full((ref_lr.shape[0],), -1, dtype=torch.long)
        self.register_buffer('ref_group', torch.as_tensor(g, dtype=torch.long), persistent=False)
        self.top_k, self.query_chunk = int(top_k), int(query_chunk)
        self.swin = SwinIR(**swin_kwargs)
        s, e = self.swin.upscale, self.swin.embed_dim
        act = lambda: nn.LeakyReLU(0.1, inplace=True)
        self.match_enc = nn.Sequential(nn.Conv2d(1, match_dim, 3, 1, 1), act(), nn.Conv2d(match_dim, match_dim, 3, 1, 1),
                                       act(), nn.Conv2d(match_dim, match_dim, 3, 1, 1))
        self.tex_enc = nn.Sequential(nn.Conv2d(1, 16, 3, 1, 1), act(), nn.Conv2d(16, 16, 3, 1, 1), act(),
                                     nn.PixelUnshuffle(s), nn.Conv2d(16 * s * s, tex_dim, 1))
        self.fuse_in = nn.Sequential(nn.Conv2d(e + tex_dim + 1, e, 3, 1, 1), act(), nn.Conv2d(e, e, 3, 1, 1))
        self.fuse_out = nn.Sequential(nn.Conv2d(e + tex_dim + 1, e, 3, 1, 1), act(), nn.Conv2d(e, e, 3, 1, 1))
        for m in (self.fuse_in[-1], self.fuse_out[-1]):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def _retrieve(self, x, exclude):
        psnr = batch_psnr(pairwise_mse(x, self.ct_ref_downsampled))
        if exclude is not None:
            psnr = psnr.masked_fill(self.ref_group[None, :] == exclude.to(psnr.device)[:, None], float("-inf"))
        return psnr.topk(min(self.top_k, psnr.shape[1]), dim=1).indices          # [B, k]

    def transfer(self, x, exclude=None):
        """Return the transferred texture map [B, tex_dim, h, w] and the match confidence [B, 1, h, w]."""
        B, _, h, w = x.shape
        with torch.no_grad():
            idx = self._retrieve(x, exclude)
        k = idx.shape[1]
        r_lr = self.ct_ref_downsampled[idx.flatten()].to(x.dtype)                 # [B*k, 1, h, w]
        r_hr = self.ct_ref_normal[idx.flatten()].to(x.dtype)                      # [B*k, 1, H, W]
        q = F.normalize(F.unfold(self.match_enc(x), 3, padding=1), dim=1)          # [B, d, hw]
        kf = F.normalize(F.unfold(self.match_enc(r_lr), 3, padding=1), dim=1)      # [B*k, d, hw]
        d = kf.shape[1]
        kf = kf.view(B, k, d, h * w).permute(0, 2, 1, 3).reshape(B, d, k * h * w)  # [B, d, k*hw]
        with torch.no_grad():
            best = []
            for s0 in range(0, h * w, self.query_chunk):
                sim = torch.bmm(q[:, :, s0:s0 + self.query_chunk].transpose(1, 2), kf)   # [B, c, k*hw]
                best.append(sim.argmax(dim=2))
            best = torch.cat(best, 1)                                              # [B, hw]
        k_sel = torch.gather(kf, 2, best[:, None, :].expand(-1, d, -1))
        conf = (q * k_sel).sum(1).view(B, 1, h, w)                                 # differentiable confidence
        v = self.tex_enc(r_hr)                                                     # [B*k, t, h, w]
        t = v.shape[1]
        v = v.view(B, k, t, h * w).permute(0, 2, 1, 3).reshape(B, t, k * h * w)
        tex = torch.gather(v, 2, best[:, None, :].expand(-1, t, -1)).view(B, t, h, w)
        return tex, conf

    def forward(self, x, exclude=None):
        sw = self.swin
        H, W = x.shape[2:]
        x = sw.check_image_size(x)
        tex, conf = self.transfer(x, exclude)
        tc = torch.cat([tex * conf, conf], 1)
        sw.mean = sw.mean.type_as(x)
        f = sw.conv_first((x - sw.mean) * sw.img_range)
        f = f + self.fuse_in(torch.cat([f, tc], 1))
        deep = sw.conv_after_body(sw.forward_features(f)) + f
        deep = deep + self.fuse_out(torch.cat([deep, tc], 1))
        out = sw.upsample(deep) / sw.img_range + sw.mean
        return out[:, :, :H * sw.upscale, :W * sw.upscale]
