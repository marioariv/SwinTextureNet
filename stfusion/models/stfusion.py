"""STFusionNet (reported as *CTextureFusion* in the paper).

CNN with fixed edge/contrast filters, multi-kernel spatial attention and fusion with
the most similar HR reference slice (selected by PSNR at LR resolution).
Identical to ``SuperResolutionNetworkExtended_V4`` of the notebook, except that the
reference tensors are registered as buffers (so ``.to(device)`` moves them and they
are stored in the checkpoint).
"""
import torch
import torch.nn as nn

from .retrieval import select_most_similar


def edge_detection_filter():
    return torch.tensor([[[[-1., -1., -1.], [-1., 8., -1.], [-1., -1., -1.]]]], dtype=torch.float32)


def contrast_increase_filter():
    return torch.tensor([[[[0., -1., 0.], [-1., 5., -1.], [0., -1., 0.]]]], dtype=torch.float32)


class MultiModalMultiHeadAttention(nn.Module):
    def __init__(self, in_channels, heads, kernel_sizes):
        super().__init__()
        self.out_channels = in_channels
        reps_per_ks = max(heads // len(kernel_sizes), 1)
        self.attention_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels // 2, kernel_size=ks, padding=ks // 2),
                nn.ReLU(),
                nn.Conv2d(in_channels // 2, self.out_channels, kernel_size=ks, padding=ks // 2),
                nn.Sigmoid(),
            )
            for ks in kernel_sizes for _ in range(reps_per_ks)
        ])

    def forward(self, x):
        attn = torch.mean(torch.stack([h(x) for h in self.attention_heads], dim=0), dim=0)
        return x * attn


class ChannelAttentionModule(nn.Module):
    """Defined in the notebook (unused by V4); kept so legacy pickles resolve."""

    def __init__(self, num_channels, reduction_ratio=16):
        super().__init__()
        reduced = max(num_channels // reduction_ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Linear(num_channels, reduced, bias=False), nn.ReLU(inplace=True),
                                nn.Linear(reduced, num_channels, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c, _, _ = x.shape
        scale = (self.fc(self.avg_pool(x).view(b, c)) + self.fc(self.max_pool(x).view(b, c))).view(b, c, 1, 1)
        return x * scale


class SuperResolutionNetworkExtended_V4(nn.Module):
    """
    ct_ref_normal:      [M, 1, H*4, W*4]  HR reference slices
    ct_ref_downsampled: [M, 1, H, W]      the same slices at LR resolution
    """

    uses_references = True

    def __init__(self, ct_ref_normal, ct_ref_downsampled, scale_factor: int = 4, ref_group=None):
        super().__init__()
        # Non-persistent (see SwinTextureNetRef): rebuilt from the processed data when loading.
        self.register_buffer('ct_ref_normal', ct_ref_normal.float(), persistent=False)
        self.register_buffer('ct_ref_downsampled', ct_ref_downsampled.float(), persistent=False)
        g = ref_group if ref_group is not None else torch.full((ct_ref_normal.shape[0],), -1, dtype=torch.long)
        self.register_buffer('ref_group', torch.as_tensor(g, dtype=torch.long), persistent=False)
        self.scale_factor = scale_factor

        self.edge_filter = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self.contrast_filter = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        with torch.no_grad():
            self.edge_filter.weight.copy_(edge_detection_filter())
            self.contrast_filter.weight.copy_(contrast_increase_filter())
        for p in list(self.edge_filter.parameters()) + list(self.contrast_filter.parameters()):
            p.requires_grad = False

        self.features = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.features_2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv1x1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1)
        self.conv1x1_2 = nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1)
        self.attention = MultiModalMultiHeadAttention(in_channels=64, heads=6, kernel_sizes=[3, 5, 7])
        self.attention_1 = MultiModalMultiHeadAttention(in_channels=32, heads=6, kernel_sizes=[3, 5, 7])
        self.attention_2 = MultiModalMultiHeadAttention(in_channels=64, heads=6, kernel_sizes=[3, 5, 7])
        self.upscale = nn.Sequential(nn.ConvTranspose2d(64, 48, kernel_size=3, stride=2, padding=1, output_padding=1),
                                     nn.ReLU())
        self.upscale_2 = nn.Sequential(nn.ConvTranspose2d(64, 24, kernel_size=3, stride=2, padding=1, output_padding=1),
                                       nn.ReLU())
        self.output = nn.Sequential(nn.Conv2d(32, 16, kernel_size=3, padding=1), nn.Conv2d(16, 1, kernel_size=3, padding=1))
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

    def forward(self, x, exclude=None):
        _, selected = select_most_similar(x, self.ct_ref_downsampled, self.ct_ref_normal, self.ref_group, exclude)

        x_cat = torch.cat((self.edge_filter(x), self.contrast_filter(x), x), dim=1)
        feat = self.features_2(self.features(x_cat))
        up1 = self.upscale(self.attention(feat))                       # [N, 48, 2H, 2W]

        ref_cat = torch.cat([self.edge_filter(selected), selected, self.contrast_filter(selected)], dim=1)
        ref_proj = self.conv1x1(self.maxpool(ref_cat))                  # [N, 16, 2H, 2W]
        up2 = self.upscale_2(self.attention_2(torch.cat((ref_proj, up1), dim=1)))   # [N, 24, 4H, 4W]

        out_feat = self.attention_1(torch.cat((self.conv1x1_2(ref_cat), up2), dim=1))
        return self.output(out_feat)


STFusionNet = SuperResolutionNetworkExtended_V4
