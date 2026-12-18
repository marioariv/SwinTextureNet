"""CNN super-resolution baselines (SRCNN, SRCNN+SE, EDSR, SRResNet).

Architectures are kept identical to the original notebook
(``notebook/Paper_Modelo_Final.ipynb``) so that existing checkpoints load.
"""
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- EDSR
class ResBlock(nn.Module):
    def __init__(self, num_filters):
        super().__init__()
        self.conv1 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(num_filters)
        self.conv2 = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(num_filters)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return x + residual


class Upsampling(nn.Module):
    def __init__(self, num_filters, scale_factor):
        super().__init__()
        self.conv = nn.Conv2d(num_filters, num_filters * (scale_factor ** 2), kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(num_filters * (scale_factor ** 2))
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)

    def forward(self, x):
        return self.pixel_shuffle(self.bn(self.conv(x)))


class EDSRModel(nn.Module):
    """EDSR-style network (note: this variant keeps BatchNorm, as in the notebook)."""

    def __init__(self, num_filters=64, num_of_residual_blocks=32, scale_factor=4):
        super().__init__()
        self.first_conv = nn.Conv2d(1, num_filters, kernel_size=3, padding=1)
        self.res_blocks = nn.Sequential(*[ResBlock(num_filters) for _ in range(num_of_residual_blocks)])
        self.second_conv = nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(num_filters)
        self.upsampling = Upsampling(num_filters, scale_factor)
        self.final_conv = nn.Conv2d(num_filters, 1, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.first_conv(x)
        residual = x
        x = self.res_blocks(x)
        x = self.bn(self.second_conv(x))
        x = x + residual
        x = self.upsampling(x)
        return self.final_conv(x)


# --------------------------------------------------------------------------- SRCNN
class SRCNN(nn.Module):
    def __init__(self, scale_factor=4):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode='bicubic')
        self.conv1 = nn.Conv2d(1, 64, kernel_size=9, padding=4)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=1, padding=0)
        self.conv3 = nn.Conv2d(32, 1, kernel_size=5, padding=2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.upsample(x)
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        return self.conv3(x)


class ModifiedSRCNN(nn.Module):
    """Defined in the notebook but not used in the paper experiments."""

    def __init__(self, scale_factor=2):
        super().__init__()
        self.initial_conv = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode='bicubic')
        self.conv1 = nn.Conv2d(64, 64, kernel_size=9, padding=4)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=1, padding=0)
        self.conv3 = nn.Conv2d(32, 1, kernel_size=5, padding=2)
        self.relu = nn.ReLU()

    def forward(self, x):
        combined = self.relu(self.initial_conv(x)) + x
        up = self.upsample(combined)
        x1 = self.relu(self.conv1(up))
        x2 = self.relu(self.conv2(x1))
        return self.conv3(x2)


class SEBlock(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class SRCNNSE(nn.Module):
    """SRCNN with squeeze-and-excitation; fixed x4 (two bicubic x2 steps)."""

    def __init__(self):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bicubic')
        self.conv1 = nn.Conv2d(1, 64, kernel_size=9, padding=4)
        self.se1 = SEBlock(64)
        self.upsample2 = nn.Upsample(scale_factor=2, mode='bicubic')  # kept for checkpoint compatibility
        self.conv2 = nn.Conv2d(64, 32, kernel_size=1, padding=0)
        self.se2 = SEBlock(32)
        self.conv3 = nn.Conv2d(32, 1, kernel_size=5, padding=2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.upsample(x)
        x = self.relu(self.se1(self.conv1(x)))
        x = self.upsample(x)
        x = self.relu(self.se2(self.conv2(x)))
        return self.conv3(x)


# --------------------------------------------------------------------------- SRResNet
class ResidualBlockDense(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(128)
        self.conv2 = nn.Conv2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(64)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return out


class SRResNetDense(nn.Module):
    """SRResNet-style network; fixed x4 (two pixel-shuffle x2 steps)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=9, padding=4)
        self.residual_blocks = nn.Sequential(*[ResidualBlockDense() for _ in range(4)])
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(64)
        self.upsample = nn.Sequential(
            nn.Conv2d(64, 256, kernel_size=3, padding=1), nn.PixelShuffle(2), nn.PReLU(),
            nn.Conv2d(64, 256, kernel_size=3, padding=1), nn.PixelShuffle(2), nn.PReLU(),
        )
        self.conv3 = nn.Conv2d(64, 1, kernel_size=9, padding=4)

    def forward(self, x):
        out = F.relu(self.conv1(x))
        residual = out
        out = self.residual_blocks(out)
        out = self.bn(self.conv2(out))
        out += residual
        out = self.upsample(out)
        return self.conv3(out)


# --------------------------------------------------------------------------- Bicubic
class Bicubic(nn.Module):
    """Non-trainable interpolation baseline."""

    def __init__(self, scale_factor=4):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        return F.interpolate(x, scale_factor=self.scale_factor, mode='bicubic', align_corners=False)
