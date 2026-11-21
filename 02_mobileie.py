import torch
import torch.nn as nn
import torch.nn.functional as F


class FST(nn.Module):
    def __init__(self, block, channels):
        super().__init__()

        self.block = block
        self.weight1 = nn.Parameter(torch.randn(1))
        self.weight2 = nn.Parameter(torch.randn(1))
        self.bias = nn.Parameter(torch.randn(1, channels, 1, 1))

    def forward(self, x):
        x = self.block(x)
        return (self.weight1 * x) * (self.weight2 * x) + self.bias


class DropBlock(nn.Module):
    def __init__(self, block_size, drop_probability):
        super().__init__()

        if (
            type(block_size) is not int
            or block_size < 1
            or block_size % 2 == 0
        ):
            raise ValueError("block_size must be a positive odd integer.")

        if not 0 <= drop_probability <= 1:
            raise ValueError("drop_probability must be between 0 and 1.")

        self.block_size = block_size
        self.drop_probability = drop_probability
        self.mask_probability = drop_probability / (block_size ** 2)

    def forward(self, x):
        mask = (
            torch.rand_like(x[:, :1]) < self.mask_probability
        ).to(x.dtype)

        mask = F.max_pool2d(
            mask,
            kernel_size=self.block_size,
            stride=1,
            padding=self.block_size // 2,
        )

        return x * (1 - mask)


class MobileIE(nn.Module):
    def __init__(self, channels, block_size, drop_probability):
        super().__init__()

        if type(channels) is not int or channels < 1:
            raise ValueError("channels must be a positive integer.")

        self.head = FST(
            nn.Sequential(
                nn.Conv2d(3, channels, kernel_size=5, padding=2),
                nn.PReLU(channels),
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            ),
            channels,
        )

        self.body = FST(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            channels,
        )

        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )

        self.spatial_att = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=1),
            nn.Sigmoid(),
        )

        self.tail = nn.Conv2d(
            channels, 3, kernel_size=3, padding=1
        )

        self.tail_warmup = nn.Conv2d(
            channels, 3, kernel_size=3, padding=1
        )

        self.drop = DropBlock(
            block_size=block_size,
            drop_probability=drop_probability,
        )

    def forward(self, x):
        features = self.head(x)
        features = self.body(features)

        channel_weights = self.channel_att(features)

        max_features = (channel_weights * features).max(
            dim=1,
            keepdim=True,
        ).values

        spatial_weights = self.spatial_att(max_features)

        attended_features = (
            spatial_weights * channel_weights * features
        )

        return self.tail(attended_features)

    def forward_warmup(self, x):
        masked = self.drop(x)
        features = self.head(masked)
        features = self.body(features)

        enhanced = self.tail(features)
        reconstructed = self.tail_warmup(features)

        return enhanced, reconstructed
