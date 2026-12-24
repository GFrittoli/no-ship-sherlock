"""A small convolutional network that looks at a 64x64 chip and predicts
the ship class (4 groups) and its length.

Length is predicted as log(length in metres): ships range from 5 m to 300 m,
and on a log scale a 10 m error on a tug counts as much as a 60 m error on a
tanker (both are about the same *relative* error).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class ShipNet(nn.Module):
    """in_ch: image layers per chip (1 = VV, 2 = VV + VH).
    n_scalars: extra measured numbers per chip (e.g. log length, log width),
    joined to the 64 conv features just before the two output layers.
    """

    def __init__(self, n_classes: int = 4, in_ch: int = 1, n_scalars: int = 0):
        super().__init__()

        def block(c_in: int, c_out: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.MaxPool2d(2),
            )

        # 64x64xC -> 32x32x16 -> 16x16x32 -> 8x8x64 -> one 64-number summary
        self.features = nn.Sequential(block(in_ch, 16), block(16, 32), block(32, 64),
                                      nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.dropout = nn.Dropout(0.3)
        self.n_scalars = n_scalars
        self.class_head = nn.Linear(64 + n_scalars, n_classes)  # scores, one per class
        self.length_head = nn.Linear(64 + n_scalars, 1)         # log(length in m)

    def forward(self, x: torch.Tensor, s: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.dropout(self.features(x))
        if self.n_scalars:
            z = torch.cat([z, s], dim=1)  # [64 image numbers, measured numbers]
        return self.class_head(z), self.length_head(z).squeeze(1)


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random 90-degree turn and mirror for each chip in the batch.

    A ship can point in any direction, so a rotated ship is still the same
    ship: this gives the network 8 versions of every example for free.
    """
    out = torch.empty_like(x)
    k = torch.randint(0, 4, (x.shape[0],))
    flip = torch.rand(x.shape[0]) < 0.5
    for i in range(x.shape[0]):
        c = torch.rot90(x[i], int(k[i]), dims=(1, 2))
        out[i] = torch.flip(c, dims=(2,)) if flip[i] else c
    return out


def class_weights(labels: np.ndarray, n_classes: int) -> torch.Tensor:
    """Weight each class by 1 / its frequency (normalised to mean 1).

    Without this the network can score well by always answering "Cargo".
    """
    counts = np.bincount(labels, minlength=n_classes).astype(float)
    w = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
    return torch.tensor(w, dtype=torch.float32)


class ResNetShip(nn.Module):
    """ResNet-18 (11 million weights, 18 layers) with our two output heads.

    pretrained=True starts from the weights learnt on ImageNet (1.3 million
    everyday photos, 1000 classes): transfer learning. pretrained=False starts
    from random weights, to tell apart "a bigger network" from "pretraining".

    ImageNet networks expect 3 colour layers. Our 2 radar layers become 3 as
    (VV, VH, VH - VV): the third is the VH/VV ratio in dB, which is real extra
    information rather than a copy. The 64x64 chip is enlarged to `size` pixels,
    because ResNet shrinks its input 32 times (64 px would leave a 2x2 map).
    """

    def __init__(self, n_classes: int = 4, pretrained: bool = True, size: int = 128):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        net.fc = nn.Identity()          # drop ImageNet's 1000-class layer: keep 512 features
        self.backbone = net
        self.size = size
        self.dropout = nn.Dropout(0.3)
        self.class_head = nn.Linear(512, n_classes)
        self.length_head = nn.Linear(512, 1)
        self.n_scalars = 0

    def prepare(self, x: torch.Tensor) -> torch.Tensor:
        """Chip (N, 1 or 2, 64, 64) -> ResNet input (N, 3, size, size)."""
        if x.shape[1] == 2:
            x = torch.cat([x, x[:, 1:2] - x[:, 0:1]], dim=1)   # VV, VH, VH - VV
        elif x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return nn.functional.interpolate(x, size=self.size, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor, s: torch.Tensor | None = None):
        z = self.dropout(self.backbone(self.prepare(x)))
        return self.class_head(z), self.length_head(z).squeeze(1)
