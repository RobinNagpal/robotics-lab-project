"""The spill network: a small CNN, trained from scratch, that counts the balls in the tray picture.

It looks at the picture (3 x 240 x 320) and draws a dot map a quarter of its size (60 x 80): a small blob
where it thinks each ball is. The number of balls is the sum of the map. Nothing in it knows the balls'
colour: it learns "a small round thing on the tray floor" from balls of many colours (spill.record).

    two blocks      3 x 3 convolutions, each block then halves the picture: 240 x 320 to 60 x 80
    context         three convolutions that look further round each place (dilated), so a ball half
                    hidden by a tube or another ball can still be told from a shadow or a speck
    dot map         one number per place, never below zero (x SCALE)
"""

from __future__ import annotations

import torch
from torch import nn


def _conv(cin: int, cout: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SpillNet(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            _conv(3, w),
            _conv(w, w),
            nn.MaxPool2d(2),
            _conv(w, 2 * w),
            _conv(2 * w, 2 * w),
            nn.MaxPool2d(2),
            _conv(2 * w, 3 * w),
            _conv(3 * w, 3 * w, dilation=2),
            _conv(3 * w, 3 * w, dilation=4),
        )
        self.dots = nn.Sequential(
            nn.Conv2d(3 * w, w, 1), nn.ReLU(inplace=True), nn.Conv2d(w, 1, 1), nn.ReLU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The dot map, (batch, 1, 60, 80). Its sum over a picture is the count."""
        return self.dots(self.features(x - 0.5))


# The map is drawn this many times larger than the dot map's own values (a blob's cells are small
# numbers), so that the network's outputs are of a usual size.
SCALE = 100.0


def count(dot_map: torch.Tensor) -> torch.Tensor:
    return dot_map.sum(dim=(1, 2, 3)) / SCALE
