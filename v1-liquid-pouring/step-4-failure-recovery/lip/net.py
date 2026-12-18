"""The lip network: a small CNN, trained from scratch, that marks two points in one camera's picture.

It looks at a watcher picture (3 x 128 x 128) and draws two heat maps on a 64 x 64 grid: one for the lip,
one for the centre of the receiver's opening. Each map is turned into a point by taking its weighted middle
(a "soft arg-max": every cell's place weighted by how hot it is), so the point can fall between cells and
the network can be more exact than its grid. One network per camera, the same design for both.

    two blocks      3 x 3 convolutions: 128 x 128, then 64 x 64 (after halving)
    context         halved again to 32 x 32, then three convolutions that look further round each place
                    (dilated): the lip is told from the source's other edges by what is round it
    back up         doubled to 64 x 64 and joined with the 64 x 64 block's own features (they keep the
                    sharp edges), then one map per point
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .data import STRIDE

POINTS = ("lip", "opening centre")


def _conv(cin: int, cout: int, dilation: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class LipNet(nn.Module):
    def __init__(self, width: int = 24):
        super().__init__()
        w = width
        self.full = nn.Sequential(_conv(3, w), _conv(w, w))
        self.halved = nn.Sequential(nn.MaxPool2d(2), _conv(w, 2 * w), _conv(2 * w, 2 * w))
        self.context = nn.Sequential(
            nn.MaxPool2d(2),
            _conv(2 * w, 3 * w),
            _conv(3 * w, 3 * w, dilation=2),
            _conv(3 * w, 3 * w, dilation=4),
        )
        self.join = _conv(5 * w, 2 * w)
        self.maps = nn.Conv2d(2 * w, len(POINTS), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Heat-map scores (batch, 2, 64, 64), before the soft-max."""
        half = self.halved(self.full(x - 0.5))
        up = F.interpolate(self.context(half), scale_factor=2, mode="bilinear", align_corners=False)
        return self.maps(self.join(torch.cat([half, up], dim=1)))


def soft_argmax(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The points (batch, 2, 2) in picture pixels, and the maps' log-probabilities (for the loss)."""
    b, k, h, w = scores.shape
    logp = F.log_softmax(scores.flatten(2), dim=-1).view(b, k, h, w)
    p = logp.exp()
    js = torch.arange(w, dtype=scores.dtype, device=scores.device) * STRIDE + STRIDE / 2
    ys = torch.arange(h, dtype=scores.dtype, device=scores.device) * STRIDE + STRIDE / 2
    u = (p.sum(dim=2) * js).sum(-1)
    v = (p.sum(dim=3) * ys).sum(-1)
    return torch.stack([u, v], dim=-1), logp
