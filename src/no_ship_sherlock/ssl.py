"""Self-supervised pretraining (SimCLR) on unlabelled radar chips.

SimCLR in one sentence: make two random alterations ("views") of every chip,
and train the network so the two views of the same chip land close together
in its feature space and far from the views of every other chip in the batch.
No labels are needed. See docs/methods.md §5.

The alterations are chosen for SAR: things that change in a radar image
without changing *which object* it is.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def sar_views(x: torch.Tensor, crop: int = 64, max_db_shift: float = 3.0,
              looks: float = 4.0) -> torch.Tensor:
    """One random view of each chip in a batch of (N, C, S, S) absolute-sigma0 chips (S >= crop).

    1. random crop of crop x crop pixels (the object moves by up to (S - crop)/2 px);
    2. random 90-degree rotation and mirror (a ship can point anywhere);
    3. a random brightness offset per layer, up to +-max_db_shift dB (calibration,
       incidence angle and wind change the level, not the object);
    4. fresh speckle: multiply the intensity by Gamma(looks, 1/looks) noise, i.e.
       add 10*log10(noise) in dB (chips are stored as dB / 10).
    """
    n, c, s, _ = x.shape
    i = torch.randint(0, s - crop + 1, (n,), device=x.device)
    j = torch.randint(0, s - crop + 1, (n,), device=x.device)
    rows = (i[:, None] + torch.arange(crop, device=x.device))[:, :, None]   # (n, crop, 1)
    cols = (j[:, None] + torch.arange(crop, device=x.device))[:, None, :]   # (n, 1, crop)
    v = x[torch.arange(n, device=x.device)[:, None, None, None],
          torch.arange(c, device=x.device)[None, :, None, None],
          rows[:, None], cols[:, None]]                                     # (n, c, crop, crop)
    k = int(torch.randint(0, 4, (1,)))
    v = torch.rot90(v, k, dims=(2, 3))
    if torch.rand(1) < 0.5:
        v = torch.flip(v, dims=(3,))
    v = v + (torch.rand(n, c, 1, 1, device=x.device) * 2 - 1) * max_db_shift / 10.0
    gamma = torch.distributions.Gamma(torch.tensor(looks, device=x.device),
                                      torch.tensor(looks, device=x.device))
    speckle = gamma.sample(v.shape).clamp_min(1e-3)
    return v + 10.0 * torch.log10(speckle) / 10.0


class SimCLR(nn.Module):
    """Backbone (anything giving 512 features) + a small projection head."""

    def __init__(self, backbone: nn.Module, prepare, dim: int = 128):
        super().__init__()
        self.backbone = backbone
        self.prepare = prepare          # chip -> network input (3 layers, enlarged)
        self.head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone(self.prepare(x))), dim=1)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """SimCLR's loss. z1[i] and z2[i] (unit vectors) are the two views of chip i.

    For each of the 2N views, the other view of the same chip must win a
    softmax over all 2N - 1 other views, scored by cosine similarity / temperature.
    """
    z = torch.cat([z1, z2])                      # (2N, d)
    sim = z @ z.T / temperature                  # cosine similarities (rows are unit length)
    sim.fill_diagonal_(float("-inf"))            # a view is not its own partner
    n = len(z1)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)
