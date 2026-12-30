"""Curriculum auxiliary heads: measurable valence, material-property, self/other,
object-category, and 'I don't know' abstention probes (fp32-shielded, checkpoint-compatible)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..env.materials import N_CATEGORIES, N_MAT_PROPS
from ..ops.norms import fp32_shield, symlog


class CurriculumHeads(nn.Module):
    """Lightweight (~265K params at 2B scale) measurable supervision heads.

    - valence: predicts expected outcome / reward-change trajectory in [-1, 1]
      (a measurable internal affect/valence signal; not consciousness or feeling).
    - mat_prop: predicts 6 physical material properties from latent z.
    - self_other: discriminates self-caused vs. other/world-caused changes from (z, S).
    - category: predicts grounded object identity/category from latent z.
    - idk: predicts abstention probability ('I don't know') when memory lacks queried info.
    """

    def __init__(self, cfg):
        super().__init__()
        dz = cfg.model.d_latent
        ds = cfg.model.d_self
        # Regulation vec has 4 vitals + 12 scalars = 16 dims
        d_reg = 16
        hid = min(128, max(32, dz // 4))
        probe_hid = min(64, max(16, dz // 8))

        self.val_net = nn.Sequential(
            nn.Linear(ds + dz + d_reg, hid),
            nn.GELU(),
            nn.Linear(hid, 1),
        )
        self.mat_prop_net = nn.Sequential(
            nn.Linear(dz, probe_hid),
            nn.GELU(),
            nn.Linear(probe_hid, N_MAT_PROPS),
        )
        self.self_other_net = nn.Sequential(
            nn.Linear(dz + ds, probe_hid),
            nn.GELU(),
            nn.Linear(probe_hid, 1),
        )
        self.category_net = nn.Sequential(
            nn.Linear(dz, probe_hid),
            nn.GELU(),
            nn.Linear(probe_hid, N_CATEGORIES),
        )
        self.idk_net = nn.Sequential(
            nn.Linear(dz + ds, probe_hid),
            nn.GELU(),
            nn.Linear(probe_hid, 1),
        )

    def valence(self, S: Tensor, z: Tensor, reg_vec: Tensor) -> Tensor:
        """Internal valence in [-1, 1] predicting expected outcome / reward-change."""
        with fp32_shield(S):
            x = torch.cat([S.float(), z.float(), reg_vec.float()], -1)
            return torch.tanh(self.val_net(x)[..., 0])

    def mat_prop_logits(self, z: Tensor) -> Tensor:
        with fp32_shield(z):
            return self.mat_prop_net(z.float())

    def self_other_logits(self, z: Tensor, S: Tensor) -> Tensor:
        with fp32_shield(z):
            return self.self_other_net(torch.cat([z.float(), S.float()], -1))[..., 0]

    def category_logits(self, z: Tensor) -> Tensor:
        with fp32_shield(z):
            return self.category_net(z.float())

    def idk_logits(self, z: Tensor, S: Tensor) -> Tensor:
        with fp32_shield(z):
            return self.idk_net(torch.cat([z.float(), S.float()], -1))[..., 0]

    @staticmethod
    def consolidation_weight(valence: Tensor, surprise: Tensor) -> Tensor:
        """Valence-guided memory consolidation priority weight in [1.0, 4.0]."""
        return (1.0 + valence.detach().float().abs() + 0.25 * surprise.detach().float().abs()).clamp(1.0, 4.0)

    @staticmethod
    def valence_target(returns: Tensor, v_slow: Tensor, Fe_delta: Tensor, harm: Tensor) -> Tensor:
        """Measurable valence supervision target in [-1, 1]:
        positive when return exceeds baseline and free-energy drops without harm."""
        td_delta = symlog(returns.float() - v_slow.float())
        raw = td_delta + Fe_delta.float().clamp(-2.0, 2.0) - 2.0 * harm.float()
        return torch.tanh(raw).detach()
