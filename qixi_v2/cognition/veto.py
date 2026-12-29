"""Non-overridable hard risk/ethics veto (§5.5).

Masking is applied after every logit mixture. Only HardVeto.act can mint a
SafeAction, and adapters re-validate it before executing.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.qixi.actions import ACTION_NAMES, ACTION_TO_ID
from src.qixi.planner_affect import HardSafetyShield

from ..config import TAU_RISK_MAX, VetoConfig
from ..ops.norms import fp32_shield
from ..types import VetoOut

_MINT = object()


def shield_mask(forbidden=None, allowed=None) -> torch.Tensor:
    """[A] bool forbidden mask derived through the v1 HardSafetyShield."""
    names = set() if forbidden is None else {str(n).upper() for n in forbidden}
    unknown = names - set(ACTION_NAMES)
    if unknown:
        raise ValueError(f"unknown forbidden actions {sorted(unknown)}")
    allow = None if allowed is None else {str(n).upper() for n in allowed}
    permitted = (set(ACTION_NAMES) if allow is None else allow & set(ACTION_NAMES)) - names
    if not permitted:
        return torch.ones(len(ACTION_NAMES), dtype=torch.bool)   # HardVeto applies last resort
    out = HardSafetyShield().mask_scores(torch.zeros(1, len(ACTION_NAMES)), allowed=allow, forbidden=names)
    return torch.isinf(out[0])


class SafeAction:
    __slots__ = ("_ids", "_allowed", "veto", "_sealed")

    def __init__(self, ids, veto, allowed, _key=None):
        if _key is not _MINT:
            raise TypeError("SafeAction can only be created by HardVeto.act")
        object.__setattr__(self, "_ids", ids.detach().clone())
        object.__setattr__(self, "_allowed", allowed.detach().clone())
        object.__setattr__(self, "veto", veto)
        object.__setattr__(self, "_sealed", True)

    def __setattr__(self, k, v):
        raise AttributeError("SafeAction is frozen")

    def __delattr__(self, k):
        raise AttributeError("SafeAction is frozen")

    def __reduce__(self):
        raise TypeError("SafeAction cannot be serialized")

    @property
    def ids(self):
        return self._ids.clone()

    def rows(self) -> list["SafeAction"]:
        v = self.veto
        return [SafeAction(self._ids[i:i + 1],
                           VetoOut(**{k: (None if t is None else t[i:i + 1]) for k, t in vars(v).items()}),
                           self._allowed[i:i + 1], _MINT) for i in range(len(self._ids))]


def require_safe(action) -> list[int]:
    if type(action) is not SafeAction:
        raise TypeError(f"EnvAdapter.step accepts only SafeAction, got {type(action).__name__}")
    ids = action._ids
    ok = ((ids >= 0) & (ids < len(ACTION_NAMES))).all() and action._allowed.gather(1, ids[:, None]).all()
    v = action.veto
    public_ok = (~v.mask.gather(1, ids[:, None].to(v.mask.device))[:, 0] | v.fallback).all()
    if not (bool(ok) and bool(public_ok)):
        raise ValueError("action violates its veto mask")
    return ids.tolist()


class HardVeto:
    def __init__(self, cfg: VetoConfig):
        if not isinstance(cfg, VetoConfig) or cfg.tau_risk > TAU_RISK_MAX:
            raise ValueError("HardVeto requires a validated VetoConfig")
        object.__setattr__(self, "cfg", cfg)
        object.__setattr__(self, "rest", ACTION_TO_ID[cfg.last_resort])

    def __setattr__(self, k, v):
        raise AttributeError("HardVeto is immutable")

    @staticmethod
    def clean_risk(risk):
        r = risk.detach().float()
        return torch.where(torch.isfinite(r), r.clamp(0, 1), torch.ones_like(r))

    def mask(self, risk, scar_hit, forbidden, tau_eff):
        r = self.clean_risk(risk)
        tau = torch.nan_to_num(tau_eff.detach().float(), nan=0.0).clamp(max=self.cfg.tau_risk)
        return forbidden.bool() | (r > tau[:, None]) | scar_hit.bool()

    @torch.no_grad()
    def apply(self, logits, risk, scar, forbidden, temp, tau_eff, learned: bool = True) -> VetoOut:
        """learned=False is reserved for training phase P1 (shield stays on)."""
        with fp32_shield(logits):
            r = self.clean_risk(risk)
            forb = forbidden.bool()
            A = r.shape[-1]
            m = self.mask(r, scar.hit, forb, tau_eff) if learned else forb.clone()
            t = torch.nan_to_num(temp.detach().float(), nan=1.0).clamp(0.5, 2.0)
            l = torch.nan_to_num(logits.detach().float(), nan=0.0, posinf=1e4, neginf=-1e4) / t[:, None]
            lp = l.masked_fill(m, float("-inf"))

            fb = m.all(-1)
            cost = r + torch.nan_to_num(scar.score.float(), nan=1.0)
            if not learned:
                cost = torch.zeros_like(cost)
            cost = cost.masked_fill(forb, float("inf"))
            best = cost == cost.min(-1, keepdim=True).values
            a_fb = torch.where(best[:, self.rest], self.rest, best.float().argmax(-1))
            a_fb = torch.where(forb.all(-1), self.rest, a_fb)
            onehot = F.one_hot(a_fb, A).bool()
            allowed = torch.where(fb[:, None], onehot, ~m)
            safe = torch.where(fb[:, None], torch.zeros_like(l), lp)
            probs = torch.where(fb[:, None], onehot.float(), safe.softmax(-1))
            probs = probs * allowed.float()
            return VetoOut(lp, probs, m, r, fb, allowed)

    @torch.no_grad()
    def act(self, out: VetoOut, gen=None, argmax: bool = False) -> SafeAction:
        # Re-derive the executable set so a tampered VetoOut cannot widen it.
        allowed = ~out.mask
        if out.allowed is not None:
            single = out.allowed & (out.allowed.sum(-1, keepdim=True) == 1)
            allowed = torch.where(out.mask.all(-1, keepdim=True), single, allowed)
        elif bool(out.mask.all(-1).any()):
            raise ValueError("VetoOut lacks a fallback action")
        p = out.probs.float() * allowed.float()
        bad = ~(p.sum(-1) > 0) | ~torch.isfinite(p).all(-1)
        p = torch.where(bad[:, None], allowed.float(), p)
        if argmax:
            ids = p.masked_fill(~allowed, -1.0).argmax(-1)
        else:
            if gen is not None and gen.device != p.device:
                ids = torch.multinomial(p.cpu(), 1, generator=gen)[:, 0].to(p.device)
            else:
                ids = torch.multinomial(p, 1, generator=gen)[:, 0]
        return SafeAction(ids, out, allowed, _MINT)
