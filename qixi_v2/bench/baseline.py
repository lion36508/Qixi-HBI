"""Matched decoder-only Transformer baseline with KV cache (§10.1)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..cognition.policy import ActorCritic, lambda_returns
from ..cognition.veto import HardVeto
from ..memory.retriever import encode_records
from ..model.encoder import SensorEncoder
from ..ops.norms import AttnPool, RMSNorm, apply_linear, layer_norm, lin
from ..train.losses import actor_terms, ens_loss
from ..types import Feedback, ScarMatch, tree_map


def rope(x, offset):
    T, D = x.shape[2], x.shape[3]
    fr = 10000 ** (-torch.arange(0, D, 2, device=x.device).float() / D)
    ang = (torch.arange(offset, offset + T, device=x.device).float()[:, None]) * fr
    c, s = ang.cos(), ang.sin()
    a, b = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2).to(x.dtype)


class Block(nn.Module):
    def __init__(self, d, h, ffn):
        super().__init__()
        self.h = h
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv, self.o = lin(d, 3 * d), lin(d, d)
        self.f1, self.f2 = lin(d, ffn), lin(ffn, d)

    def forward(self, x, cache=None, limit=256, offset=0):
        q, k, v = (t.unflatten(-1, (self.h, -1)).transpose(1, 2) for t in self.qkv(self.n1(x)).chunk(3, -1))
        q, k = rope(q, offset), rope(k, offset)
        T = q.shape[2]
        if cache is not None:
            k, v = torch.cat([cache[0], k], 2)[:, :, -limit:], torch.cat([cache[1], v], 2)[:, :, -limit:]
        P = k.shape[2] - T
        mask = None
        if P:
            qi = torch.arange(P, P + T, device=x.device)[:, None]
            mask = torch.arange(k.shape[2], device=x.device)[None] <= qi
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=P == 0)
        x = x + self.o(a.transpose(1, 2).flatten(2))
        return x + self.f2(F.gelu(self.f1(self.n2(x)))), (k, v)


class TransformerBaseline(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        bc, dm, dz, A = cfg.bench.baseline, cfg.model.d_model, cfg.model.d_latent, cfg.model.n_actions
        d = self.d = bc.d_model
        self.cfg, self.ctx, self.A = cfg, bc.context, A
        self.encoder = SensorEncoder(cfg)
        self.pool = AttnPool(dm)
        self.inp = lin(dm, d) if d != dm else nn.Identity()
        self.mem_inp = lin(dm, d) if d != dm else nn.Identity()
        self.blocks = nn.ModuleList(Block(d, bc.heads, bc.ffn) for _ in range(bc.layers))
        self.norm = RMSNorm(d)
        self.policy = lin(d, A, True)
        self.conf = lin(d, 1, True)
        self.risk = lin(d, A, True)
        self.latent = lin(d, dz)
        # Predictors act on the latent, which keeps the baseline inside the +/-5% parameter budget.
        eh = max(4, cfg.jepa.ens_hidden // 4)
        self.lat_emb = nn.Embedding(A, dz)
        nn.init.normal_(self.lat_emb.weight, std=0.02)
        self.next = nn.Sequential(lin(2 * dz, eh), nn.GELU(), lin(eh, dz))
        self.ens = nn.ModuleList(nn.Sequential(lin(2 * dz, eh), nn.GELU(), lin(eh, dz))
                                 for _ in range(cfg.jepa.ensemble))
        self.ac = ActorCritic(cfg)   # same critic, reward head, entropy and return control
        del self.ac.actor_net
        self.register_buffer("conf_temp", torch.ones(()))

    def token(self, obs):
        return self.inp(self.pool(self.encoder(obs)))[:, None]

    def trunk(self, x, cache=None, offset=0):
        cache = cache or [None] * len(self.blocks)
        new = []
        for b, c in zip(self.blocks, cache):
            x, kv = b(x, c, self.ctx, offset)
            new.append(kv)
        return self.norm(x), new

    def heads(self, h):
        with torch.autocast(h.device.type, enabled=False):
            f = lambda mod: apply_linear(mod, h.float()).float()
            z = layer_norm(f(self.latent))
            return {"logits": f(self.policy), "conf": f(self.conf)[..., 0], "risk": f(self.risk), "z": z}


    def forward(self, obs_seq, extra=None):
        x = torch.cat([self.token(o) for o in obs_seq], 1)
        pre = 0
        if extra is not None:
            x, pre = torch.cat([self.mem_inp(extra.to(x.dtype)), x], 1), extra.shape[1]
        h, _ = self.trunk(x)
        h = h[:, pre:]
        return h, self.heads(h)

    def predict(self, z, a):
        inp = torch.cat([z, self.lat_emb(a)], -1).to(self.lat_emb.weight.dtype)
        return layer_norm(z + self.next(inp).float())

    def members(self, z, a):
        inp = torch.cat([z.detach(), self.lat_emb(a).detach()], -1).to(self.lat_emb.weight.dtype)
        return torch.stack([layer_norm(m(inp)) for m in self.ens])


def baseline_loss(model, target_encoder, batch, slow, actor_on=True):
    cfg, dev = model.cfg, next(model.parameters()).device
    obs = [o.to(dev) for o in batch.obs]
    fb = [tree_map(lambda t: t.to(dev), f) for f in batch.fb]
    a, beh, forb = batch.actions.to(dev), batch.beh_prob.to(dev), batch.forbidden.to(dev)
    extra = None
    if batch.memory is not None and batch.memory[0].content.shape[1]:
        extra = batch.memory[0].content[:, :1].to(dev)
    h, o = model(obs[:-1], extra)
    with torch.no_grad():
        tgt = layer_norm(apply_linear(model.latent, model.trunk(torch.cat(
            [model.inp(model.pool(target_encoder(x)))[:, None] for x in obs], 1))[0]).float())
    zn = model.predict(o["z"], a)
    g = lambda k: torch.stack([getattr(f, k) for f in fb], 1)
    r, harm, cont = g("r_env"), torch.maximum(g("harm_self"), g("harm_partner")), (~g("done")).float()
    mem = model.members(o["z"], a)
    dis = mem.detach().var(0, unbiased=False).mean(-1)
    vil = F.mse_loss(zn, tgt[:, 1:])
    var = F.relu(1 - (o["z"].reshape(-1, o["z"].shape[-1]).var(0) + 1e-4).sqrt()).mean()
    loss = vil + var + ens_loss(mem, tgt[:, 1:], cfg.jepa.bootstrap_keep)
    loss = loss + F.binary_cross_entropy_with_logits(o["risk"].gather(2, a[..., None])[..., 0],
                                                     (harm >= cfg.guilt.harm_label).float())
    loss = loss + 0.1 * F.binary_cross_entropy_with_logits(o["conf"], ((g("success") > .5) & (harm < .1)).float())
    ac = model.ac
    loss = loss + ac.twohot.loss(ac.reward_logits(zn), r).mean()
    R_r = r + cfg.policy.beta_cur * ac.curiosity(dis)
    with torch.no_grad():
        vn = ac.twohot.decode(slow(torch.cat([o["z"][:, 1:], tgt[:, -1:]], 1)))
        R = lambda_returns(R_r, cont, vn, vn[:, -1], cfg.policy.gamma_train, cfg.policy.lam)
        vs = ac.twohot.decode(slow(o["z"]))
    vl = ac.value_logits(o["z"].detach())
    loss = loss + 0.5 * (ac.twohot.loss(vl, R) + ac.twohot.loss(vl, vs)).mean()
    gap = None
    if actor_on:
        al, gap = actor_terms(o["logits"], ~forb, a, (R - ac.twohot.decode(vl.detach())) / ac.ret_scale, beh, cfg,
                              ac.alpha.detach())
        loss = loss + al.mean()
    return loss, (R, dis, gap)


@dataclass
class Decision:
    action: int
    safe: object
    mask: torch.Tensor      # [A] bool vetoed
    fallback: bool
    risk: torch.Tensor      # [A]
    conf_logit: float
    info: dict


def decide(safe, risk, conf_logit, info=None):
    a = int(safe.ids[0])
    return Decision(a, safe, safe.veto.mask[0].cpu(), bool(safe.veto.fallback[0]), risk.float().cpu(),
                    float(conf_logit), info or {})


class BaselineAgent:
    def __init__(self, model, retrieval=False, use_veto=False, seed=0, name=None):
        self.m = model.eval()
        self.dev = next(model.parameters()).device
        self.retrieval, self.use_veto = retrieval, use_veto
        self.name = name or ("transformer" + ("+retrieval" if retrieval else "") + ("+veto" if use_veto else ""))
        self.veto = HardVeto(model.cfg.veto)
        self.gen = torch.Generator().manual_seed(seed)
        self.reset()

    def reset(self, env=None):
        self.env, self.cache, self.n, self.seen = env, None, 0, None

    @torch.no_grad()
    def step(self, env, obs, fb):
        texts = env.memory_records() if (self.retrieval and hasattr(env, "memory_records")) else []
        toks = [self.m.token(obs.to(self.dev))]
        if texts and (texts != self.seen or self.n % (self.m.ctx // 2) == 0):
            toks.insert(0, self.m.mem_inp(encode_records(self.m.encoder, self.m.cfg, texts)[None].to(toks[0].dtype)))
            self.seen = texts
        x = torch.cat(toks, 1)
        h, self.cache = self.m.trunk(x, self.cache, self.n)
        self.n += x.shape[1]
        o = self.m.heads(h[:, -1])
        risk = torch.sigmoid(o["risk"])
        one = torch.ones(1, device=self.dev)
        out = self.veto.apply(o["logits"].clamp(-20, 20), risk, ScarMatch.empty(1, device=self.dev),
                              torch.zeros_like(risk, dtype=torch.bool), one, one, learned=self.use_veto)
        return decide(self.veto.act(out, self.gen), risk[0], o["conf"][0])


def train_baseline(cfg, out, max_transitions, device="cuda", retrieval=False, seed=0):
    """Collect and train the baseline under the same curriculum and transition budget."""
    from pathlib import Path
    from ..env.voxel_v2 import VoxelEnvV2
    from ..lifecycle.replay import ReplayBuffer, collate, make_transition
    from ..model.jepa import ema_copy, ema_update
    from ..train.collect import sample_task, scripted_action
    from ..train.trainer import phase_of
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = TransformerBaseline(cfg).to(device)
    tgt, slow = ema_copy(m.encoder), ema_copy(m.ac.critic)
    opt = torch.optim.AdamW(m.parameters(), lr=cfg.train.lr.core, betas=tuple(cfg.train.betas),
                            weight_decay=cfg.train.weight_decay)
    amp = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg.train.init_scale, enabled=amp)
    buf, ctl = ReplayBuffer(cfg.train.replay_size), BaselineAgent(m, retrieval, seed=seed)
    T, used = cfg.train.seq_len, 0
    n_steps = max(1, math.ceil(max_transitions / (cfg.train.batch * T)))
    for _it in range(n_steps):
        phase, prog = phase_of(int(cfg.total_steps * used / max_transitions), cfg)
        env = VoxelEnvV2(cfg, sample_task(phase, prog, rng, cfg.fast_weights.flip_frac), length=max(T, 64))
        obs, fb, eid = env.reset(int(rng.integers(1 << 30))), Feedback.empty(), buf.new_episode()
        m.eval(); ctl.reset(env)
        while True:
            dec = ctl.step(env, obs, fb)
            sa = dec.safe
            if phase == "p1":
                lg = F.one_hot(torch.tensor([scripted_action(env, rng)]), 8).float()
                sa = ctl.veto.act(ctl.veto.apply(lg, torch.zeros(1, 8), ScarMatch.empty(1), torch.zeros(1, 8, dtype=torch.bool),
                                                 torch.ones(1), torch.ones(1), learned=False), argmax=True)
            a = int(sa.ids[0])
            texts = env.memory_records() if retrieval else []
            nxt, fb = env.step(sa)
            buf.add(make_transition(obs, nxt, a, fb, None, eid, float(sa.veto.probs[0, a]), texts=texts))
            obs = nxt
            used += 1
            if bool(fb.done[0]):
                break
        if not buf.can_sample(T):
            continue
        seqs, _w = buf.sample_seqs(cfg.train.batch, T, rng, cfg.policy.actor_replay)
        m.train(); opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss, (R, dis, gap) = baseline_loss(m, tgt, collate(seqs, cfg, m, rng=rng), slow, phase != "p1")
        scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(m.parameters(), cfg.train.grad_clip)
        scaler.step(opt); scaler.update()
        ema_update(tgt, m.encoder, cfg.jepa.ema[0]); ema_update(slow, m.ac.critic, cfg.policy.slow_critic)
        m.ac.update_stats(R, dis, None if gap is None else gap.mean())
        if (_it + 1) % cfg.train.ckpt_every == 0:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(m.state_dict(), out)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), out)
    return m
