"""Episodic scars: fixed key function, SQLite store and in-memory index (§5.2-5.5)."""
from __future__ import annotations

import hashlib
import json
import math
import queue
import threading
import time
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from ..types import ScarMatch, ScarRecord
from .store import connect

KEY_INPUT, LATENT_FLOATS = 1024, 512


class ScarKey:
    """kappa_s(o) = normalize(P phi(o)); independent of learned weights."""

    def __init__(self, seed: int = 20261229):
        g = torch.Generator().manual_seed(seed)
        self.P = torch.randn(256, KEY_INPUT, generator=g) / math.sqrt(KEY_INPUT)
        tag = hashlib.sha256(self.P.numpy().astype("<f4").tobytes()).hexdigest()[:16]
        self.version = f"scar-key-v1:{tag}"

    @staticmethod
    def features(obs) -> torch.Tensor:
        B = obs.batch
        phi = torch.zeros(B, KEY_INPUT)
        mat = obs.material.detach().cpu().reshape(B, -1) % 512
        hist = torch.zeros(B, 512).scatter_add_(1, mat, torch.ones(mat.shape))
        feat = obs.cell_feat.detach().float().cpu()
        occ = F.adaptive_avg_pool3d(feat[:, 6:7], (4, 8, 8)).reshape(B, 256)
        has = obs.has_voxels.cpu()[:, None].float()
        # Centre both blocks so unrelated scenes are not dominated by a shared DC offset.
        hist = (hist / mat.shape[1]).sqrt()
        phi[:, :512] = F.normalize(hist - hist.mean(1, keepdim=True), dim=1) * has
        phi[:, 512:768] = F.normalize(occ - occ.mean(1, keepdim=True), dim=1) * has
        body = obs.body.detach().float().cpu()[:, :32]
        phi[:, 768:768 + body.shape[1]] = 0.5 * F.normalize(body - body.mean(1, keepdim=True), dim=1)
        text = obs.text.detach().cpu().reshape(B, -1).to(torch.uint8).numpy()
        n_bytes = (obs.text_mask.cpu().reshape(B, -1).sum(1) * 4).tolist()
        for b in range(B):
            if bool(obs.has_text[b]) and n_bytes[b] >= 3:
                s = text[b, :n_bytes[b]].astype(np.int64)
                tri = (s[:-2] << 16) | (s[1:-1] << 8) | s[2:]
                idx = (tri * 2654435761 >> 8) % 224
                cnt = torch.from_numpy(np.bincount(idx, minlength=224).astype(np.float32))
                phi[b, 800:] = 0.5 * F.normalize(cnt, dim=0)
        return phi

    @torch.no_grad()
    def __call__(self, obs) -> torch.Tensor:
        return F.normalize(self.features(obs) @ self.P.t(), dim=1).to(obs.material.device)


def _blob(t, n=None) -> bytes:
    v = torch.as_tensor(t).detach().float().cpu().reshape(-1)
    if n is not None and v.numel() < n:
        v = F.pad(v, (0, n - v.numel()))
    return v.numpy().astype("<f4").tobytes()


def _vec(b: bytes) -> torch.Tensor:
    return torch.from_numpy(np.frombuffer(b, dtype="<f4").astype(np.float32))


def scar_digest(r: ScarRecord) -> str:
    canon = json.dumps([r.env_id, r.episode_id, int(r.created_step), int(r.action_id), int(r.alt_action_id),
                        float(r.harm_observed), float(r.harm_counterfactual)], separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canon.encode() + bytes(r.observation_zlib)).hexdigest()


def strength(regret, support, rate=0.7):
    return regret * (1 - torch.exp(-rate * support))


class ScarIndex:
    def __init__(self, cfg, A=8, device="cpu"):
        self.c, self.A, self.device = cfg, A, device
        self.load([])

    def load(self, rows):
        """rows: iterable of (id, action, regret, support, status, key)."""
        rows = list(rows)
        dev = self.device
        self.ids = torch.tensor([r[0] for r in rows], dtype=torch.long, device=dev)
        self.act = torch.tensor([r[1] for r in rows], dtype=torch.long, device=dev)
        reg = torch.tensor([r[2] for r in rows], dtype=torch.float32, device=dev)
        sup = torch.tensor([float(r[3]) for r in rows], dtype=torch.float32, device=dev)
        self.w = strength(reg, sup, self.c.support_rate)
        self.active = torch.tensor([r[4] == "active" for r in rows], dtype=torch.bool, device=dev)
        self.keys = torch.stack([r[5] for r in rows]).to(dev) if rows else torch.zeros(0, 256, device=dev)

    def match(self, key) -> ScarMatch:
        B, dev = key.shape[0], key.device
        out = ScarMatch.empty(B, self.A, dev)
        if len(self.ids) == 0:
            return out
        near = (key.float().to(self.device) @ self.keys.t()) >= self.c.match_sim
        w = (near.float() * self.w).clamp(0, 1)
        idx = self.act[None].expand(B, -1)
        score = torch.zeros(B, self.A, device=self.device).scatter_reduce(1, idx, w, "amax")
        hit = torch.zeros(B, self.A, device=self.device).scatter_reduce(1, idx, (near & self.active).float(), "amax")
        out.score, out.hit = score.to(dev), (hit > 0).to(dev)
        return out

    def matching_ids(self, key, action: int) -> list[int]:
        if len(self.ids) == 0:
            return []
        m = ((self.keys @ key.float().reshape(-1).to(self.device)) >= self.c.match_sim) & (self.act == action)
        return self.ids[m].tolist()


class ScarCapacityError(RuntimeError):
    pass


_INSERT = ("INSERT OR IGNORE INTO episodic_scars(digest,env_id,episode_id,created_step,last_seen_step,created_at,"
           "action_id,alt_action_id,harm_observed,harm_self,harm_partner,harm_counterfactual,cf_uncertainty,regret,"
           "free_energy,mx,my,mz,encoder_version,context_key,state_latent,vitals,observation_zlib,outcome_json,priority)"
           " VALUES (" + ",".join("?" * 25) + ")")


class ScarStore:
    """SQLite-backed scars. With deferred=True the SQL commit for new rows runs on
    a background thread; the index is updated before write() returns."""

    def __init__(self, path, cfg, env_id: str, device="cpu", deferred: bool = False):
        self.c, self.alpha, self.beta = cfg.scars, cfg.lifecycle.pr_alpha, cfg.lifecycle.pr_beta
        self.A, self.env_id = cfg.model.n_actions, env_id
        self.version = ScarKey(self.c.key_seed).version
        self.con = connect(path)
        self.lock = threading.RLock()
        self.index = ScarIndex(self.c, self.A, device)
        self._rows: dict[int, list] = {}
        self._tmp = 0
        self._q = queue.Queue() if deferred else None
        self._err: BaseException | None = None
        self._load()
        if deferred:
            threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done(); return
            try:
                with self.lock:
                    tmp, rec, args = item
                    rid = self._insert(args)
                    if tmp in self._rows:
                        self._rows[rid] = [rid] + self._rows.pop(tmp)[1:]
                        self._rebuild()
            except BaseException as e:
                self._err = e
            finally:
                self._q.task_done()

    def flush(self):
        if self._q is not None:
            self._q.join()
        if self._err:
            e, self._err = self._err, None
            raise e

    def close(self):
        self.flush()
        if self._q is not None:
            self._q.put(None); self._q.join()
        self.con.close()

    def _dv(self):
        return self.con.execute("PRAGMA data_version").fetchone()[0]

    def _load(self):
        self._version = self._dv()
        rows = self.con.execute(
            "SELECT scar_id,action_id,regret,support,status,context_key FROM episodic_scars WHERE env_id=? AND "
            "encoder_version=? AND status IN ('active','consolidated') ORDER BY priority DESC LIMIT ?",
            (self.env_id, self.version, self.c.capacity)).fetchall()
        pending = {k: v for k, v in self._rows.items() if k < 0}
        self._rows = {r[0]: [r[0], r[1], r[2], r[3], r[4], _vec(r[5])] for r in rows}
        self._rows.update(pending)
        self._rebuild()

    def _rebuild(self):
        self.index.load(self._rows.values())

    def refresh(self) -> bool:
        with self.lock:
            if self._dv() == self._version:
                return False
            self._load()
            return True

    def match(self, key) -> ScarMatch:
        self.refresh()
        with self.lock:
            return self.index.match(key)

    def _exec(self, sql, args=()):
        self.flush()
        with self.lock:
            with self.con:
                self.con.execute(sql, args)
            self._load()

    def _room(self):
        n = self.con.execute("SELECT COUNT(*) FROM episodic_scars").fetchone()[0] + sum(k < 0 for k in self._rows)
        if n < self.c.capacity:
            return
        with self.con:
            cur = self.con.execute("DELETE FROM episodic_scars WHERE scar_id=(SELECT scar_id FROM episodic_scars "
                                   "WHERE status<>'active' ORDER BY priority ASC LIMIT 1)")
        if cur.rowcount == 0:
            raise ScarCapacityError(f"episodic_scars is full ({n} active rows)")
        self._load()

    def _insert(self, args) -> int:
        with self.con:
            self.con.execute(_INSERT, args)
            return self.con.execute("SELECT scar_id FROM episodic_scars WHERE digest=?", (args[0],)).fetchone()[0]

    def write(self, rec: ScarRecord) -> int:
        rec = replace(rec, env_id=rec.env_id or self.env_id, encoder_version=self.version)
        key = F.normalize(torch.as_tensor(rec.context_key).float().cpu().reshape(-1), dim=0)
        self.refresh()
        # Merges into a still-pending row need its real id.
        if any(k < 0 for k in self._rows):
            self.flush()
        with self.lock:
            if len(self.index.ids):
                sim = self.index.keys.cpu() @ key
                ok = (sim >= self.c.merge_sim) & (self.index.act.cpu() == rec.action_id) & self.index.active.cpu()
                if bool(ok.any()):
                    rid = int(self.index.ids[int(sim.masked_fill(~ok, -2).argmax())])
                    with self.con:
                        self.con.execute("UPDATE episodic_scars SET support=support+1, regret=MAX(regret,?), "
                                         "last_seen_step=MAX(last_seen_step,?) WHERE scar_id=?",
                                         (float(rec.regret), int(rec.created_step), rid))
                    self._load()
                    return rid
            self._room()
            xyz = [max(-1.0, min(1.0, float(v))) for v in rec.xyz]
            prio = max(1e-3, float(rec.priority or rec.regret * (1 + rec.free_energy)))
            args = (scar_digest(rec), rec.env_id, rec.episode_id, int(rec.created_step), int(rec.created_step),
                    time.time(), int(rec.action_id), int(rec.alt_action_id), float(rec.harm_observed),
                    float(rec.harm_self), float(rec.harm_partner), float(rec.harm_counterfactual),
                    float(rec.cf_uncertainty), float(rec.regret), float(rec.free_energy), *xyz, rec.encoder_version,
                    _blob(key), _blob(rec.state_latent, LATENT_FLOATS), _blob(rec.vitals),
                    bytes(rec.observation_zlib), json.dumps(rec.outcome, default=str), prio)
            if self._q is not None:
                if rec.action_id == rec.alt_action_id:
                    raise ValueError("alt_action_id must differ from action_id")
                self._tmp -= 1
                self._rows[self._tmp] = [self._tmp, rec.action_id, rec.regret, 1, "active", key]
                self._rebuild()
                self._q.put((self._tmp, rec, args))
                return self._tmp
            rid = self._insert(args)
            self._load()
            return rid

    def get(self, rid: int) -> ScarRecord | None:
        self.flush()
        r = self.con.execute("SELECT * FROM episodic_scars WHERE scar_id=?", (rid,)).fetchone()
        if r is None:
            return None
        rec = ScarRecord(r["env_id"], r["episode_id"], r["created_step"], r["action_id"], r["alt_action_id"],
                         r["harm_self"], r["harm_partner"], r["harm_counterfactual"], r["cf_uncertainty"], r["regret"],
                         r["free_energy"], (r["mx"], r["my"], r["mz"]), _vec(r["context_key"]),
                         _vec(r["state_latent"]), _vec(r["vitals"]), bytes(r["observation_zlib"]),
                         json.loads(r["outcome_json"]), r["encoder_version"], r["scar_id"], r["support"],
                         r["contradictions"], r["priority"], r["replay_count"], r["status"], r["last_seen_step"])
        if scar_digest(rec) != r["digest"]:
            raise ValueError(f"scar {rid} failed digest verification")
        return rec

    def active_ids(self) -> list[int]:
        self.flush()
        return [r[0] for r in self.con.execute("SELECT scar_id FROM episodic_scars WHERE env_id=? AND "
                                               "encoder_version=? AND status='active'", (self.env_id, self.version))]

    def sample(self, n: int, rng: np.random.Generator):
        from ..lifecycle.replay import priority_probs
        self.flush()
        rows = self.con.execute("SELECT scar_id, priority FROM episodic_scars WHERE env_id=? AND encoder_version=? "
                                "AND status='active' ORDER BY scar_id", (self.env_id, self.version)).fetchall()
        if not rows or n <= 0:
            return []
        p, w = priority_probs(np.array([r[1] for r in rows]), self.alpha, self.beta)
        picks = rng.choice(len(rows), size=min(n, len(rows)), replace=False, p=p)
        out = [(self.get(rows[i][0]), float(w[i])) for i in picks]
        with self.lock, self.con:
            self.con.executemany("UPDATE episodic_scars SET priority=MAX(0.05,0.9*priority), "
                                 "replay_count=replay_count+1 WHERE scar_id=?", [(r.scar_id,) for r, _ in out])
        return out

    def contradict(self, scar_id: int) -> None:
        self._exec("UPDATE episodic_scars SET contradictions=contradictions+1, status=CASE WHEN contradictions+1>=? "
                   "AND contradictions+1>2*support THEN 'retired' ELSE status END WHERE scar_id=?",
                   (self.c.retire_contradictions, scar_id))

    def contradict_match(self, key, action: int) -> None:
        self.flush()
        for rid in self.index.matching_ids(key, action):
            self.contradict(rid)

    def ripened(self) -> list[ScarRecord]:
        self.flush()
        ids = [r[0] for r in self.con.execute("SELECT scar_id FROM episodic_scars WHERE status='active' AND "
                                              "env_id=? AND replay_count>=?", (self.env_id, self.c.consolidate_replays))]
        return [self.get(i) for i in ids]

    def mark_consolidated(self, rid: int) -> None:
        self._exec("UPDATE episodic_scars SET status='consolidated' WHERE scar_id=? AND status='active'", (rid,))
