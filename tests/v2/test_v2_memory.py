import sqlite3

import numpy as np
import pytest
import torch

from src.qixi.permanent_memory import SQLiteSemanticMemory
from qixi_v2.config import load_config, tiny_config
from qixi_v2.memory.perceiver import PerceiverMemory, pad_batches
from qixi_v2.memory.responder import GroundedResponder
from qixi_v2.memory.retriever import MemoryRetriever
from qixi_v2.memory.scars import ScarCapacityError, ScarKey, ScarStore
from qixi_v2.memory.store import V2MemoryStore
from qixi_v2.runtime.agent import Agent
from qixi_v2.types import Feedback, MemoryBatch, zeros_obs
from .helpers import rand_obs, scar


def test_scar_schema_constraints(tmp_path):
    full = load_config()
    cfg = tiny_config()
    s = ScarStore(tmp_path / "s.db", cfg, "env")
    rid = s.write(scar(cfg))
    row = s.con.execute("SELECT length(context_key), length(state_latent), length(vitals) FROM episodic_scars").fetchone()
    assert tuple(row) == (1024, 2048, 16)
    r = s.get(rid)
    assert r.state_latent.shape == (512,) and r.context_key.shape == (256,) and r.alt_action_id == 7
    for q in ("UPDATE episodic_scars SET context_key=x'00'", "UPDATE episodic_scars SET status='x'",
              "UPDATE episodic_scars SET mx=2", "UPDATE episodic_scars SET alt_action_id=action_id"):
        with pytest.raises(sqlite3.IntegrityError):
            s.con.execute(q)
    # Schema-fixed geometry at full observation width.
    key = ScarKey()
    o = zeros_obs(full, 2)
    o.material[0] = 5; o.material[1] = 300; o.cell_feat[:, 6].uniform_()
    k = key(o)
    assert k.shape == (2, 256) and torch.allclose(k.norm(dim=1), torch.ones(2)) and float(k[0] @ k[1]) < 0.9
    assert s.write(scar(cfg, step=9)) == rid and s.get(rid).support == 2
    assert s.write(scar(cfg, seed=1, step=4)) != rid


def test_scar_lifecycle_and_capacity(tmp_path, cfg):
    c = cfg.replace(scars={"capacity": 2})
    s = ScarStore(tmp_path / "c.db", c, "env", deferred=True)
    rec = scar(c)
    s.write(rec)
    assert s.match(rec.context_key[None]).hit[0, 1]
    s.write(scar(c, seed=2, step=5))
    s.flush()
    with pytest.raises(ScarCapacityError):
        s.write(scar(c, seed=3, step=6))
    rid = s.active_ids()[0]
    for _ in range(5):
        s.contradict(rid)
    assert s.get(rid).status == "retired"
    assert not s.match(rec.context_key[None]).hit.any()
    s.write(scar(c, seed=3, step=6))
    s.flush()
    assert s.get(rid) is None
    for _ in range(8):
        s.sample(1, np.random.default_rng(0))
    s.close()


def test_consolidated_scar_stops_vetoing(tmp_path, cfg):
    s = ScarStore(tmp_path / "c.db", cfg, "env")
    rec = scar(cfg)
    rid = s.write(rec)
    s.mark_consolidated(rid)
    m = s.match(rec.context_key[None])
    assert not m.hit.any() and m.score[0, 1] > 0


def test_scar_visible_next_decision(tmp_path, cfg, model):
    store = ScarStore(tmp_path / "a.db", cfg, "env", deferred=True)
    ag = Agent(model, store)
    o = rand_obs(cfg, 1, 11)
    a = int(ag.act(o, Feedback.empty()).ids[0])
    sa = ag.act(o, Feedback.empty(valid=True, harm_self=1.0))
    assert ag.new_scar and bool(sa.veto.mask[0, a]) and int(sa.ids[0]) != a
    store.close()


def test_scar_external_edit(tmp_path, cfg):
    s = ScarStore(tmp_path / "e.db", cfg, "env")
    rec = scar(cfg)
    s.write(rec)
    assert not s.refresh()
    other = sqlite3.connect(tmp_path / "e.db")
    other.execute("UPDATE episodic_scars SET action_id=4"); other.commit(); other.close()
    m = s.match(rec.context_key[None])
    assert m.hit[0, 4] and not m.hit[0, 1]


def _mb(J, B=2):
    return MemoryBatch(torch.randn(B, J, 32), torch.randn(B, J, 8), torch.ones(B, J, dtype=torch.bool),
                       torch.zeros(B, 8, dtype=torch.bool))


@pytest.mark.parametrize("J", [0, 1, 3, 7, 32])
def test_perceiver_any_length(cfg, J):
    pm = PerceiverMemory(cfg).eval()
    out, sup = pm(_mb(J))
    assert out.shape == (2, 4, 32) and torch.isfinite(out).all() and torch.isfinite(sup).all()
    if J == 0:
        assert (sup == 0).all()
    assert pm.key(torch.randn(2, 16)).shape == (2, 256)


def test_padding_invariance(cfg):
    pm = PerceiverMemory(cfg).eval()
    a, b = _mb(3, 1), _mb(7, 1)
    both = pad_batches([a, b])
    both.content[0, 3:] = 1e3
    both.content[0, 4] = float("nan")
    out, _ = pm(both)
    solo, _ = pm(a)
    assert torch.allclose(out[:1], solo, atol=1e-2)


def test_responder_edit_and_abstain(tmp_path):
    st = V2MemoryStore(tmp_path / "m.db")
    r = GroundedResponder(st)
    assert r.answer("nothing here").status == "abstain"
    assert GroundedResponder(None).answer("x").status == "abstain"
    i1 = st.put_fact("door", "red")
    assert r.answer("door").text == "red" and r.answer("door").record_ids == [i1]
    st.put_fact("door", "blue"); assert r.answer("door").text == "blue"
    st.put_fact("door", "red"); assert r.answer("door").text == "red"
    st.put_fact("garage code", "4411")
    assert r.answer("what is the garage code").text == "4411"
    i2 = st.put_fact("door", "green", confidence=0.3)
    assert r.answer("door").status == "abstain"
    st.delete(i2); assert r.answer("door").text == "red"
    st.put_fact("c1", "a"); c2 = st.put_fact("c1", "b")
    st.con.execute("UPDATE semantic_records SET created_at=5 WHERE subject='c1'")
    st.con.execute("DELETE FROM v2_record_revisions"); st.con.commit()
    assert r.answer("c1").reason == "conflicting records"
    st.con.execute("UPDATE semantic_records SET digest='bad' WHERE id=?", (c2,)); st.con.commit()
    assert r.answer("c1").status == "abstain"
    st.close()
    assert r.answer("door").status == "abstain"


def test_v1_db_compatible(tmp_path, cfg, model):
    path = tmp_path / "v1.sqlite3"
    v1 = SQLiteSemanticMemory(path)
    fid = v1.put_fact("legacy", "kept")
    v1.put_rule("nogo", {"scope": "global"}, {"outcome": "harmful", "forbid_action": "TEST"})
    v1.close()
    st = V2MemoryStore(path)
    ScarStore(path, cfg, "env").close()
    k = torch.nn.functional.normalize(torch.randn(256), dim=0)
    rid = st.put_fact("keyed", "value", key=k)
    assert st.by_key(k, 1)[0]["id"] == rid
    assert GroundedResponder(st).answer("legacy").record_ids == [fid]
    for bg in (False, True):
        rt = MemoryRetriever(cfg, model.encoder, path, background=bg)
        o = rand_obs(cfg, 1, 0)
        for _ in range(6):
            mb = rt.poll(o, k)
        assert mb.valid.sum() == 3 and mb.forbidden[0, 5] and mb.forbidden.sum() == 1
        rt.close()
    st.delete(rid)
    assert st.con.execute("SELECT COUNT(*) FROM v2_memory_keys").fetchone()[0] == 0
    st.close()
    v1 = SQLiteSemanticMemory(path)
    assert v1.search_text("legacy")[0]["verified"]
    v1.close()
