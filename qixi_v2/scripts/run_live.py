"""Live execution: python -m qixi_v2.scripts.run_live --weights model.packed.pt [--steps N]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..env.voxel_v2 import TASKS, VoxelEnvV2
from ..lifecycle.replay import ReplayBuffer, _de
from ..memory.retriever import MemoryRetriever
from ..memory.scars import ScarStore
from ..memory.store import V2MemoryStore
from ..runtime.agent import Agent
from .export_packed import load_packed, load_trainable


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, help="packed file, or a checkpoint dir with --consolidate")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--env", choices=("voxel", "minecraft"), default="voxel")
    ap.add_argument("--task", choices=TASKS, default="explore")
    ap.add_argument("--socket", default="/tmp/qixi_minecraft.sock")
    ap.add_argument("--db")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--forbid", nargs="*", default=[])
    ap.add_argument("--no-pace", action="store_true")
    ap.add_argument("--consolidate", action="store_true", help="enable sleep consolidation")
    a = ap.parse_args(argv)
    extra = None
    if a.consolidate:
        model, extra = load_trainable(a.weights, a.device)
        model.cfg = model.cfg.replace(lifecycle={"consolidation": True})
    else:
        model = load_packed(a.weights, a.device)
    cfg = model.cfg
    if a.env == "minecraft":
        from ..env.minecraft import MinecraftAdapter
        env = MinecraftAdapter(cfg, a.socket)
    else:
        env = VoxelEnvV2(cfg, a.task, length=256)
    db = a.db or cfg.memory.db_path
    store = V2MemoryStore(db)
    scars = ScarStore(db, cfg, env.env_id, a.device, deferred=True)
    retr = MemoryRetriever(cfg, model.encoder, db, a.forbid, encoder_version=getattr(model, "version", "mem-key-v1"))
    replay, sleeper = ReplayBuffer(20000), None
    if extra is not None:
        from ..lifecycle.sleep import EWC, SleepConsolidator
        anchors = [_de(t) for t in extra["anchors"]]
        held = [_de(t) for s in extra["val"] for t in s][:1000]
        ewc = EWC(cfg.lifecycle.ewc_lambda, cfg.lifecycle.ewc_gamma)
        ewc.fisher, ewc.anchor = extra["ewc"]["fisher"], extra["ewc"]["anchor"]
        sleeper = SleepConsolidator(cfg, replay, anchors, held, scars, store, ewc)

        def persist():
            from .export_packed import pack_model
            pack_model(model, half=True).save(Path(a.weights).parent / "consolidated.packed.pt")
        sleeper.on_commit = persist
    agent = Agent(model, scars, retr, a.seed, sleeper, replay, pace=not a.no_pace)

    def show(ag, fb):
        if int(ag.st.step[0]) % 10 == 0:
            print(json.dumps(ag.telemetry()), flush=True)
    try:
        agent.run(env, a.steps, a.seed, show)
    except KeyboardInterrupt:
        pass
    finally:
        print(json.dumps({"latency_ms": agent.latency.summary()}))
        retr.close(); scars.close(); store.close(); env.close()


if __name__ == "__main__":
    main()
