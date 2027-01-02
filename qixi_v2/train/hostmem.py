"""Host-RAM helpers for the headless trainer: compact replay, streaming replay
serialization in the legacy blob layout, and memory probes.

The probes at the top need only the standard library (the supervisor loads this
file directly); torch is imported lazily.
"""
from __future__ import annotations

import ctypes
import gc
import io
import os
import pickle
import tempfile


# ------------------------------------------------------------------ probes
def _kb(path, keys):
    out = {}
    try:
        with open(path) as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in keys:
                    out[k] = int(v.split()[0]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return out


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return ""


def host():
    """(total, available) host bytes, honouring a cgroup limit when there is one."""
    m = _kb("/proc/meminfo", ("MemTotal", "MemAvailable"))
    total, avail = m.get("MemTotal", 0), m.get("MemAvailable", 0)
    for lim_f, cur_f, stat_f, key in (
            ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory.stat", "inactive_file"),
            ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes",
             "/sys/fs/cgroup/memory/memory.stat", "total_inactive_file")):
        lim, cur = _read(lim_f), _read(cur_f)
        if lim.isdigit() and cur.isdigit() and 0 < int(lim) < total:
            cache = 0
            for line in _read(stat_f).splitlines():
                k, _, v = line.partition(" ")
                if k == key and v.isdigit():
                    cache = int(v)
            total, avail = int(lim), min(avail, max(0, int(lim) - int(cur) + cache))
    return total, avail


def oom_kills():
    """Kernel OOM-kill counter, or None when it cannot be read."""
    for path, key in (("/sys/fs/cgroup/memory.events", "oom_kill"), ("/sys/fs/cgroup/memory/memory.oom_control", "oom_kill"),
                      ("/proc/vmstat", "oom_kill")):
        for line in _read(path).splitlines():
            k, _, v = line.partition(" ")
            if k == key and v.isdigit():
                return int(v)
    return None


def rss(pid="self"):
    """(current, peak) resident bytes of a process."""
    m = _kb(f"/proc/{pid}/status", ("VmRSS", "VmHWM"))
    return m.get("VmRSS", 0), m.get("VmHWM", 0)


def group_rss(pgid):
    """Resident bytes of each process in a process group, largest first."""
    out = []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                if os.getpgid(int(d)) == pgid:
                    out.append(rss(d)[0])
            except OSError:
                pass
    return sorted((v for v in out if v), reverse=True)


def gb(n):
    return f"{n / 1e9:.1f}"


def trim():
    """Return freed heap pages to the OS."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


# ------------------------------------------------------------------ compact replay
class Interner:
    """Shares identical small tensors and Feedback records between transitions.
    Stored replay records are never mutated in place."""

    def __init__(self, limit=20000):
        import numpy as np
        import torch
        from ..types import Feedback
        self.np, self.torch, self.FB = np, torch, Feedback
        self.names = list(vars(Feedback.empty()))
        self.limit = limit
        self.t, self.f, self.out = {}, {}, {}

    def tensor(self, a):
        key = (a.dtype.str, a.shape, a.tobytes())
        v = self.t.get(key)
        if v is None:
            v = self.torch.from_numpy(a.copy())
            if len(self.t) >= self.limit:
                self.t.clear()
            self.t[key] = v
        return v

    def feedback(self, d):
        if not isinstance(d, dict) or any(type(a) is not self.np.ndarray for a in d.values()):
            return self.value(d)
        key = tuple((k, a.dtype.str, a.shape, a.tobytes()) for k, a in d.items())
        v = self.f.get(key)
        if v is None:
            v = self.FB(**{k: self.tensor(a) for k, a in d.items()})
            if len(self.f) >= self.limit // 4:
                self.f.clear()
            self.f[key] = v
        return v

    def value(self, v):
        if isinstance(v, self.np.ndarray):
            return self.tensor(v)
        return self.feedback(v) if isinstance(v, dict) else v

    def enc(self, v):
        if self.torch.is_tensor(v):
            c = self.out.get(id(v))
            if c is not None and c[0] is v:
                return c[1]
            x = v.detach().cpu()
            a = (x.float() if x.dtype == self.torch.bfloat16 else x).numpy()
            if len(self.out) < self.limit:
                self.out[id(v)] = (v, a)
            return a
        if isinstance(v, self.FB):
            c = self.out.get(id(v))
            if c is not None and c[0] is v:
                return c[1]
            d = {k: self.enc(x) for k, x in vars(v).items()}
            if len(self.out) < self.limit:
                self.out[id(v)] = (v, d)
            return d
        return v

    def compact(self, tr):
        tr.fb = self.value(self.enc(tr.fb))
        tr.fb_prev = self.value(self.enc(tr.fb_prev))
        tr.forbidden = self.value(self.enc(tr.forbidden))
        return tr


def install(buf, interner=None):
    """Compact every transition added to this buffer."""
    it = interner or Interner()
    add = type(buf).add

    def _add(tr):
        if len(it.out) >= it.limit:
            it.out.clear()
        add(buf, it.compact(tr))
    buf.add = _add
    return it


def shrink(buf, cap):
    """Lower the capacity and evict the oldest episodes now."""
    buf.capacity = max(1, int(cap))
    while buf.n > buf.capacity and len(buf.eps) > 1:
        old = buf.eps.popleft()
        buf.n -= len(old)
        if old:
            buf.open.pop(old[0].episode, None)
            buf.stamp.pop(old[0].episode, None)


# ------------------------------------------------------------------ replay blob
_HEAD, _TAIL = b"\x80\x02]", b"."


def _chunk(eps):
    """Self-contained pickle fragment that appends eps to the list on the stack."""
    buf = io.BytesIO()
    p = pickle.Pickler(buf, protocol=2)
    p.dump(eps)
    raw = buf.getvalue()
    # PROTO 2, EMPTY_LIST, BINPUT 0, MARK ... APPENDS STOP  (or APPEND for one item)
    if raw[:6] != b"\x80\x02]q\x00(" or raw[-2:] != b"e.":
        return None
    return raw[5:-1]


def _frag(part):
    frag = _chunk(part)
    if frag is None:   # single trailing episode: wrap it in MARK/APPENDS
        frag = b"(" + pickle.dumps(part[0], protocol=2)[2:-1] + b"e"
    return frag


def dump_replay(buf, limit, it, tmpdir=None, chunk=2000):
    """Legacy-compatible state: 'blob' is one pickle stream of the episode list,
    stored as a uint8 tensor backed by a scratch file. 'chunks' lets load_replay
    decode it piecewise."""
    keep, used = [], 0
    for e in reversed(buf.eps):   # newest episodes first, bounded so the checkpoint fits /kaggle/working
        used += sum(len(t.obs) + len(t.next_obs) + 1500 for t in e)
        if used > limit and keep:
            break
        keep.append(e)
    keep.reverse()
    it.out.clear()
    spans = []
    with tempfile.TemporaryFile(dir=tmpdir) as f:
        f.write(_HEAD)
        i = 0
        while i < len(keep):
            part, n = [], 0
            while i < len(keep) and (n < chunk or len(part) < 2):
                part.append([{k: it.enc(x) for k, x in vars(t).items()} for t in keep[i]])
                n += len(keep[i]); i += 1
            it.out.clear()
            frag = _frag(part)
            start = f.tell()
            f.write(frag)
            spans.append((start, len(frag)))
        f.write(_TAIL)
        size = f.tell()
        f.flush()
        blob = it.torch.from_file(f"/proc/self/fd/{f.fileno()}", False, size, dtype=it.torch.uint8)
    ids = {e[0].episode for e in keep if e}
    return {"blob": blob, "chunks": spans, "eps": [], "total": buf.total, "next": buf._next,
            "stamp": {k: v for k, v in buf.stamp.items() if k in ids}}


def _episodes(d):
    mv = memoryview(d["blob"].numpy() if hasattr(d["blob"], "numpy") else d["blob"]).cast("B")
    spans = d.get("chunks")
    if spans is None:
        eps = pickle.loads(mv)
        eps.reverse()
        while eps:
            yield eps.pop()
        return
    for start, n in spans:
        yield from pickle.loads(_HEAD + bytes(mv[start:start + n]) + _TAIL)


def _rechunk(d):
    """Split a monolithic legacy blob in a child process, so the heap it
    fragments is returned to the OS in full."""
    import json
    import subprocess
    import sys
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = tmp + "/src", tmp + "/dst"
        with open(src, "wb") as f:
            f.write(memoryview(d["blob"].numpy() if hasattr(d["blob"], "numpy") else d["blob"]).cast("B"))
        try:
            rc = subprocess.run([sys.executable, os.path.abspath(__file__), src, dst], timeout=900,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        except (OSError, subprocess.SubprocessError):
            rc = 1
        if rc:
            return d
        with open(dst + ".json") as f:
            spans = json.load(f)
        import torch
        blob = torch.from_file(dst, False, os.path.getsize(dst), dtype=torch.uint8)
    return {**d, "blob": blob, "chunks": spans}


def _rechunk_child(src, dst):
    import json
    with open(src, "rb") as f:
        eps = pickle.load(f)
    spans = []
    with open(dst, "wb") as f:
        f.write(_HEAD)
        i = 0
        while i < len(eps):
            part, n = [], 0
            while i < len(eps) and (n < 2000 or len(part) < 2):
                part.append(eps[i]); n += len(eps[i]); i += 1
            frag = _frag(part)
            spans.append((f.tell(), len(frag)))
            f.write(frag)
        f.write(_TAIL)
    with open(dst + ".json", "w") as f:
        json.dump(spans, f)


def load_replay(buf, d, it):
    from collections import deque
    from ..types import Transition
    buf.eps = deque()
    val = it.value
    if d.get("chunks") is None and len(d["blob"]) > 5e7:
        d = _rechunk(d)
    for e in _episodes(d):
        buf.eps.append([Transition(**{k: val(x) for k, x in t.items()}) for t in e])
    buf.total, buf._next, buf.stamp, buf.open = d["total"], d["next"], d["stamp"], {}
    buf.n = sum(map(len, buf.eps))
    shrink(buf, buf.capacity)

if __name__ == "__main__":
    import sys
    _rechunk_child(sys.argv[1], sys.argv[2])
