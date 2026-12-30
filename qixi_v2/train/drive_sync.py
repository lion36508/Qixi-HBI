"""Background upload of headless checkpoints to Google Drive through rclone.

Layout: <remote>/step_XXXXXXXX/rank{0,1}/step_XXXXXXXX/* plus drive_index.json,
which is written last and marks the checkpoint complete. Only step_XXXXXXXX
directories directly under the configured root are ever deleted. Protected copies
named resume-step_XXXXXXXX are resume candidates but are never pruned.
"""
from __future__ import annotations

import base64
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import threading
import time
import zipfile

ROOT = "gdrive:qixi_v2_runs/headless"
MARK = "drive_index.json"
CONF_NAME = "rclone_conf.b64"
STEP = re.compile(r"^step_(\d{8})/?$")
CAND = re.compile(r"^(?:resume-)?step_(\d{8})/?$")


def _scrub(s):
    s = re.sub(r"(ya29\.|1//)[\w\-.\/]+", "[hidden]", s or "")
    s = re.sub(r'(access_token|refresh_token|token|client_secret)"?\s*[:=]\s*\S+', r"\1=[hidden]", s)
    return " | ".join(l for l in s.strip().splitlines() if "client_id" not in l)[-400:]


def find_conf(inp):
    for d, _, fs in os.walk(inp, followlinks=True):
        if CONF_NAME in fs:
            return os.path.join(d, CONF_NAME)
    return None


def ensure_rclone(home):
    exe = shutil.which("rclone")
    if exe:
        return exe
    exe = os.path.join(home, "rclone")
    if os.path.exists(exe):
        return exe
    arch = {"x86_64": "amd64", "aarch64": "arm64"}[platform.machine()]
    z = os.path.join(home, "rclone.zip")
    subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", z, f"https://downloads.rclone.org/rclone-current-linux-{arch}.zip"],
                   check=True, timeout=300)
    with zipfile.ZipFile(z) as f:
        name = next(n for n in f.namelist() if n.endswith("/rclone"))
        with f.open(name) as a, open(exe, "wb") as b:
            shutil.copyfileobj(a, b)
    os.remove(z)
    os.chmod(exe, 0o755)
    return exe


def setup(inp, home, log, root=ROOT, keep=3):
    """Returns a DriveSync or None when no rclone config is attached."""
    src = find_conf(inp)
    if not src:
        return None
    d = os.path.join(home, "rc")
    os.makedirs(d, mode=0o700, exist_ok=True)
    conf = os.path.join(d, "rclone.conf")
    with open(src, "rb") as f:
        data = base64.b64decode(f.read().strip())
    fd = os.open(conf, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return DriveSync(ensure_rclone(d), conf, os.path.join(home, "drive_stage"), log, root, keep)


def _files(d):
    return {os.path.relpath(os.path.join(a, f), d): os.path.getsize(os.path.join(a, f))
            for a, _, fs in os.walk(d) for f in fs if f != MARK}


def _drop_cache(d):
    """Advise the kernel to release clean cached pages. Files and their contents stay unchanged."""
    advise = getattr(os, "posix_fadvise", None)
    if advise is None or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    for a, _, fs in os.walk(d):
        for f in fs:
            p = os.path.join(a, f)
            try:
                fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
                try:
                    if stat.S_ISREG(os.fstat(fd).st_mode):
                        advise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass


class DriveSync:
    def __init__(self, exe, conf, stage, log, root=ROOT, keep=3):
        self.exe, self.conf, self.stage, self.log = exe, conf, stage, log
        self.root, self.keep = root.rstrip("/"), keep
        if not self.root.endswith("/headless"):
            raise ValueError("drive root must end in /headless")
        os.makedirs(stage, exist_ok=True)
        self.cv = threading.Condition()
        self.pending = None      # (step, dir)
        self.busy = None
        self.seen = 0
        self.done = 0
        self.failed = 0
        self.closed = False
        self.proc = None
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def rc(self, *args, timeout=600, track=False):
        cmd = [self.exe, "--config", self.conf, "--ask-password=false", "--retries", "3", "--low-level-retries", "5", "--tpslimit", "1", "--tpslimit-burst", "2", *args]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL,
                             env={**os.environ, "GOMEMLIMIT": os.environ.get("GOMEMLIMIT", "600MiB")})
        if track:
            self.proc = p
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.kill(); p.communicate()
            raise RuntimeError(f"rclone {args[0]} timed out")
        finally:
            if track:
                self.proc = None
        return p.returncode, out, _scrub(err)

    def steps(self):
        code, out, err = self.rc("lsf", "--dirs-only", self.root, timeout=180)
        if code == 3 or (code and "not found" in err.lower()):
            return []
        if code:
            raise RuntimeError(f"listing Drive failed: {err}")
        return sorted(int(m.group(1)) for m in map(STEP.match, out.split()) if m)

    def path(self, step):
        return f"{self.root}/step_{step:08d}"

    def index(self, step, folder=None):
        code, out, err = self.rc("cat", f"{folder or self.path(step)}/{MARK}", timeout=180)
        if code:
            if code in (3, 4) or "not found" in err.lower():
                return None
            raise RuntimeError(f"reading Drive index failed: {err}")
        try:
            i = json.loads(out)
        except ValueError:
            return None
        return i if i.get("step") == step and i.get("files") else None

    # ------------------------------------------------------------ download
    def find_latest(self, newer_than=0, name=""):
        """Newest complete checkpoint above newer_than as (step, folder, index), or None.
        With 'name' only that folder under the root is considered and it must be complete."""
        if name:
            m = CAND.match(name)
            if not m:
                raise ValueError(f"not a checkpoint folder name: {name!r}")
            cands = [(int(m.group(1)), name.rstrip("/"))]
        else:
            code, out, err = self.rc("lsf", "--dirs-only", self.root, timeout=180)
            if code == 3 or (code and "not found" in err.lower()):
                return None
            if code:
                raise RuntimeError(f"listing Drive failed: {err}")
            cands = sorted(((int(m.group(1)), m.group(0).rstrip("/")) for m in map(CAND.match, out.split()) if m),
                           reverse=True)
        for step, n in cands:
            if step <= newer_than:
                break
            folder = f"{self.root}/{n}"
            i = self.index(step, folder)
            if i:
                return step, folder, i
            if name:
                raise RuntimeError(f"Drive checkpoint {name} is missing or incomplete")
        return None

    def fetch_latest(self, dest, newer_than=0, name=""):
        """Download the newest complete checkpoint. Returns (step, [rank dirs]) or (0, [])."""
        c = self.find_latest(newer_than, name)
        if not c:
            return 0, []
        step, folder, i = c
        d = os.path.join(dest, f"step_{step:08d}")
        shutil.rmtree(d, ignore_errors=True)
        t0 = time.time()
        self.log(f"drive: downloading checkpoint {step} ({i['bytes'] / 1e9:.2f} GB) from {folder}")
        code, _, err = self.rc("copy", folder, d, "--transfers", "8", "--exclude", MARK, timeout=3600)
        got = _files(d) if os.path.isdir(d) else {}
        if code or any(got.get(f) != n for f, n in i["files"].items()):
            raise RuntimeError(f"drive download of {step} failed: {err or 'size mismatch'}")
        self.seen = self.done = step
        self.log(f"drive: downloaded checkpoint {step} in {time.time() - t0:.0f}s")
        return step, [os.path.join(d, f"rank{r}", f"step_{step:08d}") for r in (0, 1)]

    # ------------------------------------------------------------ upload
    def offer(self, srcs):
        """Queue a finished checkpoint (both rank dirs). Never blocks on the network."""
        step = int(os.path.basename(srcs[0])[5:])
        if step <= self.seen:
            return
        d = os.path.join(self.stage, f"step_{step:08d}")
        try:
            shutil.rmtree(d, ignore_errors=True)
            for r, s in enumerate(srcs):
                o = os.path.join(d, f"rank{r}", os.path.basename(s))
                os.makedirs(o)
                for f in os.listdir(s):   # hard links survive the trainer pruning its copy
                    try:
                        os.link(os.path.join(s, f), os.path.join(o, f))
                    except FileNotFoundError:
                        raise
                    except OSError:
                        shutil.copy2(os.path.join(s, f), os.path.join(o, f))
        except OSError as e:
            shutil.rmtree(d, ignore_errors=True)
            self.log(f"drive: could not stage checkpoint {step}: {type(e).__name__}")
            return
        self.seen = step
        with self.cv:
            if self.pending:
                self.log(f"drive: skipping checkpoint {self.pending[0]}, newer {step} is ready")
                shutil.rmtree(self.pending[1], ignore_errors=True)
            self.pending = (step, d)
            self.cv.notify_all()

    def _loop(self):
        while True:
            with self.cv:
                while not self.pending and not self.closed:
                    self.cv.wait()
                if not self.pending:
                    return
                self.busy, self.pending = self.pending, None
            step, d = self.busy
            try:
                self._upload(step, d)
                self.done = step
                try:
                    self._prune()
                except Exception as e:
                    self.log(f"drive: prune failed: {_scrub(str(e))}")
            except Exception as e:
                self.failed += 1
                self.log(f"drive: upload FAILED for checkpoint {step}: {_scrub(str(e))}")
            shutil.rmtree(d, ignore_errors=True)
            with self.cv:
                self.busy = None
                self.cv.notify_all()

    cache_interval = 10.0

    def _upload(self, step, d):
        """Upload while releasing checkpoint file pages, which otherwise accumulate in host memory."""
        stop = threading.Event()

        def clean():
            while True:
                try:
                    _drop_cache(self.stage)
                except Exception:
                    pass
                if stop.wait(self.cache_interval):
                    return

        th = threading.Thread(target=clean, daemon=True)
        try:
            th.start()
        except RuntimeError:
            th = None
        try:
            return self._upload_files(step, d)
        finally:
            stop.set()
            if th is not None:
                th.join()
            try:
                _drop_cache(self.stage)
            except Exception:
                pass

    def _upload_files(self, step, d):
        files = _files(d)
        tot = sum(files.values())
        t0 = time.time()
        dst = self.path(step)
        self.log(f"drive: uploading checkpoint {step} ({tot / 1e9:.2f} GB) to {dst}")
        code, _, err = self.rc("copy", d, dst, "--transfers", "4", "--drive-chunk-size", "32M", "--buffer-size", "4M", timeout=5400, track=True)
        if code:
            raise RuntimeError(err or f"rc={code}")
        code, out, err = self.rc("lsjson", "-R", "--files-only", dst, timeout=300)
        got = {e["Path"]: e["Size"] for e in json.loads(out)} if not code else {}
        if any(got.get(f) != n for f, n in files.items()):
            raise RuntimeError(err or "size mismatch after upload")
        with tempfile.TemporaryDirectory() as t:
            mp = os.path.join(t, MARK)
            with open(mp, "w") as f:
                json.dump({"step": step, "bytes": tot, "files": files, "mode": "ep2", "time": time.time()}, f)
            code, _, err = self.rc("copyto", mp, f"{dst}/{MARK}")
            if code:
                raise RuntimeError(err)
        self.log(f"drive: uploaded checkpoint {step} ({tot / 1e9:.2f} GB) in {time.time() - t0:.0f}s")

    def _prune(self):
        steps = self.steps()
        complete = [s for s in reversed(steps)]
        kept, drop = [], []
        for s in complete:
            if len(kept) < self.keep:
                if s == self.done or self.index(s):
                    kept.append(s)
                elif s < self.done:
                    drop.append(s)
            else:
                drop.append(s)
        if len(kept) < self.keep:
            drop = [s for s in drop if s < self.done and not self.index(s)]
        for s in drop:
            code, _, err = self.rc("purge", self.path(s), "--drive-use-trash=false")
            self.log(f"drive: removed old checkpoint {s}" if not code else f"drive: could not remove {s}: {err}")

    def offer_final(self, srcs):
        """Queue the final end-of-session checkpoint with top priority.
        If an older checkpoint is currently uploading, abort that older upload so
        the final checkpoint gets the entire shutdown window."""
        step = int(os.path.basename(srcs[0])[5:])
        self.offer(srcs)
        with self.cv:
            if self.busy and self.busy[0] < step:
                old_step = self.busy[0]
                p = self.proc
                if p is not None:
                    self.log(f"drive: aborting older upload {old_step} to prioritize final checkpoint {step}")
                    try:
                        p.kill()
                    except OSError:
                        pass

    def close(self, timeout):
        """Wait up to 'timeout' seconds for queued uploads."""
        end = time.time() + timeout
        with self.cv:
            while (self.pending or self.busy) and time.time() < end:
                self.cv.wait(min(5, max(0.01, end - time.time())))
            left = self.busy or self.pending
            self.closed = True
            self.pending = None
            self.cv.notify_all()
        if left:
            self.log(f"drive: upload of checkpoint {left[0]} unfinished at shutdown")
            p = self.proc
            if p:
                p.kill()
        return self.done
