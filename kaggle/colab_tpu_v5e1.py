"""Background launcher for Google Colab FREE TPU v5e-1 (16 GiB HBM, 47 GiB RAM).

Zero-compromise lossless training resuming from step 8162:
- Core weights + core AdamW stay fp32 on TPU HBM (~1.37 GB).
- Bank compute weights stay bf16 on TPU HBM (~3.76 GB).
- Bank fp32 masters + fp32 AdamW m/v stay in Host RAM (~22.56 GB, zero duplication).
- Periodic 50-min + final checkpoint backup to DISTINCT Drive folder:
  /content/drive/MyDrive/qixi_v2_runs/colab_v5e1/step_XXXXXXXX (keeps 2 newest).
- No secrets embedded or printed.
"""
import fcntl
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

Q_REPO = "https://github.com/lion36508/Qixi-HBI"
Q_BRANCH = "tpu-path"
Q_STEP = 8162
Q_BATCH = 16
Q_GRAD_ACCUM = 6   # global batch = 96 (exact GPU step-8162 parity)
Q_HOURS = 1.08     # ~65 min training inside Colab's 90-min runtime (leaves ~25 min for final save+Drive copy)
Q_EVERY_MIN = 50.0 # periodic Drive backup at 50 min
Q_KEEP_DRIVE = 2
Q_DRIVE_MOUNT = Path("/content/drive")
Q_DRIVE_MY = Q_DRIVE_MOUNT / "MyDrive"
Q_DRIVE_OUT_REL = "qixi_v2_runs/colab_v5e1"
Q_SRC_CANDIDATES = (
    "qixi_v2_runs/headless/gpu-b-final-step_00008162",
    "qixi_v2_runs/headless/final-gpu-step_00008162",
)
Q_LOCAL_CKPT = Path("/content/qixi_ckpt_8162")
Q_WORK_DIR = Path("/content/qixi_colab_work")
Q_REPO_DIR = Path("/content/qixi_repo")
Q_LOG = Path("/content/qixi_colab.log")
Q_STATUS = Path("/content/qixi_colab_status.json")
Q_LOCK = Path("/tmp/qixi_colab_tpu.lock")
Q_JST = timezone(timedelta(hours=9))


def _say(*a):
    print("[colab-launch]", *a, flush=True)


def _jst(t):
    return datetime.fromtimestamp(t, Q_JST).strftime("%Y-%m-%d %H:%M JST")


def _write_json(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def _ensure_drive():
    if Q_DRIVE_MY.is_dir():
        _say("Google Drive already mounted at /content/drive/MyDrive")
        return
    from google.colab import drive
    _say("Mounting Google Drive at /content/drive ...")
    drive.mount(str(Q_DRIVE_MOUNT))
    if not Q_DRIVE_MY.is_dir():
        raise RuntimeError("Google Drive mount failed: /content/drive/MyDrive not found")


def _find_drive_ckpt() -> tuple[Path, dict]:
    for rel in Q_SRC_CANDIDATES:
        d = Q_DRIVE_MY / rel
        idx_p = d / "drive_index.json"
        if idx_p.is_file():
            idx = json.loads(idx_p.read_text())
            if int(idx.get("step", 0)) == Q_STEP and idx.get("files"):
                return d, idx
    raise RuntimeError(f"Step {Q_STEP} checkpoint with drive_index.json not found under {Q_SRC_CANDIDATES}")


def _copy_and_verify_ckpt(src: Path, idx: dict, dst: Path):
    dst.mkdir(parents=True, exist_ok=True)
    files = idx["files"]
    t0 = time.time()
    copied = 0
    for rel, expected_sz in sorted(files.items()):
        s = src / rel
        t = dst / rel
        if not s.is_file():
            raise RuntimeError(f"Missing Drive checkpoint file: {s}")
        if s.stat().st_size != expected_sz:
            raise RuntimeError(f"Drive file size mismatch for {rel}: {s.stat().st_size} != {expected_sz}")
        t.parent.mkdir(parents=True, exist_ok=True)
        if not (t.is_file() and t.stat().st_size == expected_sz):
            shutil.copy2(s, t)
            copied += 1
        if t.stat().st_size != expected_sz:
            raise RuntimeError(f"Local copy size mismatch for {rel}")
    for r in (0, 1):
        mp = dst / f"rank{r}" / f"step_{Q_STEP:08d}" / "manifest.json"
        if not mp.is_file() or int(json.loads(mp.read_text())["step"]) != Q_STEP:
            raise RuntimeError(f"Manifest check failed: {mp}")
    _say(f"verified step {Q_STEP} local copy at {dst} ({len(files)} files, copied {copied}, {time.time()-t0:.1f}s)")


def _ensure_torch_xla():
    if importlib.util.find_spec("torch_xla") is not None:
        return
    _say("torch_xla not found; installing torch_xla[tpu] ...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "torch_xla[tpu]",
         "-f", "https://storage.googleapis.com/libtpu-releases/index.html"],
        check=True, timeout=600, stdin=subprocess.DEVNULL,
    )


def _clone_repo(commit: str):
    if Q_REPO_DIR.exists():
        shutil.rmtree(Q_REPO_DIR)
    subprocess.run(["git", "clone", "-q", "-b", Q_BRANCH, Q_REPO, str(Q_REPO_DIR)],
                   check=True, timeout=300, stdin=subprocess.DEVNULL)
    if commit:
        subprocess.run(["git", "-C", str(Q_REPO_DIR), "checkout", "-q", "--detach", commit],
                       check=True, timeout=120, stdin=subprocess.DEVNULL)


def _worker(commit: str, lock_fd: int):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    _ = lock_fd
    t0 = time.time()
    status = json.loads(Q_STATUS.read_text()) if Q_STATUS.exists() else {}
    status.update(status="preparing", pid=os.getpid())
    _write_json(Q_STATUS, status)
    rc = 1
    try:
        src, idx = _find_drive_ckpt()
        _say(f"using Drive checkpoint {src}")
        _copy_and_verify_ckpt(src, idx, Q_LOCAL_CKPT)
        _ensure_torch_xla()
        _clone_repo(commit)
        sys.path.insert(0, str(Q_REPO_DIR))
        os.environ["PJRT_DEVICE"] = "TPU"
        from qixi_v2.train.tpu_offload import run_colab_tpu
        elapsed_h = (time.time() - t0) / 3600.0
        rem_h = max(0.25, Q_HOURS - elapsed_h)
        drive_out = Q_DRIVE_MY / Q_DRIVE_OUT_REL
        drive_out.mkdir(parents=True, exist_ok=True)
        run_colab_tpu(
            repo_dir=str(Q_REPO_DIR),
            work_dir=str(Q_WORK_DIR),
            resume_root=str(Q_LOCAL_CKPT),
            drive_out=str(drive_out),
            status_file=str(Q_STATUS),
            batch=Q_BATCH,
            grad_accum=Q_GRAD_ACCUM,
            precision="bf16",
            hours=rem_h,
            every_min=Q_EVERY_MIN,
            keep_drive=Q_KEEP_DRIVE,
        )
        rc = 0
    except BaseException:
        traceback.print_exc()
        rc = 1
    finally:
        cur = json.loads(Q_STATUS.read_text()) if Q_STATUS.exists() else {}
        cur.update(status="complete" if rc == 0 else "error", exit_code=rc, finished=time.time())
        _write_json(Q_STATUS, cur)
        _say(f"worker exited rc={rc}")


def launch(source_text: str, commit: str = ""):
    _ensure_drive()
    src, _ = _find_drive_ckpt()
    lock = open(Q_LOCK, "a+")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            cur = json.loads(Q_STATUS.read_text()) if Q_STATUS.exists() else {}
            _say(f"already running (pid={cur.get('pid')}); not starting a duplicate.")
            return None

        script_path = Path("/tmp/qixi_colab_launcher.py")
        script_path.write_text(source_text)
        now = time.time()
        _write_json(Q_STATUS, {
            "status": "starting", "started": now, "commit": commit,
            "src_drive": str(src), "drive_out": str(Q_DRIVE_MY / Q_DRIVE_OUT_REL),
            "train_end_jst": _jst(now + Q_HOURS * 3600),
            "first_backup_jst": _jst(now + Q_EVERY_MIN * 60),
        })
        env = dict(os.environ, PYTHONUNBUFFERED="1", PJRT_DEVICE="TPU")
        for k in ("GITHUB_TOKEN", "GH_TOKEN"):
            env.pop(k, None)
        with open(Q_LOG, "ab", buffering=0) as lf:
            p = subprocess.Popen(
                [sys.executable, "-u", str(script_path), "--worker", commit, str(lock.fileno())],
                env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True, pass_fds=(lock.fileno(),),
            )
        _say(f"started detached TPU v5e-1 training pid={p.pid}, log={Q_LOG}")
        _say(f"source={src} -> backups in MyDrive/{Q_DRIVE_OUT_REL} (first ~{_jst(now + Q_EVERY_MIN * 60)}, final ~{_jst(now + Q_HOURS * 3600)})")
        return p
    finally:
        lock.close()


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        _worker(sys.argv[2], int(sys.argv[3]))
    else:
        src_txt = globals().get("_QIXI_COLAB_SRC") or (Path(__file__).read_text() if "__file__" in globals() else "")
        commit = globals().get("_QIXI_COLAB_COMMIT", "")
        launch(src_txt, commit)
