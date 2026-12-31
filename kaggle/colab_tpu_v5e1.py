"""Background launcher for Google Colab FREE TPU v5e-1 using native torch_tpu (device='tpu').

- NEVER installs torch_xla (asserts torch_xla is absent and libtpu >= 0.0.50).
- Fails loudly if native TPU device ('tpu') is unavailable (never silently falls back to CPU).
- Reuses already-verified /content/qixi_ckpt_8162 without re-copying from Drive.
- Wall-clock JST timing (default backup ~14:48 JST, final save+backup ~14:57 JST -> done by ~15:05 JST;
  configurable via QIXI_BACKUP_JST, QIXI_END_JST, QIXI_HOURS, QIXI_EVERY_MIN).
- Writes backups ONLY to MyDrive/qixi_v2_runs/colab_v5e1/step_XXXXXXXX (keeps 2 newest).
"""
import fcntl
import importlib.metadata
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
Q_GRAD_ACCUM = 6
Q_EVERY_MIN = 50.0
Q_BACKUP_JST = os.environ.get("QIXI_BACKUP_JST", "14:48")
Q_END_JST = os.environ.get("QIXI_END_JST", "14:57")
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


def _write_json(path: Path, data: dict):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def _ver_tuple(v: str) -> tuple[int, ...]:
    out = []
    for p in v.split("."):
        num = "".join(ch for ch in p if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out)


def _assert_tpu_env():
    # 1. Assert torch_xla is NOT installed (never install torch_xla on torch 2.14 + torch_tpu!)
    if importlib.util.find_spec("torch_xla") is not None:
        raise RuntimeError(
            "torch_xla is installed and conflicts with torch_tpu/libtpu! "
            "Run: !pip uninstall -y torch_xla && pip install 'libtpu>=0.0.50'"
        )
    # 2. Assert libtpu >= 0.0.50
    try:
        lt_ver = importlib.metadata.version("libtpu")
    except importlib.metadata.PackageNotFoundError as e:
        raise RuntimeError("libtpu not installed; run: !pip install 'libtpu>=0.0.50'") from e
    if _ver_tuple(lt_ver) < (0, 0, 50):
        raise RuntimeError(f"libtpu {lt_ver} < 0.0.50; run: !pip install 'libtpu>=0.0.50'")
    # 3. Assert torch_tpu is installed (do NOT initialize TPU in notebook parent process; worker owns TPU!)
    if importlib.util.find_spec("torch_tpu") is None:
        raise RuntimeError("torch_tpu is not installed in this runtime. Select TPU v5e-1 runtime.")
    _say(f"TPU env verified: torch_tpu present, libtpu={lt_ver}, no torch_xla")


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


def _verify_local_ckpt(dst: Path, idx: dict) -> bool:
    for rel, expected_sz in idx["files"].items():
        t = dst / rel
        if not t.is_file() or t.stat().st_size != expected_sz:
            return False
    for r in (0, 1):
        mp = dst / f"rank{r}" / f"step_{Q_STEP:08d}" / "manifest.json"
        if not mp.is_file() or int(json.loads(mp.read_text())["step"]) != Q_STEP:
            return False
    return True


def _ensure_local_ckpt(src: Path, idx: dict, dst: Path):
    if _verify_local_ckpt(dst, idx):
        _say(f"reusing already-verified local checkpoint at {dst} ({len(idx['files'])} files, 0 copied)")
        return
    dst.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    copied = 0
    for rel, expected_sz in sorted(idx["files"].items()):
        s = src / rel
        t = dst / rel
        if not s.is_file() or s.stat().st_size != expected_sz:
            raise RuntimeError(f"Drive file missing or size mismatch: {s}")
        t.parent.mkdir(parents=True, exist_ok=True)
        if not (t.is_file() and t.stat().st_size == expected_sz):
            shutil.copy2(s, t)
            copied += 1
        if t.stat().st_size != expected_sz:
            raise RuntimeError(f"Local copy size mismatch: {rel}")
    if not _verify_local_ckpt(dst, idx):
        raise RuntimeError(f"Local checkpoint verification failed at {dst}")
    _say(f"verified step {Q_STEP} local copy at {dst} (copied {copied} files in {time.time()-t0:.1f}s)")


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
    status = json.loads(Q_STATUS.read_text()) if Q_STATUS.exists() else {}
    status.update(status="preparing", pid=os.getpid())
    _write_json(Q_STATUS, status)
    rc = 1
    try:
        _assert_tpu_env()
        src, idx = _find_drive_ckpt()
        _ensure_local_ckpt(src, idx, Q_LOCAL_CKPT)
        _clone_repo(commit)
        sys.path.insert(0, str(Q_REPO_DIR))
        from qixi_v2.train.tpu_offload import run_colab_tpu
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
            hours=None,
            every_min=Q_EVERY_MIN,
            end_jst=Q_END_JST,
            backup_jst=Q_BACKUP_JST,
            keep_drive=Q_KEEP_DRIVE,
            require_tpu=True,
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
    _assert_tpu_env()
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
            "backup_jst": Q_BACKUP_JST, "end_jst": Q_END_JST,
        })
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        for k in ("GITHUB_TOKEN", "GH_TOKEN"):
            env.pop(k, None)
        with open(Q_LOG, "wb", buffering=0) as lf:
            p = subprocess.Popen(
                [sys.executable, "-u", str(script_path), "--worker", commit, str(lock.fileno())],
                env=env, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True, pass_fds=(lock.fileno(),),
            )
        _say(f"started detached native torch_tpu training pid={p.pid}, log={Q_LOG}")
        _say(f"backups -> MyDrive/{Q_DRIVE_OUT_REL} (periodic ~{Q_BACKUP_JST} JST, final stop ~{Q_END_JST} JST)")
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
