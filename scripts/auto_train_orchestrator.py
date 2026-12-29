"""Headless Kaggle CLI GPU training orchestrator for auto-train.

Usage:
  python scripts/auto_train_orchestrator.py [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# --- Configuration ---
PROJECT_DIR = Path(__file__).resolve().parent.parent
BUILD_DIR = PROJECT_DIR / "kaggle_build"
OUT_DIR = PROJECT_DIR / "kaggle_out"
DEFAULT_REPO_URL = "https://github.com/lion36508/Qixi-HBI.git"
DEFAULT_BRANCH = "v2-implementation"
KERNEL_NAME = os.environ.get("KAGGLE_KERNEL_SLUG", "auto-gpu-trainer").strip()
POLL_SECONDS = 90
MAX_WAIT_HOURS = 11.5


def run_cmd(cmd, cwd=PROJECT_DIR, capture=True, env=None):
    return subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        capture_output=capture,
        check=False,
        env=env,
    )


def resolve_python() -> str:
    """Prefer a Python environment that actually has torch installed."""
    candidates = [sys.executable, "/workspace/qixi-venv/bin/python"]
    for exe in candidates:
        if not exe or not Path(exe).exists():
            continue
        chk = subprocess.run(
            [exe, "-c", "import torch"],
            capture_output=True,
            text=True,
            check=False,
        )
        if chk.returncode == 0:
            return exe
    return sys.executable


def ensure_kaggle_auth() -> str:
    """Resolve Kaggle credentials from env vars or existing ~/.kaggle/kaggle.json."""
    kaggle_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    kaggle_key = os.environ.get("KAGGLE_KEY", "").strip()
    cred_file = Path.home() / ".kaggle" / "kaggle.json"

    if kaggle_user and kaggle_key:
        cred_file.parent.mkdir(parents=True, exist_ok=True)
        cred_file.write_text(json.dumps({"username": kaggle_user, "key": kaggle_key}))
        os.chmod(cred_file, 0o600)
        return kaggle_user

    if cred_file.exists():
        try:
            data = json.loads(cred_file.read_text())
            user = str(data.get("username", "")).strip()
            key = str(data.get("key", "")).strip()
            if user and key:
                os.chmod(cred_file, 0o600)
                return user
        except (OSError, ValueError):
            pass

    print(
        json.dumps(
            {
                "status": "missing_secret",
                "detail": "Set KAGGLE_USERNAME and KAGGLE_KEY or configure ~/.kaggle/kaggle.json",
            }
        )
    )
    sys.exit(2)


def cpu_smoke_test() -> dict:
    train_script = PROJECT_DIR / "train.py"
    if not train_script.exists():
        print(json.dumps({"status": "error", "stage": "smoke_test", "detail": "train.py not found"}))
        sys.exit(1)

    env = dict(os.environ)
    if not (PROJECT_DIR / "qixi_v2").is_dir() and not env.get("QIXI_V2_DIR"):
        alt_v2 = Path("/workspace/qixi-hbi")
        if (alt_v2 / "qixi_v2").is_dir():
            env["QIXI_V2_DIR"] = str(alt_v2)

    py = resolve_python()
    res = run_cmd([py, str(train_script), "--smoke-test"], env=env)
    if res.returncode != 0:
        err_tail = "\n".join((res.stderr or res.stdout).splitlines()[-30:])
        print(json.dumps({"status": "error", "stage": "smoke_test", "traceback": err_tail}))
        sys.exit(1)
    lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    try:
        return json.loads(lines[-1]) if lines else {"status": "ok"}
    except ValueError:
        return {"status": "ok", "raw": lines[-1] if lines else ""}


def prepare_kaggle_bundle(kaggle_user: str) -> Path:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    BUILD_DIR.mkdir(parents=True)

    repo_url = os.environ.get("GITHUB_REPO_URL", DEFAULT_REPO_URL).strip() or DEFAULT_REPO_URL
    repo_branch = os.environ.get("QIXI_BRANCH", DEFAULT_BRANCH).strip() or DEFAULT_BRANCH

    wrapper_code = f'''
import base64
import json
import os
import shutil
import subprocess
import sys
import traceback
import urllib.request
import zipfile
from pathlib import Path

REPORT = {{"status": "started", "metrics": {{}}, "error": ""}}
REPO_URL = os.environ.get("GITHUB_REPO_URL", {repo_url!r})
REPO_BRANCH = os.environ.get("QIXI_BRANCH", {repo_branch!r})
RCLONE_B64 = os.environ.get("RCLONE_CONF_B64", "")
DRIVE_DIR = "gdrive:auto_train_checkpoints/{KERNEL_NAME}"
LOCAL_CKPT = Path("/kaggle/working/checkpoints")
LOCAL_CKPT.mkdir(parents=True, exist_ok=True)


def install_rclone_binary() -> str | None:
    existing = shutil.which("rclone")
    if existing:
        return existing
    apt = subprocess.run(
        ["apt-get", "update", "-qq"],
        capture_output=True,
        check=False,
    )
    if apt.returncode == 0:
        subprocess.run(["apt-get", "install", "-y", "-qq", "rclone"], capture_output=True, check=False)
        existing = shutil.which("rclone")
        if existing:
            return existing
    try:
        zip_path = Path("/tmp/rclone.zip")
        extract_dir = Path("/tmp/rclone_extract")
        urllib.request.urlretrieve(
            "https://downloads.rclone.org/rclone-current-linux-amd64.zip", zip_path
        )
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(extract_dir)
        for cand in extract_dir.rglob("rclone"):
            if cand.is_file():
                target = Path("/usr/local/bin/rclone")
                try:
                    shutil.copy2(cand, target)
                    os.chmod(target, 0o755)
                    return str(target)
                except PermissionError:
                    local_bin = Path.home() / ".local" / "bin"
                    local_bin.mkdir(parents=True, exist_ok=True)
                    target = local_bin / "rclone"
                    shutil.copy2(cand, target)
                    os.chmod(target, 0o755)
                    return str(target)
    except Exception:
        return None
    return None


def setup_rclone() -> str | None:
    if not RCLONE_B64:
        return None
    rclone_bin = install_rclone_binary()
    if not rclone_bin:
        return None
    conf_dir = Path.home() / ".config" / "rclone"
    conf_dir.mkdir(parents=True, exist_ok=True)
    (conf_dir / "rclone.conf").write_bytes(base64.b64decode(RCLONE_B64))
    return rclone_bin


def sync_from_drive(rclone_bin: str | None) -> None:
    if rclone_bin:
        subprocess.run([rclone_bin, "copy", DRIVE_DIR, str(LOCAL_CKPT)], check=False)


def sync_to_drive(rclone_bin: str | None) -> None:
    if rclone_bin:
        subprocess.run([rclone_bin, "copy", str(LOCAL_CKPT), DRIVE_DIR], check=False)


def ensure_v2_checkout() -> Path | None:
    if Path("qixi_v2").is_dir():
        return Path.cwd()
    repo_dir = Path("/kaggle/working/qixi_repo")
    if not (repo_dir / "qixi_v2").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "-b", REPO_BRANCH, REPO_URL, str(repo_dir)],
            check=True,
        )
    return repo_dir


try:
    rclone_bin = setup_rclone()
    sync_from_drive(rclone_bin)
    v2_dir = ensure_v2_checkout()

    env = dict(os.environ)
    if v2_dir is not None:
        env["QIXI_V2_DIR"] = str(v2_dir)
        env["PYTHONPATH"] = f"{{v2_dir}}:{{env.get('PYTHONPATH', '')}}".rstrip(":")

    proc = subprocess.run(
        [sys.executable, "train.py", "--ckpt-dir", str(LOCAL_CKPT), "--resume"],
        text=True,
        capture_output=True,
        env=env,
    )
    Path("/kaggle/working/train_stdout.log").write_text(proc.stdout[-15000:])
    Path("/kaggle/working/train_stderr.log").write_text(proc.stderr[-15000:])

    sync_to_drive(rclone_bin)

    if proc.returncode != 0:
        REPORT["status"] = "error"
        REPORT["error"] = "\\n".join((proc.stderr or proc.stdout).splitlines()[-30:])
    else:
        REPORT["status"] = "complete"
        metrics_file = LOCAL_CKPT / "metrics.json"
        if metrics_file.exists():
            REPORT["metrics"] = json.loads(metrics_file.read_text())
except Exception:
    REPORT["status"] = "error"
    REPORT["error"] = traceback.format_exc()[-4000:]
finally:
    Path("/kaggle/working/run_report.json").write_text(json.dumps(REPORT, indent=2))
'''
    (BUILD_DIR / "kaggle_runner.py").write_text(wrapper_code.strip() + "\n")

    # Copy train.py and bundled source packages when present (skip heavy data/git folders)
    train_py = PROJECT_DIR / "train.py"
    if train_py.exists():
        shutil.copy2(train_py, BUILD_DIR / "train.py")

    for subdir in ("qixi_v2", "configs"):
        src_dir = PROJECT_DIR / subdir
        if src_dir.is_dir():
            shutil.copytree(
                src_dir,
                BUILD_DIR / subdir,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )

    metadata = {
        "id": f"{kaggle_user}/{KERNEL_NAME}",
        "title": KERNEL_NAME.replace("-", " ").title(),
        "code_file": "kaggle_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (BUILD_DIR / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    return BUILD_DIR


def push_and_wait(kaggle_user: str) -> None:
    slug = f"{kaggle_user}/{KERNEL_NAME}"
    push_res = run_cmd(["kaggle", "kernels", "push", "-p", str(BUILD_DIR)])
    if push_res.returncode != 0:
        err = (push_res.stderr or push_res.stdout).strip()
        quota_hit = "quota" in err.lower() or "gpu" in err.lower()
        print(
            json.dumps(
                {
                    "status": "fallback_colab" if quota_hit else "push_error",
                    "detail": err[-1000:],
                }
            )
        )
        sys.exit(3 if quota_hit else 1)

    start_time = time.time()
    max_seconds = MAX_WAIT_HOURS * 3600

    while True:
        time.sleep(POLL_SECONDS)
        st = run_cmd(["kaggle", "kernels", "status", slug])
        output = (st.stdout or st.stderr).lower()

        if "complete" in output:
            break
        if "error" in output or "cancel" in output:
            break
        if time.time() - start_time > max_seconds:
            print(json.dumps({"status": "timeout", "detail": "Exceeded 11.5h Kaggle session limit"}))
            sys.exit(1)

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    run_cmd(["kaggle", "kernels", "output", slug, "-p", str(OUT_DIR)])

    report_path = OUT_DIR / "run_report.json"
    if report_path.exists():
        print(report_path.read_text())
        data = json.loads(report_path.read_text())
        sys.exit(0 if data.get("status") == "complete" else 1)
    else:
        log_files = list(OUT_DIR.glob("*.log"))
        tail = "\n".join(log_files[0].read_text().splitlines()[-30:]) if log_files else "No report generated"
        print(json.dumps({"status": "error", "stage": "kaggle_runtime", "traceback": tail}))
        sys.exit(1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="verify auth, run CPU smoke test, and build Kaggle bundle without pushing",
    )
    args = ap.parse_args(argv)

    kaggle_user = ensure_kaggle_auth()
    smoke = cpu_smoke_test()
    bundle_dir = prepare_kaggle_bundle(kaggle_user)

    if args.dry_run:
        runner_path = bundle_dir / "kaggle_runner.py"
        compile(runner_path.read_text(), str(runner_path), "exec")
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "kaggle_user": kaggle_user,
                    "smoke_test": smoke,
                    "bundle_files": sorted(p.name for p in bundle_dir.iterdir()),
                }
            )
        )
        return 0

    push_and_wait(kaggle_user)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
