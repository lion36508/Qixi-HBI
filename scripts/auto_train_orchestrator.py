import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# --- Configuration ---
PROJECT_DIR = Path("/workspace/project")
BUILD_DIR = PROJECT_DIR / "kaggle_build"
OUT_DIR = PROJECT_DIR / "kaggle_out"
KAGGLE_USER = os.environ.get("KAGGLE_USERNAME", "").strip()
KERNEL_NAME = os.environ.get("KAGGLE_KERNEL_SLUG", "auto-gpu-trainer").strip()
POLL_SECONDS = 90
MAX_WAIT_HOURS = 11.5


def run_cmd(cmd, cwd=PROJECT_DIR, capture=True):
    return subprocess.run(
        cmd,
        cwd=cwd,
        text=True,
        capture_output=capture,
        check=False,
    )


def ensure_kaggle_auth():
    kaggle_key = os.environ.get("KAGGLE_KEY", "").strip()
    if not KAGGLE_USER or not kaggle_key:
        print(json.dumps({"status": "missing_secret", "detail": "Set KAGGLE_USERNAME and KAGGLE_KEY"}))
        sys.exit(2)

    kaggle_dir = Path.home() / ".kaggle"
    kaggle_dir.mkdir(parents=True, exist_ok=True)
    cred_file = kaggle_dir / "kaggle.json"
    cred_file.write_text(json.dumps({"username": KAGGLE_USER, "key": kaggle_key}))
    os.chmod(cred_file, 0o600)


def cpu_smoke_test():
    train_script = PROJECT_DIR / "train.py"
    if not train_script.exists():
        print(json.dumps({"status": "error", "stage": "smoke_test", "detail": "train.py not found"}))
        sys.exit(1)

    res = run_cmd([sys.executable, "train.py", "--smoke-test"])
    if res.returncode != 0:
        err_tail = "\n".join((res.stderr or res.stdout).splitlines()[-30:])
        print(json.dumps({"status": "error", "stage": "smoke_test", "traceback": err_tail}))
        sys.exit(1)


def prepare_kaggle_bundle():
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    BUILD_DIR.mkdir(parents=True)

    # Wrapper script that runs inside Kaggle GPU, syncs Drive checkpoints, and logs report
    wrapper_code = f'''
import base64, json, os, subprocess, traceback
from pathlib import Path

REPORT = {{"status": "started", "metrics": {{}}, "error": ""}}
REPO_URL = os.environ.get("GITHUB_REPO_URL", "")
RCLONE_B64 = os.environ.get("RCLONE_CONF_B64", "")
DRIVE_DIR = "gdrive:auto_train_checkpoints/{KERNEL_NAME}"
LOCAL_CKPT = Path("/kaggle/working/checkpoints")
LOCAL_CKPT.mkdir(parents=True, exist_ok=True)

def setup_rclone():
    if not RCLONE_B64:
        return False
    subprocess.run(["pip", "install", "-q", "rclone"], check=False)
    conf_dir = Path.home() / ".config/rclone"
    conf_dir.mkdir(parents=True, exist_ok=True)
    (conf_dir / "rclone.conf").write_bytes(base64.b64decode(RCLONE_B64))
    return True

def sync_from_drive(has_rclone):
    if has_rclone:
        subprocess.run(["rclone", "copy", DRIVE_DIR, str(LOCAL_CKPT)], check=False)

def sync_to_drive(has_rclone):
    if has_rclone:
        subprocess.run(["rclone", "copy", str(LOCAL_CKPT), DRIVE_DIR], check=False)

try:
    has_rclone = setup_rclone()
    sync_from_drive(has_rclone)

    # Execute actual training script (expects train.py bundled or cloned)
    proc = subprocess.run(
        ["python3", "train.py", "--ckpt-dir", str(LOCAL_CKPT), "--resume"],
        text=True,
        capture_output=True,
    )
    Path("/kaggle/working/train_stdout.log").write_text(proc.stdout[-15000:])
    Path("/kaggle/working/train_stderr.log").write_text(proc.stderr[-15000:])

    sync_to_drive(has_rclone)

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

    # Copy train.py and local python modules into bundle (skip heavy data/git folders)
    for item in PROJECT_DIR.iterdir():
        if item.suffix == ".py" and item.name != "auto_train_orchestrator.py":
            shutil.copy2(item, BUILD_DIR / item.name)

    metadata = {
        "id": f"{KAGGLE_USER}/{KERNEL_NAME}",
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


def push_and_wait():
    slug = f"{KAGGLE_USER}/{KERNEL_NAME}"
    push_res = run_cmd(["kaggle", "kernels", "push", "-p", str(BUILD_DIR)])
    if push_res.returncode != 0:
        err = (push_res.stderr or push_res.stdout).strip()
        quota_hit = "quota" in err.lower() or "gpu" in err.lower()
        print(json.dumps({
            "status": "fallback_colab" if quota_hit else "push_error",
            "detail": err[-1000:],
        }))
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


if __name__ == "__main__":
    ensure_kaggle_auth()
    cpu_smoke_test()
    prepare_kaggle_bundle()
    push_and_wait()
