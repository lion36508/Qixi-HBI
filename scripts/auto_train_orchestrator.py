"""Headless Kaggle CLI GPU training orchestrator for auto-train (QIXI-HBI v2, T4 x2).

Two private kernels alternate. Each session mounts the newest checkpoint from the
other kernel's output (kernel_sources) and leaves its own in /kaggle/working.
If Google Drive holds a newer complete checkpoint (e.g. after a cancelled session),
the session resumes from Drive instead.

Usage:
  python scripts/auto_train_orchestrator.py [--dry-run] [--no-wait] [--hours H] [--sessions N]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
BUILD_DIR = PROJECT_DIR / "kaggle_build"
OUT_DIR = PROJECT_DIR / "kaggle_out"
DEFAULT_REPO_URL = "https://github.com/lion36508/Qixi-HBI"
DEFAULT_BRANCH = "v2-implementation"
KERNEL_NAME = os.environ.get("KAGGLE_KERNEL_SLUG", "qixi-v2-gpu").strip()
SLOTS = (f"{KERNEL_NAME}-a", f"{KERNEL_NAME}-b")
TRAINER = "kaggle/headless_train.py"
INDEX = "qixi_ckpt_index.json"
# Private Kaggle dataset holding the rclone config used for Drive uploads.
DRIVE_DATASET = os.environ.get("QIXI_DRIVE_DATASET", "lionebk1india/qixi-rclone-conf").strip()
DRIVE_ROOT = os.environ.get("QIXI_DRIVE_ROOT", "gdrive:qixi_v2_runs/headless").strip().rstrip("/")
DRIVE_MARK = "drive_index.json"
DRIVE_DIR = re.compile(r"^(?:(?:resume|[a-z]+-[ab]-final)-)?step_(\d{8})/?$")
POLL_SECONDS = 90
MAX_WAIT_HOURS = 13


def die(status, code=1, **kw):
    print(json.dumps({"status": status, **kw}), flush=True)
    sys.exit(code)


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


def kernel_status(slug: str) -> str:
    r = run_cmd(["kaggle", "kernels", "status", slug])
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', r.stdout + r.stderr)
    return m.group(1).lower() if m else "unknown"


def fetch_small(slug: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    run_cmd(["kaggle", "kernels", "output", slug, "-p", str(dest), "-o", "-q", "--page-size", "200",
             "--file-pattern", r"(qixi_ckpt_index|run_report)\.json$|train\.log$|log\.jsonl$"])


def read_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def rclone(*args):
    try:
        return subprocess.run(["rclone", "--log-level", "ERROR", "--ask-password=false", "--retries", "3", *args],
                              text=True, capture_output=True, check=False, timeout=300, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        die("error", stage="drive_lookup", detail=f"rclone {args[0]} timed out")


def _missing(r):
    return r.returncode in (3, 4) or "not found" in (r.stderr or "").lower()


def drive_latest(newer_than: int = 0, name: str = ""):
    """Newest complete Drive checkpoint above newer_than as (step, folder name), or None."""
    if not DRIVE_DATASET or not DRIVE_ROOT:
        if name:
            die("error", stage="drive_lookup", detail="Drive is disabled")
        return None
    if not shutil.which("rclone") or (":" in DRIVE_ROOT and DRIVE_ROOT.split(":")[0] + ":" not in rclone("listremotes").stdout.split()):
        if name:
            die("error", stage="drive_lookup", detail=f"no local rclone remote for {DRIVE_ROOT}")
        return None  # the trainer still compares both sources inside the kernel
    if name:
        name = name.rstrip("/").removeprefix(DRIVE_ROOT + "/")
        m = DRIVE_DIR.match(name)
        if not m:
            die("error", stage="drive_lookup", detail=f"--resume-drive must be a (resume-)step_XXXXXXXX folder in {DRIVE_ROOT}")
        cands = [(int(m.group(1)), name)]
    else:
        r = rclone("lsf", "--dirs-only", DRIVE_ROOT)
        if r.returncode:
            if _missing(r):
                return None
            die("error", stage="drive_lookup", detail=r.stderr[-300:])
        cands = sorted(((int(m.group(1)), m.group(0).rstrip("/")) for m in map(DRIVE_DIR.match, r.stdout.split()) if m),
                       reverse=True)
    for step, folder in cands:
        if step <= newer_than:
            return None
        path = f"{DRIVE_ROOT}/{folder}"
        r = rclone("cat", f"{path}/{DRIVE_MARK}")
        if r.returncode and not _missing(r):
            die("error", stage="drive_lookup", detail=r.stderr[-300:])
        try:
            idx = json.loads(r.stdout) if not r.returncode else {}
        except ValueError:
            idx = {}
        if idx.get("step") == step and idx.get("files"):
            r = rclone("lsjson", "-R", "--files-only", path)
            if r.returncode:
                die("error", stage="drive_lookup", detail=r.stderr[-300:])
            got = {e["Path"]: e["Size"] for e in json.loads(r.stdout)}
            bad = [f for f, n in idx["files"].items() if got.get(f) != n]
            if bad:
                die("error", stage="drive_lookup", detail=f"{path} size mismatch: {bad[:3]}")
            return step, folder
        if name:
            die("error", stage="drive_lookup", detail=f"{path} is missing or incomplete")
    return None


def with_drive(p: dict, name: str = "") -> dict:
    """Prefer Drive when it holds a newer complete checkpoint, or when one is named explicitly."""
    if p.get("preview_after"):
        return p
    c = drive_latest(0 if name else p["step"], name)
    if not c:
        return p
    return {"target": p["target"], "source": None, "step": c[0], "drive": c[1],
            "kaggle_source": p["source"], "kaggle_step": p["step"]}


def plan(user: str, preview: bool = False, assume_cancelled: bool = False, slots=SLOTS) -> dict:
    """Pick the slot to run and the slot holding the newest checkpoint."""
    r = run_cmd(["kaggle", "kernels", "list", "--mine", "--page-size", "100", "--format", "json"])
    if r.returncode != 0:
        die("error", stage="list_kernels", detail=(r.stderr or r.stdout)[-500:])
    try:
        existing = {k["ref"] for k in json.loads(r.stdout)}
    except ValueError:
        if "not found" not in r.stdout.lower():
            die("error", stage="list_kernels", detail=r.stdout[-500:])
        existing = set()
    best, best_step = None, 0
    for s in slots:
        slug = f"{user}/{s}"
        if slug not in existing:
            continue
        st = kernel_status(slug)
        if preview and st in ("running", "queued", "new_script"):
            # Dry run only: show the handover that will follow the running session.
            return {"target": f"{user}/{slots[1] if s == slots[0] else slots[0]}", "source": slug, "step": 0,
                    "preview_after": st}
        if assume_cancelled and st in ("running", "queued", "new_script"):
            continue  # Dry run only: a cancelled session leaves no output.
        if st in ("running", "queued", "new_script", "unknown", "cancel_requested", "cancelrequested"):
            die("busy", 4, kernel=slug, kernel_status=st)
        with tempfile.TemporaryDirectory() as t:
            run_cmd(["kaggle", "kernels", "output", slug, "-p", t, "-o", "-q", "--page-size", "200",
                     "--file-pattern", INDEX + "$"])
            idx = read_json(Path(t) / INDEX)
            if idx is None:
                files = run_cmd(["kaggle", "kernels", "files", slug, "--page-size", "200"]).stdout
                if INDEX in files:
                    die("error", stage="read_index", detail=f"could not download {INDEX} from {slug}")
            elif idx["step"] > best_step:
                best, best_step = slug, idx["step"]
    target = f"{user}/{slots[1] if best == f'{user}/{slots[0]}' else slots[0]}"
    return {"target": target, "source": best, "step": best_step}


def gpu_hours_left():
    r = run_cmd(["kaggle", "quota"])
    m = re.search(r"GPU\s+[\d.]+h\s+([\d.]+)h", r.stdout)
    return float(m.group(1)) if m else None


def tpu_hours_left():
    r = run_cmd(["kaggle", "quota"])
    m = re.search(r"TPU\s+[\d.]+h\s+([\d.]+)h", r.stdout)
    return float(m.group(1)) if m else None


def prepare_kaggle_bundle(
    p: dict,
    hours: float,
    batch: int,
    *,
    tpu: bool = False,
    tpu_precision: str = "bf16",
    rewarmup_steps: int | None = None,
    branch: str = "",
) -> Path:
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    BUILD_DIR.mkdir(parents=True)
    repo = os.environ.get("GITHUB_REPO_URL", DEFAULT_REPO_URL).strip().removesuffix(".git")
    branch = branch or os.environ.get("QIXI_BRANCH", "tpu-path" if tpu else DEFAULT_BRANCH).strip()
    r = run_cmd(["git", "ls-remote", repo, f"refs/heads/{branch}"])
    if r.returncode or not r.stdout.strip():
        die("error", stage="ls_remote", detail=r.stderr[-500:])
    commit = r.stdout.split()[0]
    raw = repo.replace("github.com", "raw.githubusercontent.com") + f"/{commit}/{TRAINER}"
    with urllib.request.urlopen(raw, timeout=60) as f:
        body = f.read().decode()
    cfg = {"commit": commit, "branch": branch, "hours": hours, "batch": batch, "expect_step": p["step"],
           "run_id": f"run-{int(time.time())}", "repo": repo}
    if tpu:
        cfg["tpu"] = 1
        cfg["tpu_precision"] = tpu_precision
        cfg["margin_min"] = 60
        if rewarmup_steps is not None:
            cfg["rewarmup_steps"] = int(rewarmup_steps)
    if p.get("drive"):
        if '"drive_resume"' not in body:
            die("error", stage="bundle", detail=f"trainer at {commit} cannot resume from a named Drive folder")
        cfg["drive_resume"] = p["drive"]
    # Write the trainer to a real file so torchrun / PJRT workers can re-execute it.
    runner = (
        "import json, os, subprocess, sys\n"
        f"CFG = {json.dumps(cfg)!r}\n"
        f"BODY = {body!r}\n"
        "os.makedirs('/tmp/qixi', exist_ok=True)\n"
        "open('/tmp/qixi/main.py', 'w').write(BODY)\n"
        "sys.exit(subprocess.call([sys.executable, '-u', '/tmp/qixi/main.py'], env=dict(os.environ, QIXI_CFG=CFG)))\n"
    )
    (BUILD_DIR / "kaggle_runner.py").write_text(runner)
    accel = "TpuV5E8" if tpu else "NvidiaTeslaT4"
    meta = {"id": p["target"], "title": p["target"].split("/")[1], "code_file": "kaggle_runner.py",
            "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": not tpu,
            "enable_tpu": bool(tpu), "enable_internet": True, "machine_shape": accel,
            "dataset_sources": [DRIVE_DATASET] if DRIVE_DATASET else [], "competition_sources": [], "model_sources": [],
            "kernel_sources": [p["source"]] if p["source"] else []}
    (BUILD_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return BUILD_DIR


def push(slug: str, accelerator: str = "NvidiaTeslaT4") -> None:
    r = run_cmd(["kaggle", "kernels", "push", "-p", str(BUILD_DIR), "--accelerator", accelerator])
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0 or "successfully pushed" not in out:
        die("fallback_colab" if "quota" in out.lower() else "push_error", 3, detail=out[-1000:])
    print(json.dumps({"status": "pushed", "kernel": slug, "detail": out[-500:]}), flush=True)


def wait(slug: str) -> dict:
    t0 = time.time()
    while True:
        time.sleep(POLL_SECONDS)
        st = kernel_status(slug)
        if st in ("complete", "error") or (st.startswith("cancel") and "requested" not in st):
            break
        if time.time() - t0 > MAX_WAIT_HOURS * 3600:
            die("timeout", kernel=slug)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    fetch_small(slug, OUT_DIR)
    rep = read_json(OUT_DIR / "run_report.json") or {"status": "error", "stage": "kaggle_runtime", "kernel_status": st}
    print(json.dumps(rep), flush=True)
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="smoke test and build the bundle without pushing")
    ap.add_argument("--preview-handover", action="store_true",
                    help="with --dry-run: preview the handover after a running session")
    ap.add_argument("--preview-cancel", action="store_true",
                    help="with --dry-run: plan as if the running session were cancelled")
    ap.add_argument("--resume-drive", default="", metavar="FOLDER",
                    help="resume from this Drive folder, e.g. resume-step_00002900")
    ap.add_argument("--resume-kernel", default="", metavar="SLUG",
                    help="resume from this Kaggle kernel output via kernel_sources, e.g. lionebk1india/qixi-v2-gpu-b")
    ap.add_argument("--no-wait", action="store_true", help="return right after pushing")
    ap.add_argument("--tpu", action="store_true", help="build/launch Kaggle TPU v5e-8 session instead of GPU")
    ap.add_argument("--tpu-precision", choices=("bf16", "fp32"), default="bf16",
                    help="TPU autocast matmul precision (master weights & optimizer stay fp32)")
    ap.add_argument("--tpu-rewarmup", type=int, default=None,
                    help="optional LR re-warmup steps on resume when global batch changes")
    ap.add_argument("--branch", default="", help="override git branch (default: tpu-path for --tpu, v2-implementation for GPU)")
    ap.add_argument("--skip-drive-check", action="store_true",
                    help="with --dry-run: skip live rclone Drive API probing and pass --resume-drive through as-is")
    ap.add_argument("--hours", type=float, default=None, help="training hours per session (max 11 GPU / 7.5 TPU default, 8.0 TPU cap)")
    ap.add_argument("--batch", type=int, default=None, help="batch per device (default: 48 GPU, 12 TPU core = 96 global)")
    ap.add_argument("--sessions", type=int, default=1, help="chain this many sessions")
    args = ap.parse_args(argv)

    tpu_slots = ("qixi-v2-tpu-a", "qixi-v2-tpu-b")
    slots = tpu_slots if args.tpu else SLOTS
    batch = args.batch if args.batch is not None else (12 if args.tpu else 48)
    req_hours = args.hours if args.hours is not None else (7.5 if args.tpu else 11.0)
    max_hours = 8.0 if args.tpu else 11.0
    accel = "TpuV5E8" if args.tpu else "NvidiaTeslaT4"

    user = ensure_kaggle_auth()
    smoke = cpu_smoke_test()
    for _ in range(args.sessions):
        if args.dry_run and args.preview_cancel:
            p = plan(user, assume_cancelled=True, slots=slots)
        else:
            p = plan(user, preview=True, slots=slots) if (args.dry_run and args.preview_handover) else plan(user, slots=slots)
        if args.resume_kernel:
            with tempfile.TemporaryDirectory() as _t:
                run_cmd(["kaggle", "kernels", "output", args.resume_kernel, "-p", _t, "-o", "-q", "--page-size", "200", "--file-pattern", INDEX + "$"])
                _idx = read_json(Path(_t) / INDEX)
                if _idx is None:
                    die("error", stage="resume_kernel", detail=f"could not read {INDEX} from {args.resume_kernel}")
                p = {"target": p["target"], "source": args.resume_kernel, "step": int(_idx["step"])}
            args.resume_kernel = ""
        elif args.dry_run and args.skip_drive_check:
            if args.resume_drive:
                p = {"target": p["target"], "source": None, "step": p["step"], "drive": args.resume_drive}
        else:
            p = with_drive(p, args.resume_drive)
        args.resume_drive = ""
        left = tpu_hours_left() if args.tpu else gpu_hours_left()
        hours = min(req_hours, max_hours)
        if left is not None:
            margin_h = 1.0 if args.tpu else 0.9
            hours = min(hours, round(left - margin_h, 2))
        if hours < 0.5:
            die("fallback_colab", 3, detail=f"only {left}h {'TPU' if args.tpu else 'GPU'} quota left")
        prepare_kaggle_bundle(
            p, hours, batch,
            tpu=args.tpu,
            tpu_precision=args.tpu_precision,
            rewarmup_steps=args.tpu_rewarmup,
            branch=args.branch,
        )
        quota_key = "tpu_hours_left" if args.tpu else "gpu_hours_left"
        info = {**p, "hours": hours, "batch": batch, "accelerator": accel, quota_key: left}
        if args.tpu:
            info["tpu_precision"] = args.tpu_precision
            info["global_batch"] = batch * 8
        if args.dry_run:
            rp = BUILD_DIR / "kaggle_runner.py"
            compile(rp.read_text(), str(rp), "exec")
            m = re.search(r'"commit": "(\w+)"', rp.read_text())
            meta = json.loads((BUILD_DIR / "kernel-metadata.json").read_text())
            print(json.dumps({
                "status": "dry_run_ok",
                "smoke_test": smoke,
                **info,
                "commit": m.group(1) if m else None,
                "dataset_sources": meta["dataset_sources"],
                "kernel_metadata": meta,
            }))
            return 0
        print(json.dumps({"status": "launching", **info}), flush=True)
        push(p["target"], accelerator=accel)
        if args.no_wait:
            return 0
        if wait(p["target"]).get("status") != "complete":
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
