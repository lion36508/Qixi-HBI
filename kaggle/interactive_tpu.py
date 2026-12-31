"""Background launcher for interactive Kaggle TPU v5e-8 notebooks.

Runs the exact training code used by lionebk1india/qixi-v2-tpu-a v1.
No credentials are stored here; Drive access comes from the attached private dataset.
"""
import collections
import fcntl
import glob
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

Q_COMMIT = "2f11e5b5cd5781a44aff03217f2070ad5ab049c3"
Q_REPO = "https://github.com/lion36508/Qixi-HBI"
Q_DRIVE = "gdrive:qixi_v2_runs/headless"
Q_DRIVE_FALLBACK = "gpu-b-final-step_00008162"
Q_STEP = 8162
Q_JST = timezone(timedelta(hours=9))


def q_paths():
    return (
        Path(os.environ.get("QINP", "/kaggle/input")),
        Path(os.environ.get("QOUT", "/kaggle/working")),
        Path(os.environ.get("QIXI_INTERACTIVE_HOME", "/tmp/qixi-interactive")),
    )


def q_say(*a):
    print("[interactive]", *a, flush=True)


def q_tpu_check():
    tpu = bool(glob.glob("/dev/vfio/[0-9]*") or glob.glob("/dev/accel*") or glob.glob("/dev/accel/*"))
    tpu = tpu or any(os.environ.get(k) for k in ("TPU_NAME", "TPU_WORKER_ID", "TPU_WORKER_HOST", "COLAB_TPU_ADDR"))
    if importlib.util.find_spec("torch_xla") is None:
        raise RuntimeError("torch_xla is unavailable. Select Accelerator > TPU v5e-8 and restart the session.")
    if not tpu and (os.path.exists("/dev/nvidia0") or shutil.which("nvidia-smi") and os.path.exists("/proc/driver/nvidia/gpus") and os.listdir("/proc/driver/nvidia/gpus")):
        raise RuntimeError("A GPU runtime is active. Select Accelerator > TPU v5e-8; GPU training is disabled.")
    if not tpu:
        q_say("warning: no TPU device flag found; confirm that Accelerator is TPU v5e-8.")


def q_preflight():
    inp, out, home = q_paths()
    if not inp.is_dir():
        raise RuntimeError("No input found. Attach lionebk1india/qixi-rclone-conf.")
    conf = None
    best = None
    for d, _, fs in os.walk(inp, followlinks=True):
        if "rclone_conf.b64" in fs:
            conf = Path(d) / "rclone_conf.b64"
        if "qixi_ckpt_index.json" in fs:
            with open(Path(d) / "qixi_ckpt_index.json") as f:
                idx = json.load(f)
            if best is None or idx["step"] > best[1]["step"]:
                best = (Path(d), idx)
    if conf is None:
        raise RuntimeError("rclone config missing. Add Input > lionebk1india/qixi-rclone-conf.")
    if best is not None:
        d, idx = best
        if int(idx["step"]) != Q_STEP:
            raise RuntimeError(f"Expected attached checkpoint {Q_STEP}, found {idx['step']}. Remove the unexpected checkpoint input.")
        bad = [f for f, n in idx["files"].items()
               if not (d / f).is_file() or (d / f).stat().st_size != n]
        manifests = [f for f in idx["files"] if f.endswith("manifest.json")]
        if bad or len(manifests) != 2:
            raise RuntimeError(f"Attached checkpoint is incomplete: {bad[:3]}")
        for f in manifests:
            with open(d / f) as h:
                if int(json.load(h)["step"]) != Q_STEP:
                    raise RuntimeError(f"Manifest step mismatch: {f}")
        return "input"
    return "drive"


def q_config(source, run_id=None):
    cfg = {
        "commit": Q_COMMIT, "branch": "tpu-path", "hours": 7.5, "batch": 12,
        "expect_step": Q_STEP, "run_id": run_id or f"interactive-{int(time.time())}",
        "repo": os.environ.get("QIXI_INTERACTIVE_REPO", Q_REPO),
        "tpu": 1, "tpu_precision": "bf16", "margin_min": 60,
        "autotune": True, "drive": 1,
    }
    if source == "drive":
        cfg["drive_resume"] = Q_DRIVE_FALLBACK
    return cfg


def q_when(t):
    return datetime.fromtimestamp(t, Q_JST).strftime("%Y-%m-%d %H:%M JST")


def q_json(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def q_clone(repo_url, repo):
    last = ""
    for attempt in range(3):
        try:
            if Path(repo).exists():
                shutil.rmtree(repo)
            subprocess.run(["git", "clone", "-q", "-b", "tpu-path", repo_url, str(repo)],
                           check=True, timeout=600, stdin=subprocess.DEVNULL)
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach", Q_COMMIT],
                           check=True, timeout=120, stdin=subprocess.DEVNULL)
            got = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
            if got != Q_COMMIT:
                raise RuntimeError("checked-out commit does not match pinned commit")
            return
        except Exception as e:
            last = type(e).__name__
            q_say(f"code download attempt {attempt + 1} failed ({last})")
            if attempt < 2:
                time.sleep(5)
    raise RuntimeError("Could not download pinned code. Turn Internet ON and rerun. " + last)


def q_snapshot(run, out):
    for src, dst in (("tpu_autotune_winner.json", "tpu_autotune_winner.json"),
                     ("step", "interactive_tpu_step.json")):
        try:
            f = Path(run) / src
            if f.exists():
                q_json(Path(out) / dst, json.loads(f.read_text()))
        except (OSError, ValueError):
            pass


def q_run(run):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    inp, out, home = q_paths()
    run = Path(run)
    state_path = out / "interactive_tpu_status.json"
    state = json.loads(state_path.read_text())
    state["pid"] = os.getpid()
    q_json(state_path, state)
    rc = 1
    try:
        cfg = json.loads((run / "config.json").read_text())
        repo = run / "repo"
        q_say(f"downloading pinned code {Q_COMMIT}")
        q_clone(cfg["repo"], repo)
        if cfg.get("drive_resume"):
            q_say(f"no checkpoint attached; using {Q_DRIVE}/{Q_DRIVE_FALLBACK}")
        env = dict(os.environ)
        env.update(
            QIXI_CFG=json.dumps(cfg), QH=str(run), QREPO=str(repo),
            QINP=str(inp), QOUT=str(out), QDRIVE_ROOT=os.environ.get("QDRIVE_ROOT", Q_DRIVE),
            PJRT_DEVICE="TPU", PYTHONUNBUFFERED="1",
        )
        # Count the training budget from the notebook cell, including code download.
        env["QIXI_INTERACTIVE_START"] = str(state["started"])
        child = subprocess.Popen(
            [sys.executable, "-u", str(run / "launcher.py"), "--train"],
            env=env, stdin=subprocess.DEVNULL, cwd=str(run), close_fds=True,
        )
        state.update(status="running", trainer_pid=child.pid)
        q_json(state_path, state)
        while True:
            try:
                rc = child.wait(timeout=30)
                break
            except subprocess.TimeoutExpired:
                q_snapshot(run, out)
        report = out / "run_report.json"
        if report.exists():
            r = json.loads(report.read_text())
            state["report"] = {k: r.get(k) for k in ("status", "resumed_from", "ckpt_step", "drive_step")}
            if r.get("status") != "complete":
                rc = rc or 1
        else:
            rc = rc or 1
    except BaseException:
        traceback.print_exc()
        rc = 1
    finally:
        tune = run / "tpu_autotune_winner.json"
        if tune.exists():
            try:
                shutil.copy2(tune, out / "tpu_autotune_winner.json")
            except OSError:
                pass
        step = run / "step"
        if step.exists():
            try:
                shutil.copy2(step, out / "interactive_tpu_step.json")
            except OSError:
                pass
        state.update(status="complete" if rc == 0 else "error", exit_code=rc, finished=time.time())
        q_json(state_path, state)
        q_say(f"finished with exit code {rc}. Stop the notebook session after Drive backup is confirmed.")


def q_exec_train():
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    _, _, _ = q_paths()
    repo = Path(os.environ["QREPO"])
    cfg = json.loads(os.environ["QIXI_CFG"])
    path = repo / "kaggle" / "headless_train.py"
    body = path.read_text()

    elapsed = max(0.0, time.time() - float(os.environ.get("QIXI_INTERACTIVE_START", time.time())))
    # Preserve the original time budget, including the launcher's download time.
    cfg["hours"] = max(0.25, float(cfg["hours"]) - elapsed / 3600.0)
    os.environ["QIXI_CFG"] = json.dumps(cfg)
    q_train_body(path, body, cfg)


def q_train_body(path, body, cfg):
    if cfg.get("drive_resume"):
        # Extend only checkpoint lookup for the protected Drive copy.
        anchor = "sp.loader.exec_module(DS)"
        if body.count(anchor) != 1:
            raise RuntimeError("Pinned trainer changed; cannot enable Drive fallback.")
        replacement = anchor + "\n      DS.CAND=re.compile(" + repr("^(?:(?:resume|gpu-b-final)-)?step_(\\d{8})/?$") + ")"
        body = body.replace(anchor, replacement)
    sys.argv = [str(path)]
    g = {"__name__": "__main__", "__file__": str(path), "__builtins__": __builtins__}
    exec(compile(body, str(path), "exec"), g)


def q_start(source_text, check_tpu=True):
    inp, out, home = q_paths()
    out.mkdir(parents=True, exist_ok=True)
    home.mkdir(parents=True, exist_ok=True)
    lock = open(home / "run.lock", "a+")
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            state = out / "interactive_tpu_status.json"
            info = json.loads(state.read_text()) if state.exists() else {}
            q_say(f"already running (pid {info.get('pid')}); not starting a duplicate.")
            return None

        previous = out / "interactive_tpu_status.json"
        if previous.exists():
            old = json.loads(previous.read_text())
            safe_retry = old.get("status") == "error" and not old.get("trainer_pid")
            if safe_retry:
                previous.unlink()
        if previous.exists():
            raise RuntimeError(
                "A previous interactive run exists in this session. Check /kaggle/working/interactive_tpu.log "
                "and Drive before restarting, to avoid overwriting checkpoints or losing progress."
            )
        if check_tpu:
            q_tpu_check()
        source = q_preflight()
        now = time.time()
        cfg = q_config(source)
        run = Path(tempfile.mkdtemp(prefix="run-", dir=home))
        (run / "launcher.py").write_text(source_text)
        q_json(run / "config.json", cfg)
        env = dict(os.environ)
        for k in ("GITHUB_TOKEN", "GH_TOKEN", "QIXI_CFG", "QW"):
            env.pop(k, None)
        if check_tpu:
            env.pop("QDEV", None)
        env.update(QINP=str(inp), QOUT=str(out), QIXI_INTERACTIVE_HOME=str(home),
                   QDRIVE_ROOT=Q_DRIVE if check_tpu else os.environ.get("QDRIVE_ROOT", Q_DRIVE),
                   PYTHONUNBUFFERED="1")
        state = {
            "status": "starting", "started": now, "commit": Q_COMMIT, "source": source,
            "run_dir": str(run), "train_end_jst": q_when(now + 7.5 * 3600),
            "session_deadline_jst": q_when(now + 8.5 * 3600),
        }
        q_json(previous, state)
        log_path = out / "interactive_tpu.log"
        try:
            with open(log_path, "ab", buffering=0) as log:
                p = subprocess.Popen(
                    [sys.executable, "-u", str(run / "launcher.py"), "--run", str(run), str(lock.fileno())],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True, close_fds=True, pass_fds=(lock.fileno(),), cwd=str(run),
                )
        except BaseException:
            if "p" not in locals():
                previous.unlink(missing_ok=True)
            raise
        where = "attached Kaggle checkpoint" if source == "input" else f"{Q_DRIVE}/{Q_DRIVE_FALLBACK}"
        q_say(f"started background training, pid={p.pid}; resume step {Q_STEP} from {where}.")
        q_say(f"log: {log_path}; training ends about {state['train_end_jst']}.")
        return p
    finally:
        # Do not explicitly unlock: the inherited descriptor keeps the child's lock.
        lock.close()


def q_progress():
    _, out, _ = q_paths()
    log = out / "interactive_tpu.log"
    if not log.exists():
        print("No training log yet.")
        return
    with open(log, errors="replace") as f:
        lines = list(collections.deque(f, maxlen=30))
    print("".join(lines), end="")
    state = {}
    try:
        state = json.loads((out / "interactive_tpu_status.json").read_text())
    except (OSError, ValueError):
        pass
    print("\nstatus:", state.get("status"), "| training ends:", state.get("train_end_jst"))
    metrics = {}
    run = state.get("run_dir")
    candidates = [Path(run) / "step"] if run else []
    candidates.append(out / "interactive_tpu_step.json")
    for p in candidates:
        try:
            metrics = json.loads(p.read_text())
            break
        except (OSError, ValueError):
            pass
    print("step:", metrics.get("step"), "| loss:", metrics.get("loss"),
          "| s/step:", metrics.get("s_per_step"))


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] in ("--run", "--train") and "__file__" in globals():
        if sys.argv[1] == "--run":
            _q_fd = int(sys.argv[3])
            q_run(sys.argv[2])
        else:
            q_exec_train()
    else:
        _source = globals().get("_QIXI_SOURCE")
        if not _source:
            if "__file__" not in globals():
                raise RuntimeError("Set _QIXI_SOURCE to this launcher's source before executing it.")
            _source = Path(__file__).read_text()
        q_start(_source)
