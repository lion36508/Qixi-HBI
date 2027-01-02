# QIXI-HBI v2 Colab <-> Kaggle live bridge (Colab CPU)
URL, TOKEN = "", ""   # from the Kaggle output, or leave empty and enter when asked
POLL, KEEP, REPLACE_OLD = 120, 2, False   # REPLACE_OLD=True: delete the only Drive copy if space is short
DIR = "/content/drive/MyDrive/qixi_v2_runs/t4"

import json, os, re, shutil, threading, time, requests
from concurrent.futures import ThreadPoolExecutor
from getpass import getpass
T = os.environ; DIR = T.get("QDIR", DIR); TMP = T.get("QTMP", "/content/qixi_tmp"); CH = int(T.get("QCH", 16 << 20)); POLL = int(T.get("QPOLL", POLL))
if "QDIR" not in T and not os.path.isdir("/content/drive/MyDrive"):
    from google.colab import drive; drive.mount("/content/drive")
URL = (T.get("QURL") or URL or input("URL: ")).strip().rstrip("/"); TOKEN = (T.get("QTOK") or TOKEN or getpass("TOKEN: ")).strip()
assert "QURL" in T or re.fullmatch(r"https://[\w-]+\.trycloudflare\.com", URL), "bad URL"
os.makedirs(DIR, exist_ok=True); L = threading.local()
log = lambda *a: print(time.strftime("[%H:%M:%S]"), *a, flush=True)
class Gone(Exception): pass
def call(p, data=None, js=None, tries=6, **q):
    for i in range(tries):
        if not hasattr(L, "s"): L.s = requests.Session(); L.s.headers.update(Authorization="Bearer " + TOKEN)
        try:
            r = L.s.request("GET" if data is None and js is None else "POST", URL + p, params=q, data=data, json=js, timeout=90)
        except requests.RequestException as e: err = str(e)[:100]
        else:
            if r.ok: return r
            if r.status_code == 401: raise SystemExit("wrong TOKEN")
            if r.status_code == 410: raise Gone()
            err = f"{r.status_code} {r.text[:150]}"
            if r.status_code < 500 and r.status_code != 429 or r.status_code == 507: raise RuntimeError(err)
        time.sleep(3 * (i + 1))
    raise RuntimeError(f"{p} failed: {err}")
def timed(what, n, t):
    el = time.time() - t; m = n * 8 / 1e6 / el
    log(f"{what}: {n/1e9:.3f} GB, {el:.1f}s, {n/1e6/el:.1f} MB/s = {m:.0f} Mbps")
    open(DIR + "/transfers.jsonl", "a").write(json.dumps({"t": time.ctime(), "what": what, "bytes": n, "s": round(el, 1), "Mbps": round(m)}) + "\n")
def xfer(what, fs, fn):
    jobs = [(f, o, min(CH, n - o)) for f, n in fs.items() for o in range(0, n, CH)]; t = time.time()
    log(f"{what}: starting {sum(fs.values())/1e9:.2f} GB")
    with ThreadPoolExecutor(8) as ex: list(ex.map(lambda j: fn(*j), jobs))
    timed(what, sum(fs.values()), t)
def mine():
    out = []
    for d in os.listdir(DIR):
        try:
            i = json.load(open(f"{DIR}/{d}/ckpt_index.json"))
            if d.startswith("step_") and all(os.path.getsize(f"{DIR}/{d}/{f}") == n for f, n in i["files"].items()): out.append((i["step"], i))
        except (OSError, ValueError, KeyError): pass
    return sorted(out, key=lambda x: x[0])
def name(s): return f"{DIR}/step_{s:08d}"
def pull(i):
    fs, s = i["files"], i["step"]; n = sum(fs.values()); need = n * 1.05
    assert all(re.fullmatch(r"(rank[01]/)?step_\d{8}/[\w-]+\.(pt|json)", f) for f in fs)
    rm = lambda d: shutil.rmtree(d, ignore_errors=True); free = lambda: shutil.disk_usage(DIR).free
    rm(DIR + "/.part"); have = mine()
    while len(have) > 1 and free() < need: rm(name(have.pop(0)[0]))
    if free() < need and not (REPLACE_OLD and have and free() + sum(have[0][1]["files"].values()) > need):
        raise OSError(f"Drive mein jagah nahi: need {n/1e9:.1f} GB, free {free()/1e9:.1f} GB")
    rm(TMP)
    for f in fs: os.makedirs(os.path.dirname(f"{TMP}/{f}"), exist_ok=True)
    def get(f, o, k):
        b = call("/get", s=s, f=f, o=o, n=k).content
        if len(b) != k: raise RuntimeError("short read")
        fd = os.open(f"{TMP}/{f}", os.O_WRONLY | os.O_CREAT); v, j = memoryview(b), 0
        while j < k: j += os.pwrite(fd, v[j:], o + j)
        os.close(fd)
    xfer("download Kaggle->Colab", fs, get)
    if free() < need: [rm(name(x)) for x, _ in have]; have = []
    t = time.time(); part = DIR + "/.part"
    for f in fs: os.makedirs(os.path.dirname(f"{part}/{f}"), exist_ok=True)
    def cp(f):
        with open(f"{TMP}/{f}", "rb") as a, open(f"{part}/{f}", "wb") as b: shutil.copyfileobj(a, b, 32 << 20)
    with ThreadPoolExecutor(4) as ex: list(ex.map(cp, fs))
    json.dump(i, open(part + "/ckpt_index.json", "w")); os.rename(part, name(s)); rm(TMP)
    timed("copy Colab->Drive", n, t)
    for x, _ in have[:max(0, len(have) + 1 - KEEP)]: rm(name(x))
    log("saved:", name(s))
def push(i):
    d = name(i["step"]); i = {k: i[k] for k in ("step", "mode", "files")}
    call("/begin", js=i, tries=3)
    def put(f, o, k):
        with open(f"{d}/{f}", "rb") as h: h.seek(o); call("/put", data=h.read(k), f=f, o=o)
    xfer("upload Drive->Kaggle", i["files"], put); log("resume:", call("/commit", data=b"x", tries=1).text)

st = call("/status", tries=10).json(); log("connected:", st["state"], "step", st["step"]); have = mine()
if have and have[-1][0] > max(st["step"], (st["ckpt"] or {}).get("step", 0)): push(have[-1][1]); time.sleep(5)
elif st["state"] in ("idle", "waiting"): call("/start", data=b"x"); time.sleep(5)
while True:
    try:
        st = call("/status", tries=3).json(); ck = st["ckpt"]; log(st["state"], "| step", st["step"], "|", st["log"].split("\n")[-1][:150])
        have = mine()
        if ck and ck["step"] > (have[-1][0] if have else 0): pull(ck)
        if st["state"] in ("failed", "stopped"): log(st["msg"] or "training stopped. Rerun this cell after ctl('start') on Kaggle"); break
    except Gone: log("newer checkpoint on Kaggle, refetching"); continue
    except (RuntimeError, OSError) as e: log("retry later:", e)
    time.sleep(POLL)
