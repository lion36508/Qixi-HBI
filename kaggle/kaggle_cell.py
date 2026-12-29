# QIXI-HBI v2 live training. Kaggle: GPU T4 x2 + Internet ON.
import os
WAIT = 0          # 1 = wait for Colab to send a Drive checkpoint before starting
FIRST = 20        # first checkpoint after 20 steps, then every 200
LADDER = "16,24,32,48,64"   # per-GPU batch sizes to try
os.environ.update(QWAIT=str(WAIT), QFIRST=str(FIRST), QLADDER=LADDER)
SRC = r'''
import glob,hmac,json,os,re,shutil,signal,subprocess,sys,threading,time,traceback,urllib.parse as up
H=os.environ.get("QH","/tmp/qixi"); REPO=os.environ.get("QREPO",H+"/repo"); DEV=os.environ.get("QDEV","cuda")
TINY=DEV=="cpu"; LADDER=[int(x) for x in os.environ["QLADDER"].split(",") if x]; FIRST=int(os.environ["QFIRST"])
os.makedirs(H,exist_ok=True); W,SN,INC=H+"/work",H+"/snaps",H+"/inc"
def log(*a): print(time.strftime("[%H:%M:%S]"),*a,flush=True)
def rj(p):
  try: return json.load(open(p))
  except Exception: return None
def wj(p,d): json.dump(d,open(p+".w","w")); os.replace(p+".w",p)
def rm(d): shutil.rmtree(d,ignore_errors=True)

def worker(a):
  import copy,gc,pickle,datetime,numpy as np,torch,torch.distributed as D
  from collections import deque
  sys.path.insert(0,REPO); os.chdir(REPO)
  from qixi_v2.config import load_config,tiny_config
  from qixi_v2.model.brain import QixiV2
  from qixi_v2.train import trainer as T
  from qixi_v2.train import distributed as QD
  from qixi_v2.train.bank_store import BankStore as BS
  from qixi_v2.train.checkpoint import save_checkpoint as sc,load_file,read_manifest as rman
  from qixi_v2.types import Feedback,Transition
  mode,B0,srcs=a["mode"],a["batch"],a["srcs"]; ep=mode=="ep2"; n=2 if ep else 1; r=int(os.environ.get("RANK",0))
  cuda=DEV=="cuda"; dev=torch.device(f"cuda:{r}" if cuda else "cpu"); ctx=QD.DistCtx(r,n,dev); solo=[False]
  torch.set_num_threads(max(1,os.cpu_count()//n)); torch.backends.cudnn.benchmark=True
  if ep:
    if cuda: torch.cuda.set_device(r)
    D.init_process_group("nccl" if cuda else "gloo",timeout=datetime.timedelta(minutes=30))
  ov={"offload":{"mode":mode},"train":{"amp":"fp16","ckpt_every":200}}
  if TINY: ov={"offload":{"mode":mode,"resident_per_layer":2,"hot_per_layer":1},"train":{"ckpt_every":10,"phases":{"p1":5,"p2":5000,"p3":5}}}
  cfg=(tiny_config() if TINY else load_config()).replace(**ov)
  def say(*x):
    if r==0: log(*x)
  def allg(o):
    if not ep: return [o]
    out=[None]*2; D.all_gather_object(out,o); return out
  def mx(x):
    if not ep: return x
    t=torch.tensor([float(x)],device=dev); D.all_reduce(t,op=D.ReduceOp.MAX); return t.item()
  def bar():
    if ep: D.barrier()
  g0=BS.grad_sq
  def gsq(s):
    t=g0(s).float().reshape(1)
    if ep and not solo[0]: D.all_reduce(t); t/=2
    return t[0]
  BS.grad_sq=gsq
  def ar(m,c):
    if not c.on: return
    ps=[p for _,p in m.core_parameters() if p.requires_grad]
    u=torch.tensor([float(p.grad is not None) for p in ps],device=dev); D.all_reduce(u)
    ps=[p for p,k in zip(ps,u.tolist()) if k]
    for p in ps:
      if p.grad is None: p.grad=torch.zeros_like(p)
    f=torch.cat([p.grad.flatten() for p in ps]); D.all_reduce(f); f/=2
    for p,g in zip(ps,f.split([p.numel() for p in ps])): p.grad.copy_(g.view_as(p))
  T.allreduce_core_grads=ar
  def save(root,step,*x):
    bar()
    if mx(shutil.disk_usage(H).free<(1e6 if TINY else 16e9)):
      for o in glob.glob(str(root)+"/step_*"): rm(o)
    o=sc(root,step,*x); bar()
    for o2 in sorted(glob.glob(str(root)+"/step_*"))[:-1]: rm(o2)
    bar()
    if r==0: wj(H+"/saved",step); say("saved checkpoint",step)
    return o
  T.save_checkpoint=save
  # compact replay storage
  def E(v):
    if torch.is_tensor(v): v=v.detach().cpu(); v=v.float() if v.dtype==torch.bfloat16 else v; return v.numpy()
    return {k:E(x) for k,x in vars(v).items()} if isinstance(v,Feedback) else v
  def U(v):
    if isinstance(v,np.ndarray): return torch.from_numpy(v.copy())
    return Feedback(**{k:U(x) for k,x in v.items()}) if isinstance(v,dict) else v
  RB=T.ReplayBuffer; old=RB.load_state_dict
  RB.state_dict=lambda b:{"blob":np.frombuffer(pickle.dumps([[{k:E(x) for k,x in vars(t).items()} for t in e] for e in b.eps]),np.uint8),"eps":[],"total":b.total,"next":b._next,"stamp":b.stamp}
  def ld(b,d):
    if "blob" not in d: return old(b,d)
    b.eps=deque([Transition(**{k:U(x) for k,x in t.items()}) for t in e] for e in pickle.loads(np.asarray(d["blob"]).tobytes()))
    b.total,b._next,b.stamp,b.open=d["total"],d["next"],d["stamp"],{}; b.n=sum(map(len,b.eps))
  RB.load_state_dict=ld
  class Stop(BaseException): pass
  class Wk(T.Trainer):
    saved=None; stop=False; skips=0; ts=0; t0=0
    def save(s):
      if s.saved!=s.step: s.last=super().save(); s.saved=s.step; s.ts=time.time()
      return s.last
    def ensure_window(s):
      if s.stop: raise Stop
      super().ensure_window()
    def validate(s):
      try: return super().validate()
      except Exception as e: say("validate failed",e); return {}
    def finalize(s):
      try: super().finalize()
      except Exception: traceback.print_exc()
    def train_step(s,b):
      L=super().train_step(b)
      if solo[0]: return L
      ok="skipped" not in L; s.skips=0 if ok else s.skips+1
      if not ok:
        if r==0 and s.skips%10==1: log("non-finite step skipped",s.skips)
        if mx(s.skips)>60: raise RuntimeError("too many non-finite steps")
        return L
      if ep:
        bf=list(s.m.ac.buffers(recurse=False)); f=torch.stack([x.float() for x in bf]); D.broadcast(f,0)
        for x,y in zip(bf,f): x.copy_(y)
      now=time.time(); k=s.step-st0
      if k==2: s.t0=now
      if mx(os.path.exists(H+"/STOP")): s.stop=True
      elif s.step%cfg.train.ckpt_every and (k==FIRST and st0==0 or mx(now-s.ts>3600)): s.save()
      if k<=5 or k%5==0 and k<=50 or k%20==0:
        pk=allg(round(L.get("peak_gb",0),2)); sp=f"{(now-s.t0)/(k-2):.2f}" if k>2 else "-"
        say(f"step {s.step} loss={L['loss']:.4f} gn={L['grad_norm']:.2f} {sp}s/step VRAM(GB)={pk} batch={s.cfg.train.batch}x{n}")
        if r==0: wj(H+"/step",s.step)
      return L
  torch.manual_seed(cfg.seed); say("building 2B model,",mode,"..."); m=QixiV2(cfg,allocate_banks=False).to(dev); t=Wk(m,W,ctx)
  t.monitor.patience=10**9
  def setB(B):
    t.cfg=t.collector.cfg=cfg.replace(train={"batch":B}); t.collector.B=B; t.collector.envs=[]; t.collector.st=None
  if len(srcs)==2 and not ep:   # merge ep2 halves into one
    s=t.store; ex=dict(load_file(srcs[0],"extra")); sh=(s.L,s.E); steps=torch.zeros(sh,dtype=torch.long); seen=torch.full(sh,-1)
    for p in srcs:
      e=load_file(p,"extra")["store"]; lo=e["lo"]; steps[:,lo:lo+e["steps"].shape[1]]=e["steps"]; seen=torch.maximum(seen,e["seen"])
      for nm in rman(p)["shards"]:
        l=int(nm.split("_")[1][1:])
        for k,v in load_file(p,nm).items(): getattr(s,k)[l,lo:lo+len(v)]=v
    ex["store"]=dict(ex["store"],steps=steps,seen=seen,lo=0,resident=None); ex["in_window"]=0
    d=H+"/mg"; rm(d); os.mkdir(d); os.symlink(srcs[0]+"/core.pt",d+"/core.pt"); torch.save(ex,d+"/extra.pt"); wj(d+"/manifest.json",{"step":ex["step"],"shards":[]})
    t.load(d); rm(d)
  elif srcs: t.load(srcs[r])
  st0=t.step; say("start at step",st0,("(resumed)" if st0 else "(fresh)"))
  if st0: t.collector.rng=np.random.default_rng(cfg.seed+st0*7+r)
  t.ensure_window()
  best=B0
  if not best and LADDER:
    with t._amp():
      while not t.buf.can_sample(cfg.train.seq_len): t.collector.collect(16,"p1",0.)
    core={k:v.detach().cpu().clone() for k,v in T.core_state(m).items()}; scl=copy.deepcopy(t.scaler.state_dict()); dem=t.demand.clone(); iw=t.in_window
    t.ctx,t.per_rank,solo[0]=QD.DistCtx(device=dev),False,True
    res=None if t.opt.state else torch.empty(sum(p.numel()*8 for g in t.opt.param_groups for p in g["params"]),dtype=torch.uint8,device=dev)
    t.opt.step=lambda *x:None; t.store.step=lambda *x:t.store.zero_grad()
    ps=max(st0,cfg.train.phases.p1); q=list(LADDER)
    while q:
      B=q.pop(0); setB(B)
      try:
        if cuda: gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        for i in range(2):
          t.step=ps; t._prepare(); a0=time.time()
          with t._amp(): t.collector.collect(4 if cuda else 2,"p1",0.)
          t.train_step([t._sample(B,[])])
        o=(round(torch.cuda.max_memory_allocated()/1e9,2) if cuda else 0,round(time.time()-a0,1),"")
      except Exception as e: o=(99,0,repr(e)[:150])
      for g in t.opt.param_groups:
        for p in g["params"]: p.grad=None
      t.store.zero_grad(); t._routes=[]; setB(B); gc.collect()
      A=allg(o); say(f"tune batch {B}/GPU: (VRAM GB, s/step, err) {A}")
      if max(x[0] for x in A)<=13.0: best=B
      elif not best and any(x[2] and "memory" not in x[2] and "OutOfMemory" not in x[2] for x in A):
        if ps==st0: raise RuntimeError(str(A))
        ps=st0; q.insert(0,B)
      else: break
    del res; del t.opt.step,t.store.step; T.load_core(m,core); scl and t.scaler.load_state_dict(scl)
    t.step,t.demand,t.in_window,t._good,t.ctx,t.per_rank,solo[0]=st0,dem,iw,0,ctx,ep,False
    if cuda: gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    best=best or LADDER[0]//2
  setB(best or cfg.train.batch); say(f"CHOSEN batch {t.cfg.train.batch} per GPU")
  if r==0: wj(H+"/batch",t.cfg.train.batch)
  t.ts=time.time()
  try: t.fit(a.get("max") or None,log_every=10)
  except Stop: t.save()
  bar(); os._exit(0)

# ---------------- server ----------------
from http.server import BaseHTTPRequestHandler as BH,ThreadingHTTPServer as TS
S={"state":"idle","step":0,"msg":""}; GO=threading.Event(); LK=threading.Lock(); C={"restart":0}; I={}
REL=r"(rank[01]/)?step_\d{8}/[\w-]+\.(pt|json)"
def lastline():
  with open(H+"/log","rb") as fh: fh.seek(max(0,os.path.getsize(H+"/log")-500)); return fh.read().decode(errors="replace").strip()[-300:]
def idx(): return rj(SN+"/idx.json")
def tree(src,dst,fs):
  for f in fs:
    os.makedirs(os.path.dirname(dst+"/"+f),exist_ok=True)
    try: os.link(src+"/"+f,dst+"/"+f)
    except OSError: shutil.copyfile(src+"/"+f,dst+"/"+f)
def snap(step,mode):
  tag=f"step_{step:08d}"; fs={}
  for d in glob.glob(W+("" if mode!="ep2" else "/rank?")+"/"+tag):
    for f in os.listdir(d): fs[f"{d[len(W)+1:]}/{f}"]=os.path.getsize(d+"/"+f)
  tmp=H+"/tmp"; rm(tmp); tree(W,tmp,fs); wj(tmp+"/idx.json",{"step":step,"mode":mode,"files":fs})
  with LK: rm(SN); os.rename(tmp,SN)
class Hd(BH):
  protocol_version="HTTP/1.1"
  def log_message(s,*a): pass
  def out(s,c,o):
    b=o if type(o)==bytes else json.dumps(o).encode(); s.send_response(c); s.send_header("Content-Length",str(len(b)))
    s.send_header("Content-Type","application/octet-stream" if type(o)==bytes else "application/json"); s.send_header("Cache-Control","no-store,no-transform"); s.end_headers(); s.wfile.write(b)
  def go(s):
    try:
      if not hmac.compare_digest(s.headers.get("Authorization","").encode(),("Bearer "+os.environ["QTOK"]).encode()): s.close_connection=1; return s.out(401,{})
      n=int(s.headers.get("Content-Length") or 0)
      if not 0<=n<=6e7: s.close_connection=1; return s.out(413,{})
      b=s.rfile.read(n); u=up.urlparse(s.path); p=u.path; q={k:v[0] for k,v in up.parse_qs(u.query).items()}
      f=q.get("f"); o=int(q.get("o",0))
      if p=="/status": return s.out(200,{**S,"step":max(S["step"],rj(H+"/step") or 0),"ckpt":idx(),"log":lastline()})
      if p=="/get":
        with LK:
          i=idx()
          if not i or str(i["step"])!=q.get("s") or f not in i["files"]: return s.out(410,{})
          fd=os.open(SN+"/"+f,os.O_RDONLY)
        d=os.pread(fd,min(int(q["n"]),int(6e7)),o); os.close(fd); return s.out(200,d)
      if p=="/begin":
        i=json.loads(b); fs=i["files"]; tot=sum(fs.values())
        assert i["mode"] in("ep2","windowed") and fs and all(re.fullmatch(REL,k) and int(v)>0 for k,v in fs.items())
        if I.get("i")!=i:
          I.clear(); rm(INC)
          if tot>shutil.disk_usage(H).free-1e8: return s.out(507,{"e":"Kaggle disk full"})
          for k in fs: os.makedirs(os.path.dirname(INC+"/"+k),exist_ok=True)
          I.update(i=i,got={})
        log("receiving checkpoint",i["step"]); return s.out(200,list(I["got"]))
      if p=="/put":
        assert o>=0 and o+n<=I["i"]["files"][f] and len(b)==n
        fd=os.open(INC+"/"+f,os.O_WRONLY|os.O_CREAT); v=memoryview(b); k=0
        while k<n: k+=os.pwrite(fd,v[k:],o+k)
        os.close(fd); I["got"][f"{f}@{o}"]=n; return s.out(200,{})
      if p=="/commit":
        i=I["i"]; assert sum(I["got"].values())==sum(i["files"].values()),"incomplete"
        wj(INC+"/idx.json",i)
        if i["step"]<=max(S["step"],(idx() or {}).get("step",0)): rm(INC); I.clear(); return s.out(200,{"e":"older, ignored"})
        C["restart"]=1; S["step"]=i["step"]; wj(H+"/step",i["step"])
        with LK: rm(SN); os.rename(INC,SN)
        I.clear(); GO.set(); return s.out(200,{})
      if p=="/start": (GO.set() if S["state"]!="training" else 0); return s.out(200,{})
      if p=="/stop": open(H+"/STOP","w"); return s.out(200,{})
      s.out(404,{})
    except (BrokenPipeError,ConnectionError): s.close_connection=1
    except Exception as e: s.out(400,{"e":repr(e)[:200]})
  do_GET=do_POST=do_PUT=go

def tunnel(port):
  k=0
  while True:
    p=subprocess.Popen([H+"/cf","tunnel","--no-autoupdate","--protocol","auto" if k%3==2 else "http2","--url",f"http://127.0.0.1:{port}"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    u=None; tm=threading.Timer(60,p.kill); tm.start()
    for l in p.stdout:
      mm=re.search(r"https://(?!api\.)[\w-]+\.trycloudflare\.com",l); u=mm and mm[0] or u
      if u and "Registered tunnel connection" in l and tm.is_alive(): tm.cancel(); k-=1; open(H+"/url","w").write(u); log("tunnel",u)
    tm.cancel(); k+=1; log("tunnel lost, reconnecting (URL will change)"); time.sleep(5)

def serve():
  srv=TS(("127.0.0.1",8765 if not TINY else 8766),Hd); srv.daemon_threads=True
  threading.Thread(target=srv.serve_forever,daemon=True).start(); threading.Thread(target=tunnel,args=(srv.server_address[1],),daemon=True).start()
  if os.environ["QWAIT"]!="1": GO.set()
  else: S["state"]="waiting"; log("waiting for Colab...")
  one=int(os.environ["QNG"])<2; B=0; fails=0
  while True:
    GO.wait(); GO.clear(); C["restart"]=0
    for f in ("STOP","saved","batch"):
      if os.path.exists(H+"/"+f): os.remove(H+"/"+f)
    rm(W); i=idx(); mode="windowed" if one else "ep2"; srcs=[]
    if i:
      with LK: tree(SN,W,i["files"])
      srcs=sorted(os.path.dirname(W+"/"+f) for f in i["files"] if f.endswith("manifest.json")); S["step"]=i["step"]
      if i["mode"]=="windowed": mode="windowed"
    S.update(state="training",mode=mode); log("training",mode,"from step",S["step"]); s0=S["step"]; pos=os.path.getsize(H+"/log")
    pre=[sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node=2"] if mode=="ep2" else [sys.executable]
    p=subprocess.Popen(pre+[__file__,json.dumps({"mode":mode,"batch":B,"srcs":srcs})],start_new_session=True); sv=None
    while True:
      rc=p.poll(); x=rj(H+"/saved")
      if x and x!=sv and not C["restart"]:
        try: snap(x,mode); sv=x
        except OSError as e: log("snapshot failed",e)
      if rc is not None: break
      if C["restart"]: os.killpg(p.pid,9)
      time.sleep(2)
    try: os.killpg(p.pid,9)
    except OSError: pass
    if C["restart"]: log("switching to checkpoint from Colab"); GO.set(); continue
    if rc==0: S["state"]="stopped"; log("training ended"); continue
    with open(H+"/log","rb") as fh: fh.seek(max(pos,os.path.getsize(H+"/log")-8000)); tail=fh.read().decode(errors="replace")
    fails=0 if sv and sv>s0 else fails+1
    if "OutOfMemory" in tail or "out of memory" in tail.lower():
      cur=B or rj(H+"/batch") or 16; B=([b for b in LADDER if b<cur] or [max(2,cur//2)])[-1]; log("OOM, retry batch",B)
    elif mode=="ep2": one,B,fails=1,0,0; log("2-GPU failed, falling back to 1 GPU")
    if fails>2: S.update(state="failed",msg=tail[-500:]); fails=0; continue
    GO.set()

if len(sys.argv)>1:
  try: worker(json.loads(sys.argv[1]))
  except BaseException: traceback.print_exc(); sys.stdout.flush(); os._exit(1)
serve()
'''
import subprocess,sys,time,secrets,shutil,os,urllib.request
H=os.environ.get("QH","/tmp/qixi"); os.makedirs(H,exist_ok=True)
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True)
def up_(): return subprocess.run(["pgrep","-f",H+"/q.py"],capture_output=True).stdout!=b""
if not up_():
  ng=os.environ.get("QNG") or str(sh("nvidia-smi -L").stdout.count("GPU "))
  if ng=="0": raise SystemExit("GPU nahi mila: Accelerator > GPU T4 x2 chuno")
  print("GPUs:",ng,"| disk free GB:",shutil.disk_usage(H).free//10**9)
  if not os.path.exists(H+"/repo") and "QREPO" not in os.environ:
    subprocess.run(f"git clone -q -b v2-implementation https://github.com/lion36508/Qixi-HBI {H}/repo",shell=True,check=True)
  if not os.path.exists(H+"/cf"):
    subprocess.run(f"curl -fsSL -o {H}/cf https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x {H}/cf",shell=True,check=True)
  open(H+"/q.py","w").write(SRC); tok=secrets.token_urlsafe(18); open(H+"/tok","w").write(tok)
  if os.path.exists(H+"/url"): os.remove(H+"/url")
  env=dict(os.environ,QTOK=tok,QNG=ng,PYTHONUNBUFFERED="1",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"); env.pop("MPLBACKEND",None)
  subprocess.Popen([sys.executable,H+"/q.py"],env=env,stdout=open(H+"/log","a"),stderr=subprocess.STDOUT,start_new_session=True)
  time.sleep(2)
def ctl(c):   # use in a new cell: ctl("stop")  ctl("start")  ctl("status")
  r=urllib.request.Request(f"http://127.0.0.1:{8766 if 'QDEV' in os.environ else 8765}/{c}",headers={"Authorization":"Bearer "+open(H+"/tok").read()})
  return urllib.request.urlopen(r).read().decode()[:600]
for _ in range(150):
  if os.path.exists(H+"/url") or not up_(): break
  time.sleep(1)
if os.path.exists(H+"/url"): print("\nURL  :",open(H+"/url").read(),"\nTOKEN:",open(H+"/tok").read(),"\n(token private rakho)\n",flush=True)
elif up_(): print("tunnel not ready yet")
else: print(open(H+"/log").read()[-2000:]); raise SystemExit("failed")
if "QDEV" not in os.environ:
  f=open(H+"/log",errors="replace")
  try:
    while True: print(f.read(),end="",flush=True); time.sleep(3)
  except KeyboardInterrupt: print("Log hidden; training continues. ctl('stop') to stop.")
