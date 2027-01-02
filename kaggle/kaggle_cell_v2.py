# QIXI-HBI v2 live training, FAST version (v2). Kaggle: GPU T4 x2 + Internet ON.
import os
WAIT = 1          # 1 = wait for Colab to send a Drive checkpoint before starting
FIRST = 20        # first checkpoint after 20 steps, then every 200
LADDER = "16,32,48,64"   # per-GPU batch sizes to try
FAST = 1          # 1 = speed-ups on, 0 = original code path
os.environ.update(QWAIT=str(WAIT), QFIRST=str(FIRST), QLADDER=LADDER, QFAST=str(FAST))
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

# ---- fast path (same math): quantize weights once per step, accumulate bank grads in place ----
def install_fast():
  import torch,torch.nn.functional as F
  from qixi_v2.ops import bitlinear as BL
  from qixi_v2.model import moe as MO
  from qixi_v2.train import bank_store as BK
  from qixi_v2.train.optim import BLOCK,M_BOOK,V_BOOK
  qw,qa,cdt=BL.quantize_weight,BL.quantize_act,BL._compute_dtype
  on=[True]; cache={}
  olin,olay,orot=BL.BitLinear.forward,MO.CorticalMoELayer.forward,BK.BankStore.rotate
  class Core(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,eps):
      dt=cdt(x,w); k=(id(w),dt); c=cache.get(k)
      if c is None or c[0] is not w:
        with torch.no_grad(): c=cache[k]=(w,qw(w,eps,dt))
      xq=qa(x.float(),eps).to(dt); ctx.save_for_backward(xq,c[1]); ctx.xdt,ctx.wdt=x.dtype,w.dtype
      return F.linear(xq,c[1])
    @staticmethod
    def backward(ctx,g):
      xq,q=ctx.saved_tensors; g=g.to(q.dtype)
      gx=torch.matmul(g,q).to(ctx.xdt) if ctx.needs_input_grad[0] else None
      gw=(g.reshape(-1,g.shape[-1]).t()@xq.reshape(-1,xq.shape[-1])).to(ctx.wdt) if ctx.needs_input_grad[1] else None
      return gx,gw,None
  BL.BitLinear.forward=lambda s,x:Core.apply(x,s.weight,s.eps) if on[0] and s.ternary else olin(s,x)

  class Bank(torch.autograd.Function):
    # w.data already holds the ternary weights; grads go straight into w.acc32
    @staticmethod
    def forward(ctx,x,w,sl,eps):
      q=w.data[sl[0]] if type(sl) is tuple else (w.data[sl] if type(sl) is int else w.data.index_select(0,sl))
      if q.dim()==2: q=q[None]
      dt=cdt(x,w); q=q.to(dt); xq=qa(x.float(),eps).to(dt)
      ctx.save_for_backward(xq,q); ctx.w,ctx.sl,ctx.xdt,ctx.wg=w,sl,x.dtype,w.requires_grad
      return torch.bmm(xq,q.transpose(1,2))
    @staticmethod
    def backward(ctx,g):
      xq,q=ctx.saved_tensors; g=g.to(q.dtype)
      gx=torch.bmm(g,q).to(ctx.xdt) if ctx.needs_input_grad[0] else None
      if ctx.wg:
        w=ctx.w; gw=torch.bmm(g.transpose(1,2),xq).to(w.dtype); a=getattr(w,"acc32",None)
        if a is None: a=w.acc32=torch.zeros(w.shape,dtype=torch.float32,device=w.device)
        sl=ctx.sl
        if type(sl) is int: a[sl].add_(gw[0])
        elif type(sl) is tuple: a[sl[0]].add_(gw)
        else: a.index_add_(0,sl,gw.float())
      return gx,None,None,None

  def bits(x,route,gates,s):
    B,K,d=x.shape; k=route.shape[1]
    def fn(slots,xg):
      if slots==list(range(slots[0],slots[-1]+1)) and len(slots)>1: sl=(slice(slots[0],slots[-1]+1),)
      elif len(slots)==1: sl=slots[0]
      else: sl=torch.as_tensor(slots,device=x.device)
      h=Bank.apply(xg,s.w1,sl,s.q.eps)
      gn=s.gain[slots[0]:slots[0]+1] if type(sl) is int else s.gain[sl[0] if type(sl) is tuple else sl]
      h=MO.rms_norm(BL.relu2(h),gn[:,None].to(x.dtype))
      return Bank.apply(h,s.w2,sl,s.q.eps)
    flat=[s.fast[i] for i in route.reshape(-1).tolist()]; groups={}
    for j,v in enumerate(flat): groups.setdefault(v,[]).append(j)
    ks=sorted(groups); cnt=[len(groups[v]) for v in ks]
    order=[j for v in ks for j in groups[v]]; st=[0]
    for c in cnt: st.append(st[-1]+c)
    dev=x.device; o=torch.as_tensor(order,device=dev); samp=o//k; gs=gates.reshape(-1).float()[o]
    out=torch.zeros(B,K,d,device=dev); xs=x[samp]
    if max(cnt)*len(ks)>2*B*k or B==1:
      y=torch.cat([fn([v],xs[st[i]:st[i+1]].reshape(1,-1,d))[0].view(cnt[i],K,d) for i,v in enumerate(ks)])
      return out.index_add(0,samp,y.float()*gs[:,None,None]).to(x.dtype)
    ys=[]
    for c0 in range(0,len(ks),8):
      cs=cnt[c0:c0+8]; cap=max(cs); pad=[]; live=[]
      for i,c in enumerate(cs):
        b0=st[c0+i]
        for j in range(cap):
          pad.append(b0+(j if j<c else 0))
          if j<c: live.append(i*cap+j)
      pi=torch.as_tensor(pad,device=dev); li=torch.as_tensor(live,device=dev)
      y=fn(ks[c0:c0+8],xs[pi].reshape(len(cs),cap*K,d)).reshape(-1,K,d)
      ys.append(y[li])
    y=torch.cat(ys)
    return out.index_add(0,samp,y.float()*gs[:,None,None]).to(x.dtype)

  def lay(s,x,route):
    if not on[0] or getattr(s.banks,"fast",None) is None: return olay(s,x,route)
    x=x+s.attn(x).to(x.dtype); o=s.router.logits(x); r=MO.restrict(o,s.banks.eligible_mask)
    if route is None: route=r.topk(s.c.top_k,-1).indices
    gates=r.gather(1,route).softmax(-1); bal,zl,dem=MO.balance_losses(o,s.c.top_k)
    sh=s.shared.delta(x)
    return x+sh.to(x.dtype)+bits(s.norm(x),route,gates,s.banks).to(x.dtype),route,bal,zl,dem
  MO.CorticalMoELayer.forward=lay

  @torch.no_grad()
  def fix(s,l,r=slice(None)):
    b=s.sets[l]; m=s.stage[l][0][r]
    for p,src in zip((b.w1,b.w2),s.split(m)[:2]):
      for i in range(0,len(m),4):
        # quantize from the same rounded values the stock path sees
        p.data[r][i:i+4]=qw(src[i:i+4].to(p.dtype),s.cfg.quant.eps,p.dtype)
  @torch.no_grad()
  def upd(m,g,mq,mmax,vq,vmax,stp,lr,betas,wd,eps=1e-8):
    b1,b2=betas; G,N=m.shape; cut=N-N%BLOCK; c1=(1-b1**stp).float()[:,None]; c2=(1-b2**stp).float()[:,None]
    segs=[(slice(0,G),j,min(j+BLOCK*1024,cut)) for j in range(0,cut,BLOCK*1024)]
    if cut<N: segs+=[(slice(i,i+1),cut,N) for i in range(G)]
    for r,u,v in segs:
      bs=slice(u//BLOCK,(v-1)//BLOCK+1); gg=g[r,u:v].reshape(-1); w=m[r,u:v]; n=len(w)
      mo=M_BOOK.dequant(mq[r,u:v].reshape(-1),mmax[r,bs].reshape(-1)).lerp_(gg,1-b1)
      vo=V_BOOK.dequant(vq[r,u:v].reshape(-1),vmax[r,bs].reshape(-1)).mul_(b2).addcmul_(gg,gg,value=1-b2)
      if wd: w.mul_(1-lr*wd)
      w.addcdiv_(mo.view(n,-1)/c1[r],(vo.view(n,-1)/c2[r]).sqrt_().add_(eps),value=-lr)
      mq[r,u:v],mmax[r,bs]=(t.view(n,-1) for t in M_BOOK.quant(mo))
      vq[r,u:v],vmax[r,bs]=(t.view(n,-1) for t in V_BOOK.quant(vo))
  def rot(s,d=None):
    o=orot(s,d)
    for l,b in enumerate(s.sets):
      b.fast={e:i for i,e in enumerate(o[l].tolist())}; fix(s,l)
    return o
  def gsq(s):
    t=torch.zeros((),device=s.device)
    for l in range(s.L):
      for g in s._grads(l):
        if g is not None: t=t+torch.linalg.vector_norm(g,dtype=torch.float32)**2
    return t
  @torch.no_grad()
  def step(s,lr,unscale=1.0):
    tc=s.cfg.train
    for l,b in enumerate(s.sets):
      ix=s.touched[l].nonzero().flatten().tolist(); gr=s._grads(l)
      if not ix or all(g is None for g in gr): continue
      ps=(b.w1,b.w2,b.gain); st=s.stage[l]; loc=(s.resident[l]-s.lo)[ix]; s.steps[l,loc]+=1
      stp=s.steps[l,loc].double().to(s.device); k=0
      while k<len(ix):
        a=ix[k]; c=1
        while k+c<len(ix) and ix[k+c]==a+c and c<4: c+=1
        r=slice(a,a+c)
        g=torch.cat([(gi[r] if gi is not None else torch.zeros_like(p[r])).flatten(1).float() for gi,p in zip(gr,ps)],1)*unscale
        upd(st[0][r],g,*[z[r] for z in st[1:]],stp[k:k+c],lr,tc.betas,tc.weight_decay)
        b.gain.data[r].copy_(s.split(st[0][r])[2]); fix(s,l,r); k+=c
    s.zero_grad()
  S=BK.BankStore; S.rotate,S.grad_sq,S.step=rot,gsq,step
  @torch.no_grad()
  def stock(s):   # restore the original code path (used for finalize)
    on[0]=False; cache.clear()
    for l,b in enumerate(s.sets):
      b.fast=None
      for p,src in zip((b.w1,b.w2),s.split(s.stage[l][0])[:2]): p.data.copy_(src)
  return cache.clear,stock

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
  clear,stock=install_fast() if os.environ.get("QFAST","1")=="1" else (lambda:None,lambda s:None)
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
  PH={}; HIST=[]
  def timed(key,f):
    def g(*x,**y):
      a0=time.time()
      try: return f(*x,**y)
      finally: PH[key]=PH.get(key,0)+time.time()-a0
    return g
  class Wk(T.Trainer):
    saved=None; stop=False; skips=0; ts=0; prev=0
    def save(s):
      if s.saved!=s.step: s.last=super().save(); s.saved=s.step; s.ts=s.prev=time.time()
      return s.last
    def ensure_window(s):
      if s.stop: raise Stop
      super().ensure_window()
    def validate(s):
      try: clear(); return super().validate()
      except Exception as e: say("validate failed",e); return {}
    def finalize(s):
      try: stock(s.store); super().finalize()
      except Exception: traceback.print_exc()
    def train_step(s,b):
      clear(); pk_t=time.time(); L=super().train_step(b); clear(); PH["train"]=PH.get("train",0)+time.time()-pk_t
      if solo[0]: return L
      ok="skipped" not in L; s.skips=0 if ok else s.skips+1
      if not ok:
        if r==0 and s.skips%10==1: log("non-finite step skipped",s.skips)
        if mx(s.skips)>60: raise RuntimeError("too many non-finite steps")
        return L
      if ep:
        bf=list(s.m.ac.buffers(recurse=False)); f=torch.stack([x.float() for x in bf]); D.broadcast(f,0)
        for x,y in zip(bf,f): x.copy_(y)
      now=time.time(); k=s.step-st0; dt=now-s.prev; s.prev=now; HIST.append(dt)
      if k<=10 or k%10==0:
        pk=allg(round(L.get("peak_gb",0),2)); w_=HIST[-10:]
        say(f"step {s.step} loss={L['loss']:.4f} gn={L['grad_norm']:.2f} {dt:.2f}s/step avg{len(w_)}={sum(w_)/len(w_):.2f}s (collect {PH.pop('col',0):.1f} batch {PH.pop('smp',0):.1f} train {PH.pop('train',0):.1f}) VRAM(GB)={pk} batch={s.cfg.train.batch}x{n}")
        if r==0: wj(H+"/step",s.step)
      PH.clear()
      if mx(os.path.exists(H+"/STOP")): s.stop=True
      elif s.step%cfg.train.ckpt_every and (k==FIRST or mx(now-s.ts>3600)): s.save()
      return L
  torch.manual_seed(cfg.seed); say("building 2B model,",mode,"..."); m=QixiV2(cfg,allocate_banks=False).to(dev); t=Wk(m,W,ctx)
  t.monitor.patience=10**9
  t.collector.collect=timed("col",t.collector.collect); t._sample=timed("smp",t._sample)
  say(f"threads/rank={torch.get_num_threads()} fast={os.environ.get('QFAST','1')}")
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
    t.step,t.demand,t.in_window,t._good,t.ctx,t.per_rank,solo[0]=st0,dem,iw,0,ctx,ep,False; clear()
    if cuda: gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    best=best or LADDER[0]//2
  setB(best or cfg.train.batch); say(f"CHOSEN batch {t.cfg.train.batch} per GPU")
  if r==0: wj(H+"/batch",t.cfg.train.batch)
  clear(); PH.clear(); t.ts=t.prev=time.time()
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
  threading.Thread(target=srv.serve_forever,daemon=True).start()
  def keep():
    o=int(os.environ.get("QOLD",0))
    if o:
      while os.path.exists(f"/proc/{o}"): time.sleep(5)
    tunnel(srv.server_address[1])
  threading.Thread(target=keep,daemon=True).start()
  if idx(): S["step"]=idx()["step"]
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
def ctl(c):   # use in a new cell: ctl("stop")  ctl("start")  ctl("status")
  r=urllib.request.Request(f"http://127.0.0.1:{8766 if 'QDEV' in os.environ else 8765}/{c}",headers={"Authorization":"Bearer "+open(H+"/tok").read()})
  return urllib.request.urlopen(r).read().decode()[:600]
import json,signal
old=0; mark=0
if up_() and open(H+"/q.py").read()!=SRC:   # take over from the old version running in this session
  stt=json.loads((lambda r:urllib.request.urlopen(r).read())(urllib.request.Request(f"http://127.0.0.1:{8766 if 'QDEV' in os.environ else 8765}/status",headers={"Authorization":"Bearer "+open(H+"/tok").read()})))
  if stt["state"]=="training": raise SystemExit("Purani training abhi chal rahi hai. Pehle ctl('stop') chalao aur ruko.")
  old=int((sh(f"pgrep -f {H}/cf").stdout.split() or [0])[0])
  sh(f"pkill -f {H}/q.py"); time.sleep(3)
  print("Old trainer replaced. Local checkpoint:",(stt["ckpt"] or {}).get("step","none"))
if not up_():
  ng=os.environ.get("QNG") or str(sh("nvidia-smi -L").stdout.count("GPU "))
  if ng=="0": raise SystemExit("GPU nahi mila: Accelerator > GPU T4 x2 chuno")
  print("GPUs:",ng,"| disk free GB:",shutil.disk_usage(H).free//10**9)
  if not os.path.exists(H+"/repo") and "QREPO" not in os.environ:
    subprocess.run(f"git clone -q -b v2-implementation https://github.com/lion36508/Qixi-HBI {H}/repo",shell=True,check=True)
  if not os.path.exists(H+"/cf"):
    subprocess.run(f"curl -fsSL -o {H}/cf https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x {H}/cf",shell=True,check=True)
  open(H+"/q.py","w").write(SRC); tok=open(H+"/tok").read() if old else secrets.token_urlsafe(18); open(H+"/tok","w").write(tok)
  if os.path.exists(H+"/url") and not old: os.remove(H+"/url")
  mark=os.path.getsize(H+"/log") if os.path.exists(H+"/log") else 0
  env=dict(os.environ,QOLD=str(old),OMP_NUM_THREADS=str(max(1,os.cpu_count()//(2 if int(ng)>=2 else 1))),QTOK=tok,QNG=ng,PYTHONUNBUFFERED="1",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"); env.pop("MPLBACKEND",None)
  subprocess.Popen([sys.executable,H+"/q.py"],env=env,stdout=open(H+"/log","a"),stderr=subprocess.STDOUT,start_new_session=True)
  time.sleep(2)
for _ in range(150):
  if os.path.exists(H+"/url") or not up_(): break
  time.sleep(1)
if os.path.exists(H+"/url"): print("\nURL  :",open(H+"/url").read(),"\nTOKEN:",open(H+"/tok").read(),"\n(token private rakho)\n",flush=True)
elif up_(): print("tunnel not ready yet")
else: print(open(H+"/log").read()[-2000:]); raise SystemExit("failed")
if "QDEV" not in os.environ:
  f=open(H+"/log",errors="replace"); f.seek(mark)
  try:
    while True: print(f.read(),end="",flush=True); time.sleep(3)
  except KeyboardInterrupt: print("Log hidden; training continues. ctl('stop') to stop.")
