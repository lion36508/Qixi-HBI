"""QIXI-HBI v2 headless trainer for Kaggle batch kernels (GPU T4 x2).

Reuses the fast 2-GPU (ep2) path of kaggle_cell_v2.py. Checkpoints are lossless
(~13-16 GB) and are staged on scratch disk; the newest one is published to
/kaggle/working/ckpt when the session ends, so the next session can mount it
through kernel_sources. No credentials are needed inside the kernel.

The v2 fast path (qixi_v2/train/fast.py) is used by default and falls back to
the v1 path below on failure (a host OOM kill is first retried in lean mode). Checkpoints are uploaded to Google Drive in the
background when the rclone config dataset is attached.

Config: JSON in the QIXI_CFG environment variable or in the CFG_JSON global.
"""
import glob,json,os,re,shutil,subprocess,sys,time,traceback
T0=time.time()
CFG={"commit":"","branch":"","tpu":0,"tpu_precision":"bf16","margin_min":60,"rewarmup_steps":None,"hours":11.0,"grace_min":25,"batch":48,"first":20,"every":100,"every_min":30,"fast":2,"tune":[64,96],"tune_gain":1.15,"tune_gb":12.5,"drive":1,"drive_keep":3,"drive_wait_min":20,"drive_resume":"",
     "max_steps":0,"expect_step":0,"replay_cap":100000,"replay_mb":900,"retries":2,
     "stall_min":30,"ram_log_min":5,"ram_min_gb":3.0,"host_retries":1,"init_min":45,"run_id":"local","repo":"https://github.com/lion36508/Qixi-HBI"}
CFG.update(json.loads(os.environ.get("QIXI_CFG") or globals().get("CFG_JSON") or "{}"))
os.environ["QIXI_CFG"]=json.dumps(CFG)
OUT=os.environ.get("QOUT","/kaggle/working"); INP=os.environ.get("QINP","/kaggle/input")
H=os.environ.get("QH","/tmp/qixi"); REPO=os.environ.get("QREPO",H+"/repo"); DEV=os.environ.get("QDEV","cuda")
TINY=DEV=="cpu"; LADDER=[16,24,32,48,64] if not TINY else [2,4]; FIRST=CFG["first"]
W=os.environ.get("QW",H+"/work")
IDX="qixi_ckpt_index.json"
def log(*a): print(time.strftime("[%H:%M:%S]"),*a,flush=True)
def rj(p):
  try:
    with open(p) as f: return json.load(f)
  except Exception: return None
def wj(p,d):
  with open(p+".w","w") as f: json.dump(d,f)
  os.replace(p+".w",p)
def rm(d): shutil.rmtree(d,ignore_errors=True)
def dsize(d): return sum(os.path.getsize(os.path.join(a,f)) for a,_,fs in os.walk(d) for f in fs)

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
  import datetime,numpy as np,torch,torch.distributed as D
  sys.path.insert(0,REPO); os.chdir(REPO)
  from qixi_v2.config import load_config,tiny_config
  from qixi_v2.model.brain import QixiV2
  from qixi_v2.train import trainer as T
  from qixi_v2.train import distributed as QD
  from qixi_v2.train.bank_store import BankStore as BS
  from qixi_v2.train.checkpoint import save_checkpoint as sc
  from qixi_v2.train import hostmem as HM
  mode,B0,srcs=a["mode"],a["batch"],a["srcs"]; ep=mode=="ep2"; n=2 if ep else 1; r=int(os.environ.get("RANK",0))
  cuda=DEV=="cuda"; dev=torch.device(f"cuda:{r}" if cuda else "cpu"); ctx=QD.DistCtx(r,n,dev); solo=[False]
  torch.set_num_threads(max(1,os.cpu_count()//n)); torch.backends.cudnn.benchmark=True
  if ep:
    if cuda: torch.cuda.set_device(r)
    D.init_process_group("nccl" if cuda else "gloo",timeout=datetime.timedelta(minutes=30))
  ov={"offload":{"mode":mode},"train":{"amp":"fp16","ckpt_every":CFG["every"]}}
  if TINY: ov={"offload":{"mode":mode,"resident_per_layer":2,"hot_per_layer":1},"train":{"ckpt_every":CFG["every"],"phases":{"p1":5,"p2":5000,"p3":5}}}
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
  FAST=int(a.get("fast",os.environ.get("QFAST","1")))   # 0 stock, 1 v1 fast, 2 v2 fast, 3 v2 fast low-memory
  clear,stock=install_fast() if FAST==1 else (lambda:None,lambda s:None)
  g0=[BS.grad_sq]
  def gsq(s):
    t=g0[0](s).float().reshape(1)
    if ep and not solo[0]: D.all_reduce(t); t/=2
    return t[0]
  if FAST<2: BS.grad_sq=gsq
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
  LEAN=bool(a.get("lean"))
  def save(root,step,*x):
    bar(); t_=time.time(); HM.trim()
    need=1e6 if TINY else 17e9
    for o in glob.glob(str(root)+"/.tmp_*"): rm(o)
    if mx(shutil.disk_usage(W).free<need):
      for o in glob.glob(str(root)+"/step_*"): rm(o)
    if r==0: wj(H+"/saving",step)
    if LEAN and ep:   # one rank at a time halves the transient peak
      for i in (0,1):
        if r==i: o=sc(root,step,*x); HM.trim()
        bar()
    else: o=sc(root,step,*x)
    bar()
    if r==0 and os.path.exists(H+"/saving"): os.remove(H+"/saving")
    for o2 in sorted(glob.glob(str(root)+"/step_*"))[:-1]: rm(o2)
    bar()
    if r==0:
      wj(H+"/saved",step); say(f"saved checkpoint {step} ({dsize(W)/1e9:.2f} GB) in {time.time()-t_:.0f}s, rank0 rss={HM.gb(HM.rss()[0])}GB peak={HM.gb(HM.rss()[1])}GB")
    return o
  T.save_checkpoint=save
  # compact replay storage (legacy blob layout)
  RB=T.ReplayBuffer; old=RB.load_state_dict; IT=HM.Interner()
  RB.state_dict=lambda b:HM.dump_replay(b,CFG["replay_mb"]*1e6,IT,H)
  def ld(b,d):
    if "blob" not in d: return old(b,d)
    HM.load_replay(b,d,IT)
  RB.load_state_dict=ld
  warned=[False]
  def once(rec):   # the VRAM budget warning would otherwise repeat every step
    if rec.msg!=T.GRAD_WARN: return True
    w=warned[0]; warned[0]=True; return not w
  T.log.addFilter(once)
  class Stop(BaseException): pass
  PH={}; HIST=[]
  def timed(key,f):
    def g(*x,**y):
      a0=time.time()
      try: return f(*x,**y)
      finally: PH[key]=PH.get(key,0)+time.time()-a0
    return g
  class Wk(T.Trainer):
    saved=None; stop=False; skips=0; ts=0; prev=0; replay_full=None
    pipe=None
    def save(s):
      if s.pipe: s.pipe.wait()
      if s.saved!=s.step: s.last=super().save(); s.saved=s.step; HM.trim(); s.ts=s.prev=time.time()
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
        both=allg((round(L.get("peak_gb",0),2),round(HM.rss()[0]/1e9,1))); pk=[x[0] for x in both]; ram=[x[1] for x in both]; w_=HIST[-10:]
        free=HM.host()[1]/1e9
        # One collective for all ranks: 2 = any rank low, 0 = every rank has ample memory.
        level=mx(2 if free<CFG["ram_min_gb"] else 0 if free>=max(10.0,3*CFG["ram_min_gb"]) else 1) if k>10 and not TINY else 1
        if level==2:
          if s.pipe: s.pipe.wait()
          HM.trim()
          if s.replay_full is None: s.replay_full=s.buf.capacity
          HM.shrink(s.buf,max(20000,min(s.buf.n,s.buf.capacity)*3//4)); HM.trim()
          say(f"host RAM low ({free:.1f} GB free): replay capped at {s.buf.capacity}")
        elif level==0 and s.replay_full is not None:
          if s.pipe: s.pipe.wait()
          s.buf.capacity=max(s.buf.capacity,s.replay_full); s.replay_full=None
          say(f"host RAM recovered ({free:.1f} GB free): replay capacity restored to {s.buf.capacity}")
        cpu=time.process_time(); cu=(cpu-s.cpu0)/max(1e-6,now-s.cpu_t); s.cpu0,s.cpu_t=cpu,now
        bg=""
        if s.pipe: bg=f" bg-data {s.pipe.busy/max(1,k-s.bgk):.1f}"; s.pipe.busy=0; s.bgk=k
        say(f"step {s.step} loss={L['loss']:.4f} gn={L['grad_norm']:.2f} {dt:.2f}s/step avg{len(w_)}={sum(w_)/len(w_):.2f}s (collect {PH.pop('col',0):.1f} batch {PH.pop('smp',0):.1f} train {PH.pop('train',0):.1f}{bg}) cpu={cu:.1f}cores VRAM(GB)={pk} RAM(GB)={ram} free={free:.1f} batch={s.cfg.train.batch}x{n}")
        if r==0: wj(H+"/step",{"step":s.step,"loss":L["loss"],"s_per_step":sum(w_)/len(w_),"vram_gb":pk,"ram_gb":ram,"ram_free_gb":round(free,1),"batch":s.cfg.train.batch,"gpus":n})
      PH.clear()
      if FAST>=2 and cuda and k==12 and mx(sum(HIST[-8:])/8)>30*max(1,s.cfg.train.batch/48): raise RuntimeError("fast path slower than 30 s/step")
      if r==0: wj(H+"/beat",now)
      if mx(os.path.exists(H+"/STOP")): s.stop=True
      elif s.step%cfg.train.ckpt_every and (k==FIRST or mx(now-s.ts>CFG["every_min"]*60)): s.save()
      return L
  torch.manual_seed(cfg.seed); say("building 2B model,",mode,"..."); m=QixiV2(cfg,allocate_banks=False).to(dev); t=Wk(m,W,ctx)
  if FAST>=2:
    from qixi_v2.train import fast as FF
    fh=FF.install(t,recompute=FAST==3); g_=t.store.grad_sq; g0[0]=lambda s:g_(); t.store.grad_sq=lambda:gsq(t.store)
    clear,stock=fh.clear,(lambda s:fh.uninstall())
  t.monitor.patience=10**9; t.buf.capacity=min(t.buf.capacity,CFG["replay_cap"]//(2 if LEAN else 1)); HM.install(t.buf,IT)
  t.collector.collect=timed("col",t.collector.collect); t._sample=timed("smp",t._sample)
  say(f"threads/rank={torch.get_num_threads()} fast={FAST}")
  def setB(B):
    t.cfg=t.collector.cfg=cfg.replace(train={"batch":B}); t.collector.B=B; t.collector.envs=[]; t.collector.st=None
  if srcs: t.load(srcs[r]); HM.trim()
  say(f"rank0 rss after load={HM.gb(HM.rss()[0])}GB replay={t.buf.n}"+(" lean" if LEAN else ""))
  st0=t.step; say("start at step",st0,("(resumed)" if st0 else "(fresh)"))
  if st0: t.collector.rng=np.random.default_rng(cfg.seed+st0*7+r)
  t.ensure_window()
  best=B0 or cfg.train.batch
  up=[b for b in (CFG["tune"] if cuda else CFG.get("tune_cpu",[])) if b>best] if FAST==2 and a.get("tune",True) else []
  if up:
    import copy,gc
    from qixi_v2.train import fast_data as FD
    setB(best)
    while not t.buf.can_sample(cfg.train.seq_len): FD.collect_p1(t.collector,cfg.train.seq_len,0.)
    core={k:v.detach().cpu().clone() for k,v in T.core_state(m).items()}
    keep=(copy.deepcopy(t.scaler.state_dict()),t.demand.clone(),t.in_window,copy.deepcopy(t.rng.bit_generator.state),t.monitor.low)
    from qixi_v2.train.checkpoint import rng_state,set_rng_state
    rs=rng_state()
    t.ctx,t.per_rank,solo[0]=QD.DistCtx(device=dev),False,True
    res=None if (t.opt.state or not cuda) else torch.empty(sum(p.numel()*8 for g in t.opt.param_groups for p in g["params"]),dtype=torch.uint8,device=dev)
    t.in_window=0
    sstep=t.store.step; t.opt.step=lambda *x:None; t.store.step=lambda *x:t.store.zero_grad()
    top=0
    for B in [best]+up:
      try:
        gc.collect()
        if cuda: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        bt=t._sample(B,[])
        for i in range(2):
          t.step=st0; a0=time.time(); t.train_step([bt])
        o=(round(torch.cuda.max_memory_allocated()/1e9,2) if cuda else 0,round(time.time()-a0,2),"")
      except Exception as e:
        if B==best and "memory" not in repr(e).lower(): raise
        o=(99,1,repr(e)[:120])
      bt=None; t._zero(); t._routes=[]; clear()
      A=allg(o); say(f"tune batch {B}/GPU: (VRAM GB, s/step, err) {A}")
      thr=B/max(x[1] for x in A)
      if max(x[0] for x in A)>CFG["tune_gb"]: break
      if top and thr<top*CFG["tune_gain"]: break
      best,top=B,thr
    del res; del t.opt.step; t.store.step=sstep; T.load_core(m,core); del core
    if keep[0]: t.scaler.load_state_dict(keep[0])
    t.demand,t.in_window,t.monitor.low=keep[1],keep[2],keep[4]; t.rng.bit_generator.state=keep[3]; set_rng_state(rs)
    t.step,t._good,t.ctx,t.per_rank,solo[0]=st0,0,ctx,ep,False; clear()
    HM.trim()
    if cuda: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
  setB(best); say(f"CHOSEN batch {t.cfg.train.batch} per GPU")
  if r==0: wj(H+"/batch",t.cfg.train.batch)
  clear(); PH.clear(); t.ts=t.prev=t.cpu_t=time.time(); t.cpu0=time.process_time(); t.bgk=0
  try:
    if FAST>=2:
      from qixi_v2.train.fast_data import Pipeline
      t.pipe=Pipeline(fh,lambda s:s-st0==FIRST or time.time()-t.ts>CFG["every_min"]*60-60)
      t.pipe.fit(a.get("max") or None,log_every=10)
    else: t.fit(a.get("max") or None,log_every=10)
  except Stop: t.save()
  bar(); os._exit(0)


# ---------------- supervisor ----------------
REP={"status":"started","run_id":CFG["run_id"],"metrics":{},"error":""}
def report(**k):
  REP.update(k); REP["elapsed_h"]=round((time.time()-T0)/3600,3)
  with open(OUT+"/run_report.json","w") as f: json.dump(REP,f,indent=2)
def sh(c): return subprocess.run(c,shell=True,capture_output=True,text=True)
def find_input():
  best=None
  for d,_,fs in os.walk(INP,followlinks=True):
    if IDX in fs:
      i=rj(os.path.join(d,IDX))
      if i and (best is None or i["step"]>best[1]["step"]): best=(d,i)
  return best
def common(work):
  """Newest step present for both ranks."""
  sets=[{os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{work}/rank{r}/step_*/manifest.json")} for r in (0,1)]
  c=sorted(sets[0]&sets[1])
  return [f"{work}/rank{r}/{c[-1]}" for r in (0,1)] if c else []
def publish():
  ps=common(W)
  if not ps: return None
  step=int(ps[0][-8:]); tot=sum(dsize(p) for p in ps)
  if not W.startswith(OUT+"/") and tot>shutil.disk_usage(OUT).free-2e8:
    raise RuntimeError(f"checkpoint {tot/1e9:.1f} GB does not fit in {OUT}")
  t_=time.time(); dst=OUT+"/ckpt"; files={}
  for p in ps:
    rel=os.path.relpath(p,W); d=dst+"/"+rel
    if os.path.abspath(p)!=os.path.abspath(d):
      os.makedirs(os.path.dirname(d),exist_ok=True); rm(d); shutil.move(p,d)
    for f in os.listdir(d): files[f"ckpt/{rel}/{f}"]=os.path.getsize(d+"/"+f)
  if os.path.exists(W+"/log.jsonl") and os.path.abspath(W)!=os.path.abspath(dst): shutil.copy(W+"/log.jsonl",dst+"/log.jsonl")
  i={"step":step,"mode":"ep2","bytes":tot,"files":files,"run_id":CFG["run_id"],"commit":CFG["commit"],"batch":rj(H+"/batch")}
  wj(OUT+"/"+IDX,i); log(f"published checkpoint {step} ({tot/1e9:.2f} GB) to {dst} in {time.time()-t_:.0f}s")
  return i
DRV=None
def offer():
  if DRV is None: return
  try:
    sv=rj(H+"/saved")
    if sv and sv>DRV.seen:
      ps=common(W)
      if ps: DRV.offer(ps)
  except Exception as e: log("drive: offer failed:",type(e).__name__)
def kill(p):
  try: os.killpg(p.pid,9)
  except OSError: pass
  p.wait()
def tail(n=30):
  try:
    with open(OUT+"/train.log",errors="replace") as f: return "".join(f.readlines()[-n:])
  except OSError: return ""

def load_mod(name):
  import importlib.util
  sp=importlib.util.spec_from_file_location(name,REPO+f"/qixi_v2/train/{name}.py")
  mod=importlib.util.module_from_spec(sp); sp.loader.exec_module(mod); return mod
def memline(HM,p):
  tot,free=HM.host(); pr=getattr(DRV,"proc",None)
  rc_=f" rclone={HM.gb(HM.rss(pr.pid)[0])}" if pr else ""
  return f"RAM(GB) used={HM.gb(tot-free)}/{HM.gb(tot)} free={HM.gb(free)} workers=[{', '.join(HM.gb(v) for v in HM.group_rss(p.pid)[:2])}]{rc_}",free
def main():
  global H,REPO,W
  os.makedirs(OUT,exist_ok=True); report()
  if not TINY and not CFG.get("tpu"):
    log(sh("nvidia-smi -L; free -g; nproc; df -h /tmp /kaggle/working").stdout)
    ng=sh("nvidia-smi -L").stdout.count("GPU ")
    if ng<2: raise RuntimeError(f"need 2 GPUs (T4 x2), found {ng}")
  elif CFG.get("tpu"):
    log(sh("free -g; nproc; df -h /tmp /kaggle/working").stdout)
  os.makedirs(H,exist_ok=True)
  if "QW" not in os.environ and not TINY and (os.stat(H).st_dev==os.stat(OUT).st_dev or shutil.disk_usage(H).free<20e9):
    W=OUT+"/ckpt"
  os.makedirs(W,exist_ok=True)
  if not os.path.isdir(REPO+"/qixi_v2"):
    for k in range(4):
      _br=CFG.get("branch") or ("tpu-path" if CFG.get("tpu") else "v2-implementation")
      rm(REPO); r_=sh(f"git clone -q -b {_br} {CFG['repo']} {REPO}")
      if r_.returncode==0: break
      time.sleep(15)
    else: raise RuntimeError("git clone failed: "+r_.stderr[-300:])
    if CFG["commit"] and sh(f"git -C {REPO} checkout -q {CFG['commit']}").returncode: raise RuntimeError("checkout failed")
  HM=load_mod("hostmem")
  found=find_input(); srcs=[]; s0=0
  if found:
    d,i=found
    bad=[f for f,n in i["files"].items() if not os.path.exists(d+"/"+f) or os.path.getsize(d+"/"+f)!=n]
    if bad: raise RuntimeError(f"input checkpoint incomplete: {bad[:3]}")
    srcs=sorted(os.path.dirname(d+"/"+f) for f in i["files"] if f.endswith("manifest.json")); s0=i["step"]
    log(f"found input checkpoint step {s0} in {d}")
  global DRV
  if CFG["drive"]:
    try:
      import importlib.util
      sp=importlib.util.spec_from_file_location("drive_sync",REPO+"/qixi_v2/train/drive_sync.py")
      DS=importlib.util.module_from_spec(sp); sp.loader.exec_module(DS)
      DRV=DS.setup(INP,H,log,os.environ.get("QDRIVE_ROOT",DS.ROOT),CFG["drive_keep"])
      log("drive: upload enabled ->",DRV.root) if DRV else log("drive: no rclone config attached, upload disabled")
    except Exception as e:
      DRV=None; log("drive: setup FAILED:",type(e).__name__,str(e)[:200])
      if not srcs: raise RuntimeError("drive setup failed and no local checkpoint; refusing to restart from 0")
  # Resume from the newest checkpoint across Kaggle input and Drive (a cancelled session leaves only Drive).
  want=CFG["drive_resume"]
  if want and not DRV: raise RuntimeError(f"resume from Drive {want} requested but Drive is unavailable")
  if DRV:
    try: c=DRV.find_latest(0 if want else s0,want)
    except Exception as e:
      if want or not srcs or s0<CFG["expect_step"]: raise
      c=None; log("drive: lookup failed, keeping input checkpoint:",str(e)[:200])
    if c:
      if srcs: log(f"using Drive checkpoint {c[0]} instead of input checkpoint {s0}")
      s0,srcs=DRV.fetch_latest(H+"/drive_in",name=c[1].rsplit("/",1)[1])
      log(f"found Drive checkpoint step {s0}")
  if DRV and srcs: DRV.seen=max(DRV.seen,s0)
  if s0<CFG["expect_step"]: raise RuntimeError(f"expected checkpoint >= {CFG['expect_step']} under {INP}, found {s0}; refusing to restart")
  report(status="running",resumed_from=s0,work=W)
  if CFG.get("tpu"):
    sys.path.insert(0,REPO)
    from qixi_v2.train.tpu import run_headless_tpu, effective_train_hours
    eff_h=effective_train_hours(CFG["hours"],CFG.get("margin_min",60))
    log(f"TPU mode enabled: precision={CFG.get('tpu_precision','bf16')} batch={CFG['batch']}/core train_hours={eff_h:.2f} (margin>={CFG.get('margin_min',60)}m)")
    resume_root=os.path.dirname(os.path.dirname(srcs[0])) if srcs else ""
    dcfg={"enabled":True,"exe":DRV.exe,"conf":DRV.conf,"remote":DRV.root,"stage":DRV.stage,"keep":CFG["drive_keep"]} if DRV is not None else None
    run_headless_tpu(dict(CFG,t0=T0,repo_dir=REPO,home_dir=H),W,resume_root=resume_root,drive_cfg=dcfg)
    return ""
  me=H+"/q.py"
  with open(__file__) as f, open(me,"w") as g: g.write(f.read())
  env=dict(os.environ,QH=H,QREPO=REPO,QW=W,OMP_NUM_THREADS=str(max(1,(os.cpu_count() or 2)//2)),PYTHONUNBUFFERED="1",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
  env.pop("MPLBACKEND",None)
  deadline=T0+CFG["hours"]*3600; hard=deadline+CFG["grace_min"]*60
  B=CFG["batch"]; fails=0; err=""; fast=int(os.environ.get("QFAST",CFG["fast"])); tuned_off=False; lean=0
  while True:
    for f in ("STOP","saved","beat","saving"):
      if os.path.exists(H+"/"+f): os.remove(H+"/"+f)
    for o in glob.glob(W+"/rank?/.tmp_*"): rm(o)
    cur=common(W)
    if cur: srcs=cur
    a={"mode":"ep2","batch":B,"srcs":srcs,"max":CFG["max_steps"],"fast":fast,"tune":not tuned_off,"lean":lean}
    log(f"training ep2 on 2 devices, batch {B}/device, src={srcs[0] if srcs else 'fresh'}")
    lf=open(OUT+"/train.log","a"); start=os.path.getsize(OUT+"/train.log")
    p=subprocess.Popen([sys.executable,"-m","torch.distributed.run","--standalone","--nproc_per_node=2",me,json.dumps(a)],env=env,stdout=lf,stderr=subprocess.STDOUT,start_new_session=True)
    rf=open(OUT+"/train.log",errors="replace"); rf.seek(start); t1=time.time(); why=""; low_=(1e18,""); nextlog=t1+60; k0=HM.oom_kills()
    while True:
      rc=p.poll(); chunk=rf.read()
      if chunk: print(chunk,end="",flush=True)
      if rc is not None: break
      now=time.time(); beat=rj(H+"/beat")
      offer()
      try:
        ml,free=memline(HM,p)
        if free<low_[0]: low_=(free,time.strftime("[%H:%M:%S] ")+ml)
        if now>nextlog: log(ml); nextlog=now+CFG["ram_log_min"]*60
      except Exception: pass
      if now>deadline and not os.path.exists(H+"/STOP"):
        open(H+"/STOP","w").close(); log("time budget reached, saving and stopping")
      if now>hard: why="hard time limit"
      elif beat and now-beat>CFG["stall_min"]*60: why="training stalled"
      elif not beat and now-t1>CFG["init_min"]*60: why="startup stalled"
      if why: log(why); kill(p); rc=1; break
      time.sleep(1 if TINY else 5)
    kill(p); lf.close(); rf.close(); offer()
    m=rj(H+"/step")
    if m: report(metrics=m)
    if rc==0: err=""; break
    with open(OUT+"/train.log",errors="replace") as f: f.seek(start); out=f.read()[-20000:]
    err=(why+"\n" if why else "")+tail()
    fails=0 if rj(H+"/saved") else fails+1
    if time.time()>deadline: break
    oom="OutOfMemory" in out or "out of memory" in out.lower()
    k1=HM.oom_kills(); killed=bool(re.search(r"exitcode: -9|SIGKILL",out)) or rc in (-9,137)
    hostoom=not why and not oom and (killed or (k0 is not None and k1 is not None and k1>k0))
    if hostoom:
      sv=rj(H+"/saving")
      log(f"worker SIGKILLed, likely host OOM (oom_kill counter {k0}->{k1}"+(f", while saving checkpoint {sv}" if sv else "")+f"); lowest free: {low_[1] or 'n/a'}")
      REP["host_oom"]=REP.get("host_oom",0)+1; report()
      if fast>=2 and lean<CFG["host_retries"]:
        lean+=1; tuned_off=True; fails=0; log("retrying fast =",fast,"in lean host-memory mode"); continue
    if fast>=2:   # any failure on the v2 path: degrade instead of shrinking the batch or giving up
      tuned_off=tuned_off or (rj(H+"/batch") or B)>B or oom
      reason=(why or ' '.join(re.findall(r'^\w*(?:Error|Exception)\b.*$',out,re.M)[:2]))[:500]
      fast=3 if (fast==2 and oom) else 1; fails=0; log(f"fast path failed (rc={rc}): {reason}"); log("falling back to fast =",fast); continue
    if oom:
      low=[b for b in LADDER if b<B]
      if low: B=low[-1]; fails=0; log("OOM, retry with batch",B); continue
    if fails>CFG["retries"]: break
    log(f"worker failed (rc={rc}), retrying")
  return err

if len(sys.argv)>1 and sys.argv[1].startswith("{"):
  try: worker(json.loads(sys.argv[1]))
  except BaseException: traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
else:
  err=""
  try: err=main()
  except BaseException: err=traceback.format_exc(); print(err,flush=True)
  pub=None
  if DRV is not None and not CFG.get("tpu"):
    try:
      ps=common(W)
      if ps: DRV.offer(ps)
      # stay inside Kaggle's 12 h GPU / 9 h TPU cap
      _cap_h=8.85 if CFG.get("tpu") else 11.75
      _wait_cap=max(CFG["drive_wait_min"],CFG.get("margin_min",60) if CFG.get("tpu") else CFG["drive_wait_min"])*60
      wait_=max(0,min(_wait_cap,T0+min(_cap_h*3600,CFG["hours"]*3600+(_wait_cap if CFG.get("tpu") else 40*60))-time.time()))
      REP["drive_step"]=DRV.close(wait_); REP["drive_failed"]=DRV.failed
    except Exception as e: log("drive: shutdown failed:",type(e).__name__)
  try: pub=publish()
  except BaseException: err+=traceback.format_exc(); print(err,flush=True)
  m=rj(H+"/step") or REP["metrics"]
  report(status="error" if err else "complete",error=err[-4000:],metrics=m,ckpt_step=pub and pub["step"],ckpt_bytes=pub and pub["bytes"])
  log("RUN",REP["status"],json.dumps(m))
  # Exit cleanly when a checkpoint was saved so Kaggle keeps the output; run_report.json carries the error.
  if err and not pub: sys.exit(1)
