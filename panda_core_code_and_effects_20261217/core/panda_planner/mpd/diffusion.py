from __future__ import annotations
import copy
import json
import time
from pathlib import Path
import numpy as np
import torch
from .model import MPDDenoiser
from .costs import Normalizer
from .config import save_json,file_hash,fingerprint
from .dataset import iter_shards

def cosine_schedule(n=100):
    x=torch.linspace(0,n,n+1,dtype=torch.float64)
    abar=torch.cos((x/n+.008)/1.008*np.pi/2).square()
    abar=abar/abar[0]
    beta=(1-abar[1:]/abar[:-1]).clamp(1e-5,.999)
    return torch.cumprod(1-beta,dim=0).float()

def time_pairs(n,steps,seed=0):
    if not 1<=steps<=n:
        raise ValueError("Invalid DDIM step count")
    sequence=(np.linspace(0,np.sqrt(n*.9),steps)**2).astype(int)
    sequence=np.unique(sequence)
    if len(sequence)<steps:
        rng=np.random.default_rng(seed)
        unused=np.setdiff1d(np.arange(n),sequence)
        sequence=np.sort(np.r_[sequence,rng.choice(unused,steps-len(sequence),replace=False)])
    times=sequence[::-1].tolist()+[-1]
    return list(zip(times[:-1],times[1:]))

def condition(norm,start,position,rotation,device):
    return [torch.as_tensor(x,dtype=torch.float32,device=device) for x in
            [norm.start(start),norm.position(position),rotation]]

@torch.no_grad()
def update_ema(ema,model,step,decay,every=1,start=0):
    if step%every:
        return
    if step<start:
        ema.load_state_dict(model.state_dict())
    else:
        for dest,src in zip(ema.parameters(),model.parameters()):
            dest.lerp_(src,1-decay)

def ddim_update(x,epsilon,alpha,alpha_next):
    """Deterministic DDIM with consistent epsilon after clipping x0."""
    x0=((x-(1-alpha).sqrt()*epsilon)/alpha.sqrt()).clamp(-1,1)
    consistent=(x-alpha.sqrt()*x0)/(1-alpha).sqrt()
    return alpha_next.sqrt()*x0+(1-alpha_next).sqrt()*consistent

def train(cfg,scene,out,dataset_dir=None,model_dir=None,initial_checkpoint=None):
    out=Path(out)
    directory=Path(dataset_dir) if dataset_dir is not None else out/"data"/scene
    model_dir=Path(model_dir) if model_dir is not None else out/"models"/scene
    model_dir.mkdir(parents=True,exist_ok=True)
    data_manifest=json.loads((directory/"manifest.json").read_text())
    if data_manifest["completed"]!=data_manifest["requested"]:
        raise ValueError("Complete the dataset before training")
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(cfg["seed"])
    rng=np.random.default_rng(cfg["seed"])
    device=torch.device(cfg["training"].get("device",cfg["device"]))
    # Streaming normalization: never materialize the paper-scale dataset.
    lo,hi=np.full(7,np.inf),np.full(7,-np.inf)
    slo,shi=np.full(7,np.inf),np.full(7,-np.inf)
    plo,phi=np.full(3,np.inf),np.full(3,-np.inf)
    validation=[]
    shard_counts=[]
    for data in iter_shards(directory):
        mask=~data["validation"]
        cp=data["free"][mask]
        lo=np.minimum(lo,cp.min((0,1)));hi=np.maximum(hi,cp.max((0,1)))
        slo=np.minimum(slo,data["start"][mask].min(0));shi=np.maximum(shi,data["start"][mask].max(0))
        plo=np.minimum(plo,data["position"][mask].min(0));phi=np.maximum(phi,data["position"][mask].max(0))
        shard_counts.append(int(mask.sum()))
        if sum(len(x[0]) for x in validation)<128:
            m=data["validation"]
            validation.append(tuple(data[k][m] for k in ["free","start","position","rotation"]))
    norm=Normalizer(lo,np.maximum(hi,lo+1e-6),plo,np.maximum(phi,plo+1e-6))
    if cfg["training"].get("separate_start_normalization",False):
        norm=Normalizer(lo,np.maximum(hi,lo+1e-6),plo,np.maximum(phi,plo+1e-6),slo,np.maximum(shi,slo+1e-6))
    model=MPDDenoiser(cfg["network"]).to(device)
    ema=copy.deepcopy(model).eval()
    if initial_checkpoint is not None:
        initialized, norm, initial = load_model(initial_checkpoint,device)
        if initial['network'] != cfg['network']:
            raise ValueError('Fine-tuning requires a matching network architecture')
        model.load_state_dict(initialized.state_dict());ema.load_state_dict(initialized.state_dict())
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg["training"]["lr"])
    alpha=cosine_schedule(cfg["training"]["diffusion_steps"]).to(device)
    checkpoint=model_dir/"checkpoint.pt"
    signature_payload={"data":data_manifest["signature"],"network":cfg["network"],
                           "batch":cfg["training"]["batch"],"lr":cfg["training"]["lr"],
                           "ema":cfg["training"]["ema"],"diffusion_steps":cfg["training"]["diffusion_steps"]}
    if initial_checkpoint is not None:
        signature_payload['initial_checkpoint_sha256']=file_hash(initial_checkpoint)
    protocol={k:cfg["training"].get(k,v) for k,v in dict(ema_update_every=1,ema_start=0,
              clip_grad_norm=1.,separate_start_normalization=False).items()}
    # Keep the legacy pilot signature stable, but reject incompatible fresh protocols.
    if protocol!=dict(ema_update_every=1,ema_start=0,clip_grad_norm=1.,separate_start_normalization=False):
        signature_payload["training_protocol"]=protocol
    signature=fingerprint(signature_payload)
    first_step=0
    history=[]
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        if saved["signature"]!=signature:
            raise ValueError("Checkpoint/data configuration mismatch")
        model.load_state_dict(saved["model"]);ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        first_step=saved["step"]
        torch.set_rng_state(saved["torch_rng"].cpu());rng.bit_generator.state=saved["numpy_rng"]
        if device.type=="mps" and saved.get("mps_rng") is not None:
            torch.mps.set_rng_state(saved["mps_rng"].cpu())
        if device.type=="cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"].cpu(),device)
        history=saved["history"]
        if first_step>=cfg["training"]["steps"]:
            return checkpoint
    val_arrays=[np.concatenate([row[k] for row in validation])[:128] for k in range(4)]
    val_clean=torch.as_tensor(norm.normalize(val_arrays[0]),dtype=torch.float32,device=device)
    val_cond=condition(norm,*val_arrays[1:],device)
    val_t=torch.linspace(0,len(alpha)-1,len(val_clean),device=device).long()
    fixed_rng=torch.Generator().manual_seed(cfg["seed"]+99)
    val_noise=torch.randn(val_clean.shape,generator=fixed_rng).to(device)
    val_a=alpha[val_t][:,None,None]
    val_noisy=val_a.sqrt()*val_clean+(1-val_a).sqrt()*val_noise
    if device.type!="cpu":
        from .backend import gradient_parity
        report=gradient_parity(model,[val_noisy[:4],val_t[:4].float(),*[c[:4] for c in val_cond]],val_noise[:4])
        save_json(model_dir/"accelerator_preflight.json",report)
        if not report["accepted"]:
            raise RuntimeError(f"Accelerator gradient parity failed: {report}. Use CPU or a separately validated backend.")
    probabilities=np.asarray(shard_counts)/sum(shard_counts)
    shard_cache={}
    t0=time.perf_counter()
    cumulative=history[-1]["seconds"] if history else 0
    for step in range(first_step+1,cfg["training"]["steps"]+1):
        index=int(rng.choice(len(shard_counts),p=probabilities))
        if index not in shard_cache:
            if len(shard_cache)>=8:
                shard_cache.pop(next(iter(shard_cache)))
            with np.load(directory/data_manifest["shards"][index]) as d:
                mask=~d["validation"]
                shard_cache[index]={k:d[k][mask] for k in ["free","start","position","rotation"]}
        data=shard_cache[index]
        ids=rng.integers(len(data["free"]),size=cfg["training"]["batch"])
        clean=torch.as_tensor(norm.normalize(data["free"][ids]),dtype=torch.float32,device=device)
        cond=condition(norm,data["start"][ids],data["position"][ids],data["rotation"][ids],device)
        t=torch.randint(0,len(alpha),(len(clean),),device=device)
        noise=torch.randn_like(clean)
        a=alpha[t][:,None,None]
        pred=model(a.sqrt()*clean+(1-a).sqrt()*noise,t.float(),*cond)
        loss=(pred-noise).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if protocol["clip_grad_norm"] is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(),protocol["clip_grad_norm"])
        optimizer.step()
        update_ema(ema,model,step,cfg["training"]["ema"],protocol["ema_update_every"],protocol["ema_start"])
        if step==1 or step%cfg["training"]["validation_every"]==0 or step==cfg["training"]["steps"]:
            with torch.no_grad():
                val_loss=(ema(val_noisy,val_t.float(),*val_cond)-val_noise).square().mean().item()
            history.append(dict(step=step,train_loss=loss.item(),validation_loss=val_loss,
                                seconds=cumulative+time.perf_counter()-t0))
            save_json(model_dir/"history.json",history)
            print(f"train {scene} {step}/{cfg['training']['steps']}: loss={loss.item():.4f}, fixed validation={val_loss:.4f}",flush=True)
        if step%cfg["training"]["save_every"]==0 or step==cfg["training"]["steps"]:
            save={"model":model.state_dict(),"ema":ema.state_dict(),"optimizer":optimizer.state_dict(),
                  "step":step,"normalizer":norm.as_dict(),"network":cfg["network"],"signature":signature,
                  "torch_rng":torch.get_rng_state(),"numpy_rng":rng.bit_generator.state,"history":history,
                  "scene":scene,"data_signature":data_manifest["signature"]}
            save["training_device"]=str(device)
            save["training_protocol"]=protocol
            save["mps_rng"]=torch.mps.get_rng_state() if device.type=="mps" else None
            save["cuda_rng"]=torch.cuda.get_rng_state(device) if device.type=="cuda" else None
            tmp=checkpoint.with_suffix(".tmp.pt");torch.save(save,tmp);tmp.replace(checkpoint)
            save_json(model_dir/"manifest.json",dict(completed_steps=step,requested_steps=cfg["training"]["steps"],
                dataset_count=data_manifest["completed"],train_count=sum(shard_counts),validation_probe_count=len(val_clean),
                parameters=sum(x.numel() for x in model.parameters()),device=str(device),checkpoint_sha256=file_hash(checkpoint)))
    return checkpoint

def load_model(checkpoint,device="cpu"):
    # Bundled checkpoints contain optimizer/RNG metadata as well as tensors.
    # Verify the known file before deserializing; use only trusted checkpoints.
    checkpoint = Path(checkpoint)
    manifest = checkpoint.parent / 'manifest.json'
    if manifest.exists():
        expected = json.loads(manifest.read_text()).get('checkpoint_sha256')
        if expected and file_hash(checkpoint) != expected:
            raise ValueError('Checkpoint SHA-256 does not match its manifest')
    saved=torch.load(checkpoint,map_location=device,weights_only=False)
    model=MPDDenoiser(saved["network"]).to(device).eval()
    model.load_state_dict(saved["ema"])
    return model,Normalizer(**saved["normalizer"]),saved

class Planner:
    def __init__(self,cfg,model,cost):
        self.cfg,self.model,self.cost=cfg,model,cost
        if cfg["guidance"]["eta"] != 0:
            raise ValueError("This paper-profile implementation supports deterministic DDIM (eta=0) only")
        self.device=next(model.parameters()).device
        self.alpha=cosine_schedule(cfg["training"]["diffusion_steps"]).to(self.device)

    @torch.no_grad()
    def sample(self,start,position,rotation,samples,seed,method="mpd"):
        if method not in ("mpd","prior","prior_then_guide"):
            raise ValueError(method)
        cfg=self.cfg["guidance"]
        generator=torch.Generator().manual_seed(seed)
        z=torch.randn((samples,self.cost.spline.count-5,7),generator=generator).to(self.device)
        cond=condition(self.cost.norm,np.repeat(start[None],samples,0),np.repeat(position[None],samples,0),
                       np.repeat(rotation[None],samples,0),self.device)
        pairs=time_pairs(len(self.alpha),cfg["ddim_steps"],seed)
        chain=[z.cpu().numpy()]
        trace=[]
        t0=time.perf_counter()
        for stage,(k,previous) in enumerate(pairs):
            epsilon=self.model(z,torch.full((samples,),float(k),device=self.device),*cond)
            a=self.alpha[k];a_next=self.alpha[previous] if previous>=0 else torch.ones((),device=self.device)
            def update(x,eps):
                # Correct standard DDIM reconstruction, rather than the apparent
                # x0/epsilon argument mix-up in the public update_x helper.
                return ddim_update(x,eps,a,a_next)
            if method=="mpd" and stage>=len(pairs)-cfg["last_steps"]:
                anchor=z.clone()
                for inner in range(cfg["inner_steps"]):
                    grad,value,parts=self.cost.gradient(z,start,position,rotation)
                    eps=cfg["prior_weight"]*epsilon+cfg["gradient_weight"]*grad.clamp(-cfg["clip_gradient"],cfg["clip_gradient"])
                    z=anchor+(update(z,eps)-anchor).clamp(-cfg["max_delta"],cfg["max_delta"])
                    trace.append(dict(stage=stage,timestep=k,inner=inner,total=value.cpu().tolist(),
                                      components={name:x.cpu().tolist() for name,x in parts.items()},
                                      max_normalized_displacement=(z-anchor).abs().max().item(),
                                      seconds=time.perf_counter()-t0))
            else:
                z=update(z,epsilon)
            chain.append(z.cpu().numpy())
        if method=="prior_then_guide":
            anchor=z.clone()
            for inner in range(cfg["last_steps"]*cfg["inner_steps"]):
                grad,value,parts=self.cost.gradient(z,start,position,rotation)
                # Author's post-generation guidance reference uses lr=0.01.
                z=anchor+(z-.01*grad.clamp(-1,1)-anchor).clamp(-cfg["max_delta"],cfg["max_delta"])
                trace.append(dict(stage=15,timestep=-1,inner=inner,total=value.cpu().tolist(),
                                  components={name:x.cpu().tolist() for name,x in parts.items()},
                                  max_normalized_displacement=(z-anchor).abs().max().item(),seconds=time.perf_counter()-t0))
        full=self.cost.spline.augment(self.cost.norm.physical(z),start)
        q,dq,ddq=self.cost.spline.evaluate(full,self.cfg["trajectory"]["points"])
        values,parts=self.cost.components(z,start,position,rotation)
        return {"free":z.cpu().numpy(),"full":full.cpu().numpy(),"q":q.cpu().numpy(),"dq":dq.cpu().numpy(),
                "ddq":ddq.cpu().numpy(),"chain":np.stack(chain),"trace":trace,"cost":values.cpu().numpy(),
                "planning_seconds":time.perf_counter()-t0,"time_pairs":pairs}
