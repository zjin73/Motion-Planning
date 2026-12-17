"""Train from scratch, fine-tune trusted weights, or resume an owned run."""
from pathlib import Path
import hashlib
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from .paths import resource_root, resolve_weights, weights_root
from .io import read, save
from .mpd.config import fingerprint, control_counts, file_hash
from .mpd.spline import Spline
from .mpd.robot import PandaKinematics, Q_MIN, Q_MAX


def default_dataset():
    return resource_root()/'training/warehouse'


def available_weights():
    rows=[]
    for folder in sorted(weights_root().iterdir()):
        if folder.is_dir() and (folder/'checkpoint.pt').is_file():
            rows.append(dict(name=folder.name,path=str(folder/'checkpoint.pt'),
                             manifest=read(folder/'manifest.json') if (folder/'manifest.json').exists() else None))
    return rows


def validate_dataset(directory):
    directory=Path(directory).expanduser().resolve()
    manifest=read(directory/'manifest.json')
    if manifest['completed'] != manifest['requested'] or not manifest['shards']:
        raise ValueError('Training dataset must be complete and nonempty')
    total=valid=0; length=None; hashes={}
    for name in manifest['shards']:
        path=(directory/name).resolve()
        if path.parent != directory:
            raise ValueError('Shard paths must be files directly inside the dataset directory')
        hashes[name]=file_hash(path)
        with np.load(path,allow_pickle=False) as d:
            n=len(d['free']);mask=d['validation']
            if mask.dtype!=np.bool_ or mask.shape!=(n,) or not (~mask).any():
                raise ValueError('Every shard needs a boolean validation mask and training rows')
            for key, shape in [('start',(n,7)),('position',(n,3)),('rotation',(n,3,3))]:
                if d[key].shape!=shape or not np.isfinite(d[key]).all():
                    raise ValueError(f'Invalid {key} shape or values')
            free=d['free']
            if free.ndim!=3 or free.shape[2]!=7 or free.shape[1]%8 or not np.isfinite(free).all():
                raise ValueError('free must be finite [samples, multiple-of-8, 7] control points')
            if length is not None and length!=free.shape[1]:
                raise ValueError('All shards must have the same number of control points')
            if not np.allclose(d['rotation'].transpose(0,2,1)@d['rotation'],np.eye(3),atol=1e-5) or not np.allclose(np.linalg.det(d['rotation']),1,atol=1e-5):
                raise ValueError('Goal rotations must belong to SO(3)')
            length=free.shape[1];total+=n;valid+=int(mask.sum())
    if total!=manifest['completed'] or not 0<valid<total:
        raise ValueError('Manifest counts or train/validation split are invalid')
    return dict(samples=total,validation=valid,training=total-valid,free_controls=length,sha256=hashes)


def prepare_dataset(control_points, output_dir, validation_fraction=.125, seed=20261022):
    """Export local-frame, single-arm quintic spline examples [M,C,7].

    Each row is a full control polygon with first/last three controls fixed.
    Geometry/feasibility provenance remains the data supplier's responsibility;
    this function validates representation, limits and endpoint pose consistency.
    """
    full=np.asarray(control_points,float)
    if full.ndim!=3 or full.shape[2]!=7 or len(full)<8 or (full.shape[1]-5)%8:
        raise ValueError('Require at least 8 full splines [M,8k+5,7]')
    if not np.isfinite(full).all() or np.any(full<Q_MIN) or np.any(full>Q_MAX):
        raise ValueError('Control points must be finite and satisfy joint limits')
    if not np.allclose(full[:,:3],full[:,:1]) or not np.allclose(full[:,-3:],full[:,-1:]):
        raise ValueError('Repeat each endpoint in its first/last three control points')
    if not 0<validation_fraction<1:
        raise ValueError('validation_fraction must lie strictly between 0 and 1')
    out=Path(output_dir).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    spline=Spline(full.shape[1]);kin=PandaKinematics()
    with torch.no_grad():
        pose=kin.forward(torch.tensor(full[:,-1],dtype=torch.float64))['panda_grasptarget'].numpy()
    n=len(full);mask=np.zeros(n,dtype=bool)
    count=max(1,min(n-1,int(round(n*validation_fraction))))
    mask[np.random.default_rng(seed).permutation(n)[:count]]=True
    shard=out/'shard_000000.npz'
    np.savez_compressed(shard,full=full,free=spline.extract(full),start=full[:,0],goal=full[:,-1],
                        position=pose[:,:3,3],rotation=pose[:,:3,:3],validation=mask)
    save(out/'manifest.json',dict(requested=n,completed=n,shards=[shard.name],scene='warehouse',
        signature=fingerprint(dict(shard_sha256=file_hash(shard),seed=seed)),
        provenance='User-supplied single-arm control polygons; collision feasibility not certified on import'))
    validate_dataset(out)
    return out


def train_model(dataset=None, output_dir='weights/retrained', steps=4000, batch_size=64,
                learning_rate=3e-4, device='cpu', seed=20261001, resume=False,
                initialize_from=None):
    """steps is the TOTAL target step count, including previous resumed steps.

    initialize_from=None: train from scratch; 'default'/path: fine-tune using
    that checkpoint's normalizer. Default weights are immutable in either mode.
    """
    dataset=Path(default_dataset() if dataset is None else dataset).resolve()
    out=Path(output_dir).expanduser().resolve()
    protected=resolve_weights().parent
    if out==protected or protected in out.parents or out in protected.parents:
        raise ValueError('Training cannot overwrite or contain bundled default weights')
    if out==dataset or dataset in out.parents or out in dataset.parents:
        raise ValueError('Training output must be separate from the dataset')
    if not isinstance(steps,int) or steps<1 or not isinstance(batch_size,int) or batch_size<1 or not np.isfinite(learning_rate) or learning_rate<=0:
        raise ValueError('steps/batch_size must be positive integers; learning_rate must be positive')
    info=validate_dataset(dataset)
    cfg=read(resource_root()/'default_config.json')
    cfg['trajectory']['desired_control_points']['warehouse']=info['free_controls']+5
    cfg['seed']=int(seed)
    cfg['training'].update(steps=steps,batch=batch_size,lr=learning_rate,device=device,
                           save_every=min(400,steps),validation_every=min(200,steps))
    initial=None if initialize_from is None else resolve_weights(initialize_from)
    signature=dict(dataset_hashes=info['sha256'],batch=batch_size,lr=learning_rate,device=device,
                   seed=seed,initial=None if initial is None else file_hash(initial))
    spec=out/'training_request.json'
    if resume:
        if not (out/'checkpoint.pt').is_file() or not spec.is_file():
            raise FileNotFoundError('Resume needs an existing checkpoint and training_request.json')
        if read(spec)['signature']!=signature:
            raise ValueError('Resume settings/dataset differ; use a new output folder')
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    save(spec,dict(signature=signature,target_steps=steps,mode='finetune' if initial else 'scratch',dataset=str(dataset)))
    save(out/'training_config.json',cfg)
    from .mpd.diffusion import train
    with threadpool_limits(limits=1):
        result=train(cfg,'warehouse',out,dataset_dir=dataset,model_dir=out,initial_checkpoint=initial)
    save(out/'dataset_audit.json',info)
    return result
