from __future__ import annotations
import json
import time
from pathlib import Path
import numpy as np
import pybullet as p
import torch
import yaml
from scipy.spatial.transform import Rotation
from .config import ROOT,control_counts,save_json,fingerprint
from .robot import Q_MIN,Q_MAX,PandaKinematics,environment_sdf
from .spline import Spline
from .world import World
from .rrt_connect import RRTConnect

def sample_configuration(world,rng):
    if world.scene=="warehouse":
        regions=list(yaml.safe_load((ROOT/"sources/warehouse_tasks.yaml").read_text())["pose_regions"].values())
        for _ in range(1000):
            region=regions[int(rng.integers(len(regions)))]
            pos=[rng.uniform(*bounds[int(rng.integers(len(bounds)))]) for bounds in region["translation"].values()]
            rotation=region["rotation"]
            angles=[rng.uniform(*rotation[k][0]) for k in ("x","y","z")]
            R=Rotation.from_matrix(rotation["base"])*Rotation.from_euler("xyz",angles,degrees=True)
            rest=rng.uniform(Q_MIN,Q_MAX)
            world.reset(rest)
            sol=p.calculateInverseKinematics(world.robot,world.links["panda_grasptarget"],pos,R.as_quat().tolist(),
                maxNumIterations=300,residualThreshold=1e-5,physicsClientId=world.client)
            q=np.asarray(sol[:7])
            got,Rgot=world.fk(q)
            if np.linalg.norm(got-pos)<.005 and Rotation.from_matrix(R.as_matrix()@Rgot.T).magnitude()<.05 and world.valid(q,.002):
                return q
        raise RuntimeError("No valid warehouse IK configuration")
    for _ in range(5000):
        q=rng.uniform(Q_MIN+.03,Q_MAX-.03)
        if world.valid(q,.002):
            return q
    raise RuntimeError("No valid random configuration")

def validate_spline(world,spline,full,points=256):
    q,dq,ddq=spline.evaluate(full,points)
    if np.any(q<Q_MIN-1e-7) or np.any(q>Q_MAX+1e-7):
        return False
    return all(world.valid(row,.001) for row in q)

def generate(cfg,scene,out):
    directory=Path(out)/"data"/scene
    directory.mkdir(parents=True,exist_ok=True)
    signature=fingerprint({"dataset":cfg["dataset"],"trajectory":cfg["trajectory"],"scene":scene,"seed":cfg["seed"]})
    manifest_path=directory/"manifest.json"
    total=cfg["dataset"]["count"][scene]
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest["signature"]!=signature:
            raise ValueError("Dataset configuration changed; use a different run directory")
    else:
        manifest={"signature":signature,"scene":scene,"requested":total,"completed":0,"shards":[],"attempts":0,"rejected_splines":0}
        save_json(manifest_path,manifest)
    spline=Spline(control_counts(cfg,scene)[0],cfg["trajectory"]["degree"],cfg["trajectory"]["duration"])
    t0=time.perf_counter()
    with World(cfg,scene) as world:
        while manifest["completed"]<total:
            shard=len(manifest["shards"])
            rng=np.random.default_rng(cfg["seed"]+shard*1009+(100000 if scene=="warehouse" else 0))
            rrt=RRTConnect(Q_MIN,Q_MAX,lambda q:world.valid(q,.002),
                step_size=np.pi/(80 if scene=="warehouse" else 30),edge_resolution=cfg["dataset"]["rrt_edge_resolution"],
                maximum_iterations=cfg["dataset"]["rrt_iterations"],goal_bias=.08,rng=rng)
            count=min(cfg["dataset"]["shard_size"],total-manifest["completed"])
            rows=[]
            for attempt in range(count*cfg["dataset"]["max_attempt_factor"]):
                manifest["attempts"]+=1
                start,goal=sample_configuration(world,rng),sample_configuration(world,rng)
                if np.linalg.norm(goal-start)<cfg["dataset"]["minimum_q_distance"]:
                    continue
                path,stats=rrt.plan(start,goal)
                if path is None:
                    continue
                path=rrt.shortcut(path,attempts=cfg["dataset"]["shortcuts"])
                full=spline.fit(path)
                if not validate_spline(world,spline,full):
                    manifest["rejected_splines"]+=1
                    continue
                position,rotation=world.fk(goal)
                # Validation contexts are disjoint; partition before normalization.
                val_mod=max(2,round(1/cfg["dataset"]["validation_fraction"]))
                idx=manifest["completed"]+len(rows)
                rows.append(dict(free=spline.extract(full),full=full,start=start,goal=goal,
                                 position=position,rotation=rotation,validation=idx%val_mod==0,
                                 rrt_time=stats["time_s"]))
                if len(rows)%8==0:
                    print(f"data {scene}: {manifest['completed']+len(rows)}/{total}; attempts={manifest['attempts']}",flush=True)
                if len(rows)==count:
                    break
            if len(rows)!=count:
                save_json(manifest_path,manifest)
                raise RuntimeError("Dataset attempt limit reached; no partial shard counted as complete")
            file=directory/f"shard_{shard:06d}.npz"
            # Atomic, recoverable checkpoint of one shard.
            temporary=file.with_suffix(".tmp.npz")
            np.savez_compressed(temporary,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
            temporary.replace(file)
            manifest["shards"].append(file.name)
            manifest["completed"]+=count
            manifest["last_invocation_seconds"]=time.perf_counter()-t0
            save_json(manifest_path,manifest)
    return directory

def iter_shards(directory):
    manifest=json.loads((Path(directory)/"manifest.json").read_text())
    for name in manifest["shards"]:
        with np.load(Path(directory)/name,allow_pickle=False) as data:
            yield {k:data[k] for k in data.files}
