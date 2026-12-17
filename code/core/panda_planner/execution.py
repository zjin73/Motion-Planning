"""Optional torque-controlled execution, separate from geometric visualization."""
from pathlib import Path
import numpy as np
from .backends import simulator
from .mpd.spline import Spline
from .io import save


def simulate(result,backend='pybullet',out='outputs/simulation'):
    if not result.success:raise ValueError('Refusing dynamics execution of a failed plan')
    folder=Path(out).expanduser().resolve()
    if folder.exists() and any(folder.iterdir()):raise FileExistsError(folder)
    folder.mkdir(parents=True,exist_ok=True)
    cfg=result.config;dt=cfg['simulation']['dt'];duration=cfg['multi']['duration']
    steps=int(round(duration/dt))
    if abs(steps*dt-duration)>1e-9:raise ValueError('duration must be an integer multiple of simulation dt')
    time=np.arange(steps+1)*dt;spline=Spline(result.controls.shape[1],cfg['trajectory']['degree'],duration)
    refs=spline.evaluate(result.controls,time/duration);qr,vr,ar=[x.swapaxes(0,1) for x in refs]
    kp,kd,limits=[np.asarray(cfg['simulation'][k]) for k in ('kp','kd','torque_limits')]
    qs=[];vs=[];tcp=[];torques=[];saturation=0
    with simulator(backend,cfg) as world:
        world.reset(qr[0])
        for k in range(len(time)):
            q,v=world.state();qs.append(q);vs.append(v);tcp.append(world.fk()[0])
            if k==steps:break
            command=world.inverse_dynamics(q,v,ar[k]+kp*(qr[k]-q)+kd*(vr[k]-v))
            if not np.isfinite(command).all():raise RuntimeError('Non-finite dynamics command')
            saturation+=int(np.any(np.abs(command)>limits));tau=np.clip(command,-limits,limits)
            torques.append(tau);world.step(tau)
    qs=np.asarray(qs)
    np.savez_compressed(folder/'execution.npz',time=time,q=qs,dq=np.asarray(vs),tcp=np.asarray(tcp),torque=np.asarray(torques),q_ref=qr)
    save(folder/'report.json',dict(backend=backend,steps=steps,physics_integrated=True,saturation_steps=saturation,
         maximum_joint_tracking_error_rad=float(np.max(np.abs(qs-qr))),
         terminal_joint_error_rad=np.max(np.abs(qs[-1]-qr[-1]),axis=1).tolist(),
         note='Engine-specific tracking experiment. This report does not assert cross-engine collision or real-hardware equivalence.'))
    return folder
