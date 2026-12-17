"""MJCF generated from the SAME bundled Panda URDF, not an unrelated Panda model.

The 7 arm joints remain movable; both gripper fingers are fixed at 0.04 m.
Original link transforms, mesh scales, masses and inertia tensors are retained.
"""
from pathlib import Path
import xml.etree.ElementTree as ET
import json
import numpy as np
from scipy.spatial.transform import Rotation
from ..paths import resource_root
from ..simulation import scene_for_config
from ..payload_assets import payload_specs
from ..mpd.robot import Q_MIN,Q_MAX


def text(v):
    return ' '.join(f'{float(x):.17g}' for x in np.asarray(v).ravel())


def quaternion(rotation):
    q=rotation.as_quat()
    return np.r_[q[3],q[:3]]


def origin(node):
    o=node.find('origin')
    xyz=np.fromstring(o.get('xyz','0 0 0'),sep=' ') if o is not None else np.zeros(3)
    rpy=np.fromstring(o.get('rpy','0 0 0'),sep=' ') if o is not None else np.zeros(3)
    return xyz,Rotation.from_euler('xyz',rpy)


def build_xml(cfg):
    root=ET.Element('mujoco',model='bundled_panda_multiarm')
    ET.SubElement(root,'compiler',angle='radian',inertiafromgeom='false',fusestatic='false')
    ET.SubElement(root,'option',timestep=str(cfg['simulation']['dt']),gravity=f"0 0 {-cfg['simulation']['gravity']}",
                  iterations=str(cfg['simulation']['solver_iterations']),integrator='implicitfast')
    visual=ET.SubElement(root,'visual')
    ET.SubElement(visual,'global',offwidth='2100',offheight='1620')
    ET.SubElement(visual,'headlight',ambient='.25 .25 .25',diffuse='.35 .35 .35',specular='.05 .05 .05')
    asset=ET.SubElement(root,'asset');world=ET.SubElement(root,'worldbody');contact=ET.SubElement(root,'contact')
    ET.SubElement(asset,'texture',type='skybox',builtin='flat',rgb1='1 1 1',rgb2='1 1 1',width='128',height='128')
    ET.SubElement(world,'light',pos='0 -3 5',dir='0 0 -1',directional='true',castshadow='false',diffuse='.35 .35 .35')
    source=resource_root()/'robots/panda';urdf=ET.parse(source/'panda.urdf').getroot()
    visual_parts=json.loads((source/'mujoco_visual_materials.json').read_text())
    links={link.get('name'):link for link in urdf.findall('link')}
    children={};parents={}
    for joint in urdf.findall('joint'):
        parent=joint.find('parent').get('link');child=joint.find('child').get('link')
        children.setdefault(parent,[]).append(joint);parents[child]=parent
    mesh_names={};specs=payload_specs(cfg)
    materials={}
    for mat in urdf.iter('material'):
        color=mat.find('color')
        if color is not None:materials[mat.get('name')]=color.get('rgba')
    colors=['0 .45 .7 1','.835 .369 0 1','0 .62 .45 1','.5 .33 .65 1','.8 .47 .65 1','.34 .71 .91 1','.4 .4 .4 1','.65 .52 .08 1']

    def add_link(body,name,prefix,arm):
        link=links[name]
        inertia=link.find('inertial')
        if inertia is not None:
            pos,rot=origin(inertia);mass=float(inertia.find('mass').get('value'))
            node=inertia.find('inertia');v={k:float(node.get(k,'0')) for k in ('ixx','iyy','izz','ixy','ixz','iyz')}
            tensor=np.array([[v['ixx'],v['ixy'],v['ixz']],[v['ixy'],v['iyy'],v['iyz']],[v['ixz'],v['iyz'],v['izz']]])
            tensor=rot.as_matrix()@tensor@rot.as_matrix().T
            if mass>0:
                ET.SubElement(body,'inertial',pos=text(pos),mass=str(mass),
                    fullinertia=text([tensor[0,0],tensor[1,1],tensor[2,2],tensor[0,1],tensor[0,2],tensor[1,2]]))
        for kind in ('visual','collision'):
            for index,item in enumerate(link.findall(kind)):
                pos,rot=origin(item);geo=item.find('geometry');shape=list(geo)[0]
                attributes=dict(name=f'{prefix}{name}_{kind}_{index}',pos=text(pos),quat=text(quaternion(rot)),
                    contype='0' if kind=='visual' else '1',conaffinity='0' if kind=='visual' else '1',
                    group='0' if kind=='visual' else '3',density='0')
                if shape.tag=='mesh':
                    path=source/shape.get('filename').replace('package://','')
                    scale=shape.get('scale','1 1 1');key=(str(path),scale)
                    split_parts=visual_parts.get(str(path.relative_to(source)),{}).get('parts') if kind=='visual' else None
                    if not split_parts and key not in mesh_names:
                        mesh_names[key]=f'mesh_{len(mesh_names)}'
                        ET.SubElement(asset,'mesh',name=mesh_names[key],file=str(path),scale=scale)
                    attributes.update(type='mesh',mesh=mesh_names.get(key,''))
                elif shape.tag=='box':attributes.update(type='box',size=text(np.fromstring(shape.get('size'),sep=' ')/2))
                elif shape.tag=='sphere':attributes.update(type='sphere',size=shape.get('radius'))
                elif shape.tag=='cylinder':attributes.update(type='cylinder',size=f"{shape.get('radius')} {float(shape.get('length'))/2}")
                else:raise ValueError(f'Unsupported URDF geometry {shape.tag}')
                material=item.find('material');rgba=materials.get(material.get('name'),'0.9 0.9 0.9 1') if material is not None else '0.9 0.9 0.9 1'
                attributes['rgba']=colors[arm] if name=='panda_hand' else rgba
                if kind=='visual' and shape.tag=='mesh':
                    parts=visual_parts.get(str(path.relative_to(source)),{}).get('parts')
                    if parts:
                        for part_index,part in enumerate(parts):
                            part_path=source/part['file'];key=(str(part_path),scale)
                            if key not in mesh_names:
                                mesh_names[key]=f'mesh_{len(mesh_names)}'
                                ET.SubElement(asset,'mesh',name=mesh_names[key],file=str(part_path),scale=scale)
                            attr=dict(attributes,name=attributes['name']+f'_{part_index}',mesh=mesh_names[key],
                                      rgba=colors[arm] if name=='panda_hand' else text(part['rgba']))
                            ET.SubElement(body,'geom',**attr)
                        continue
                ET.SubElement(body,'geom',**attributes)
        if name=='panda_grasptarget':
            ET.SubElement(body,'site',name=f'{prefix}tcp',size='.004',rgba='0 0 0 0')
            spec=specs[arm]
            if spec['enabled']:
                payload=ET.SubElement(body,'body',name=f'{prefix}transport_payload',pos=text(spec['tcp_offset_m']))
                ET.SubElement(payload,'inertial',pos='0 0 0',mass=str(spec['mass_kg']),diaginertia=text(spec['principal_inertia_kg_m2']))
                ET.SubElement(payload,'geom',name=f'{prefix}payload',type='box',size=text(np.asarray(spec['size_m'])/2),rgba=colors[arm])
        for joint in children.get(name,[]):
            pos,rot=origin(joint);child=joint.find('child').get('link');kind=joint.get('type')
            if kind=='prismatic':
                pos=pos+rot.apply(np.fromstring(joint.find('axis').get('xyz'),sep=' ')*.04)
            node=ET.SubElement(body,'body',name=prefix+child,pos=text(pos),quat=text(quaternion(rot)))
            if kind=='revolute':
                index=int(joint.get('name')[-1])-1
                ET.SubElement(node,'joint',name=prefix+joint.get('name'),type='hinge',axis=joint.find('axis').get('xyz'),
                    range=text([Q_MIN[index],Q_MAX[index]]),limited='true',damping='0',armature='0')
            elif kind not in ('fixed','prismatic'):
                raise ValueError(kind)
            add_link(node,child,prefix,arm)

    def ancestors(name):
        result={name:0}
        while name in parents:
            parent=parents[name];result[parent]=result[name]+1;name=parent
        return result
    ancestry={name:ancestors(name) for name in links}
    for i,T in enumerate(np.asarray(cfg['multi']['base_transforms'])):
        prefix=f'arm{i+1}_'
        body=ET.SubElement(world,'body',name=prefix+'panda_link0',pos=text(T[:3,3]),quat=text(quaternion(Rotation.from_matrix(T[:3,:3]))))
        add_link(body,'panda_link0',prefix,i)
        names=list(links)
        for a,name in enumerate(names):
            for other in names[a+1:]:
                distance=min(ancestry[name][k]+ancestry[other][k] for k in ancestry[name].keys()&ancestry[other].keys())
                if distance<=2:
                    ET.SubElement(contact,'exclude',body1=prefix+name,body2=prefix+other)
        if specs[i]['enabled']:
            for name in ('panda_hand','panda_leftfinger','panda_rightfinger','panda_link8','panda_grasptarget'):
                ET.SubElement(contact,'exclude',body1=prefix+name,body2=prefix+'transport_payload')
        ET.SubElement(contact,'exclude',body1=prefix+'panda_link0',body2='table_body')
    for i,obj in enumerate(scene_for_config(cfg)):
        name='table_body' if obj.get('role')=='mounting_table' else f'obstacle_body_{i}'
        node=ET.SubElement(world,'body',name=name,pos=text(obj['center']))
        rgba='.82 .27 .22 1' if obj.get('extra') else '.53 .57 .61 1'
        if obj.get('role')=='floor':rgba='.96 .96 .96 1'
        kwargs=dict(type=obj['kind'],rgba=rgba)
        kwargs['size']=str(obj['radius']) if obj['kind']=='sphere' else text(np.asarray(obj['size'])/2)
        ET.SubElement(node,'geom',name=f'environment_{i}',**kwargs)
    return ET.tostring(root,encoding='unicode')


class MuJoCoSimulator:
    def __init__(self,cfg):
        try:
            import mujoco
        except ImportError as error:
            raise ImportError('Install the MuJoCo extra: pip install -e ".[mujoco]"') from error
        self.mj=mujoco;self.cfg=cfg;self.n_arms=len(cfg['multi']['base_transforms'])
        self.xml=build_xml(cfg)
        self.model=mujoco.MjModel.from_xml_string(self.xml);self.data=mujoco.MjData(self.model)
        self.joints=np.array([[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,f'arm{i+1}_panda_joint{j+1}') for j in range(7)] for i in range(self.n_arms)])
        self.address=self.model.jnt_qposadr[self.joints];self.dofs=self.model.jnt_dofadr[self.joints]
        self.sites=[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_SITE,f'arm{i+1}_tcp') for i in range(self.n_arms)]
        self.renderer=None;self.paths=None
        self.camera=mujoco.MjvCamera();self.camera.lookat[:]=[0,0,.4]
        self.camera.distance=2.8 if self.n_arms>1 else 1.8
        self.camera.azimuth=125;self.camera.elevation=-27

    def reset(self,q,dq=None):
        q=np.asarray(q,float)
        if q.shape!=(self.n_arms,7) or not np.isfinite(q).all():
            raise ValueError('q must be finite [N,7]')
        self.data.qpos[self.address]=q
        self.data.qvel[self.dofs]=0 if dq is None else dq
        self.mj.mj_forward(self.model,self.data)

    def fk(self):
        return self.data.site_xpos[self.sites].copy(),self.data.site_xmat[self.sites].reshape(-1,3,3).copy()

    def state(self):
        return self.data.qpos[self.address].copy(),self.data.qvel[self.dofs].copy()

    def inverse_dynamics(self,q,dq,ddq):
        # Evaluate on separate data so torque computation never resets execution.
        scratch=self.mj.MjData(self.model);scratch.qpos[self.address]=q;scratch.qvel[self.dofs]=dq
        scratch.qacc[self.dofs]=ddq;self.mj.mj_inverse(self.model,scratch)
        return scratch.qfrc_inverse[self.dofs].copy()

    def step(self,tau):
        self.data.qfrc_applied[self.dofs]=tau
        self.mj.mj_step(self.model,self.data)
        self.mj.mj_forward(self.model,self.data)

    def configure_view(self,result):
        self.paths=result.tcp
        points=np.r_[np.asarray(result.config['multi']['base_transforms'])[:,:3,3],result.tcp.reshape(-1,3)]
        self.camera.lookat[:]=(points.min(0)+points.max(0))/2+[0,0,.1]
        self.camera.distance=max(1.5,float(np.max(np.ptp(points,axis=0)))*1.45)

    def render(self,q,width=1050,height=810):
        self.reset(q)
        if self.renderer is None or self.renderer.width!=width or self.renderer.height!=height:
            if self.renderer is not None:self.renderer.close()
            self.renderer=self.mj.Renderer(self.model,height=height,width=width,max_geom=10000)
        option=self.mj.MjvOption();option.geomgroup[3]=0
        self.renderer.update_scene(self.data,camera=self.camera,scene_option=option)
        if self.paths is not None:
            from ..visualization import COLORS
            for arm in range(self.n_arms):
                color=np.array([int(COLORS[arm][k:k+2],16)/255 for k in (1,3,5)]+[1.])
                for a,b in zip(self.paths[:-1,arm],self.paths[1:,arm]):
                    if np.linalg.norm(b-a)<1e-10:continue
                    scene=self.renderer.scene
                    if scene.ngeom>=scene.maxgeom:raise ValueError('Too many trajectory segments for viewer')
                    geom=scene.geoms[scene.ngeom]
                    self.mj.mjv_initGeom(geom,self.mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),color)
                    self.mj.mjv_connector(geom,self.mj.mjtGeom.mjGEOM_CAPSULE,.002,a,b)
                    scene.ngeom+=1
        return self.renderer.render().copy()

    def show(self,result):
        """Interactive playback; macOS requires launching this script with mjpython."""
        import time
        import mujoco.viewer
        self.reset(result.q[0]);self.configure_view(result)
        with mujoco.viewer.launch_passive(self.model,self.data) as viewer:
            for i,row in enumerate(result.q):
                if not viewer.is_running():break
                began=time.perf_counter();self.reset(row);viewer.sync()
                if i+1<len(result.time):
                    time.sleep(max(0,float(result.time[i+1]-result.time[i])-(time.perf_counter()-began)))

    def close(self):
        if self.renderer is not None:self.renderer.close();self.renderer=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
