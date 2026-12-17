from __future__ import annotations
import numpy as np
import pybullet as p
from scipy.spatial.transform import Rotation
from .robot import URDF, Q_MIN, Q_MAX, scene_geometry

class World:
    def __init__(self, cfg, scene, extra=False, gui=False):
        self.cfg, self.scene = cfg, scene
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        self.closed = False
        sim = cfg["simulation"]
        p.setGravity(0,0,-sim["gravity"],physicsClientId=self.client)
        p.setTimeStep(sim["dt"],physicsClientId=self.client)
        p.setPhysicsEngineParameter(numSolverIterations=sim["solver_iterations"], deterministicOverlappingPairs=1,physicsClientId=self.client)
        self.robot = p.loadURDF(str(URDF),useFixedBase=True,
                               flags=p.URDF_USE_INERTIA_FROM_FILE | p.URDF_USE_SELF_COLLISION | p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT,
                               physicsClientId=self.client)
        self.links = {"panda_link0":-1}
        self.parents = {-1:None}
        for j in range(p.getNumJoints(self.robot,physicsClientId=self.client)):
            info = p.getJointInfo(self.robot,j,physicsClientId=self.client)
            self.links[info[12].decode()] = j
            self.parents[j] = info[16]
            p.changeDynamics(self.robot,j,linearDamping=0,angularDamping=0,physicsClientId=self.client)
        p.setJointMotorControlArray(self.robot,list(range(7)),p.VELOCITY_CONTROL,forces=[0]*7,physicsClientId=self.client)
        self.geometry = scene_geometry(scene,extra)
        self.obstacles = []
        for obj in self.geometry:
            args = dict(radius=obj["radius"]) if obj["kind"]=="sphere" else dict(halfExtents=(np.asarray(obj["size"])/2).tolist())
            kind = p.GEOM_SPHERE if obj["kind"]=="sphere" else p.GEOM_BOX
            col = p.createCollisionShape(kind,physicsClientId=self.client,**args)
            color = [.85,.25,.15,1] if obj["extra"] else [.55,.62,.70,.7]
            vis = p.createVisualShape(kind,rgbaColor=color,physicsClientId=self.client,**args)
            self.obstacles.append(p.createMultiBody(baseMass=0,baseCollisionShapeIndex=col,baseVisualShapeIndex=vis,
                                                    basePosition=obj["center"],physicsClientId=self.client))
        # The fixed base is bolted to the warehouse table (z=0). Its mesh has
        # ~1 mm collision margin below the mount. This one assembly contact is
        # not an arm-obstacle collision; all moving links remain checked.
        self.mounting_object=self.obstacles[0] if scene=="warehouse" else None
        if self.mounting_object is not None:
            p.setCollisionFilterPair(self.robot,self.mounting_object,-1,-1,0,physicsClientId=self.client)
        # Ignore only mechanically neighbouring links (graph distance <= 2).
        # Unlike the guidance proxy, validation covers all other native meshes.
        def ancestors(j):
            result = {j:0}
            while self.parents[j] is not None:
                result[self.parents[j]] = result[j]+1
                j = self.parents[j]
            return result
        ancestry = {j:ancestors(j) for j in self.parents}
        links = list(self.parents)
        self.self_pairs = []
        for i,a in enumerate(links):
            for b in links[i+1:]:
                distance = min(ancestry[a][k]+ancestry[b][k] for k in ancestry[a].keys() & ancestry[b].keys())
                if distance > 2:
                    self.self_pairs.append((a,b))
                else:
                    p.setCollisionFilterPair(self.robot,self.robot,a,b,0,physicsClientId=self.client)

    def reset(self,q,dq=None):
        dq = np.zeros(7) if dq is None else dq
        for i in range(7):
            p.resetJointState(self.robot,i,float(q[i]),float(dq[i]),physicsClientId=self.client)
        for i in [9,10]:
            p.resetJointState(self.robot,i,.04,physicsClientId=self.client)
        p.setJointMotorControlArray(self.robot,[9,10],p.POSITION_CONTROL,targetPositions=[.04,.04],forces=[20,20],physicsClientId=self.client)

    def state(self):
        states = p.getJointStates(self.robot,list(range(7)),physicsClientId=self.client)
        return np.array([x[0] for x in states]), np.array([x[1] for x in states])

    def fk(self,q=None,link="panda_grasptarget"):
        if q is not None:
            self.reset(q)
        state = p.getLinkState(self.robot,self.links[link],computeForwardKinematics=True,physicsClientId=self.client)
        return np.array(state[4]), Rotation.from_quat(state[5]).as_matrix()

    def clearance(self,q=None,distance=.25):
        if q is not None:
            self.reset(q)
        values = [distance]
        for obj in self.obstacles:
            values.extend(x[8] for x in p.getClosestPoints(self.robot,obj,distance,physicsClientId=self.client)
                          if not (obj==self.mounting_object and x[3]==-1))
        for a,b in self.self_pairs:
            values.extend(x[8] for x in p.getClosestPoints(self.robot,self.robot,distance,linkIndexA=a,linkIndexB=b,physicsClientId=self.client))
        return float(min(values))

    def valid(self,q,margin=0):
        return bool(np.all(q>=Q_MIN) and np.all(q<=Q_MAX) and self.clearance(q, max(.0001,margin))>=margin)

    def inverse_dynamics(self,q,dq,ddq):
        return np.asarray(p.calculateInverseDynamics(self.robot,np.r_[q,.04,.04].tolist(),
            np.r_[dq,0,0].tolist(),np.r_[ddq,0,0].tolist(),physicsClientId=self.client))[:7]

    def torque_step(self,tau):
        p.setJointMotorControlArray(self.robot,list(range(7)),p.TORQUE_CONTROL,forces=tau.tolist(),physicsClientId=self.client)
        p.stepSimulation(physicsClientId=self.client)

    def render(self,width=1400,height=1000):
        view=p.computeViewMatrixFromYawPitchRoll([.1,0,.35],2.7,48,-25,0,2)
        proj=p.computeProjectionMatrixFOV(45,width/height,.05,10)
        return np.asarray(p.getCameraImage(width,height,view,proj,renderer=p.ER_TINY_RENDERER,
                          physicsClientId=self.client)[2]).reshape(height,width,4)

    def close(self):
        if not self.closed:
            p.disconnect(self.client)
            self.closed=True

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()
