import numpy as np
import pybullet as p
from ..simulation import MultiWorld


class BulletSimulator(MultiWorld):
    def configure_view(self, result):
        from .._style import camera, tube
        from ..visualization import COLORS
        self.view,self.projection=camera(self,result.q,self.geometry,overview=False,framing=.92)
        for i in range(self.n_arms):
            tube(self,result.tcp[:,i],COLORS[i],radius=.002)

    def render(self, q, width=1050, height=810):
        self.reset(q)
        if not hasattr(self,'view'):
            from .._style import camera
            self.view,self.projection=camera(self,np.asarray(q)[None],self.geometry,overview=False)
        rgba=p.getCameraImage(width,height,self.view,self.projection,renderer=p.ER_TINY_RENDERER,
            lightDirection=[-3,-4,8],lightAmbientCoeff=.4,lightDiffuseCoeff=.55,shadow=0,
            physicsClientId=self.client)[2]
        return np.asarray(rgba,dtype=np.uint8).reshape(height,width,4)[...,:3]
