"""Identical callable PNG/GIF export for both real simulator backends."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from .backends import simulator
from .io import save

COLORS=['#0072B2','#D55E00','#009E73','#8055A5','#CC79A7','#56B4E9','#666666','#A68514']


def visualize(result,backend='pybullet',out='outputs/visualization',frames=51,width=1050):
    if frames<2 or frames>501 or not 350<=width<=2100 or width%35:
        raise ValueError('frames: 2..501; width: multiple of 35 in 350..2100')
    folder=Path(out).expanduser().resolve()
    if folder.exists() and any(folder.iterdir()):raise FileExistsError(folder)
    folder.mkdir(parents=True,exist_ok=True)
    ids=np.unique(np.linspace(0,len(result.q)-1,min(frames,len(result.q)),dtype=int))
    height=width*27//35;images=[]
    def compose(rgb,w):
        fig=plt.figure(figsize=(3.5,2.7),dpi=w/3.5);ax=fig.add_axes([0,0,1,1])
        ax.imshow(rgb);ax.axis('off')
        handles=[Line2D([],[],color=COLORS[i],lw=1.2,label=f'Arm {i+1}') for i in range(result.q.shape[1])]
        ax.legend(handles=handles,loc='upper left',ncol=min(4,len(handles)),fontsize=7,
                  framealpha=.95,fancybox=False,borderpad=.3,columnspacing=.7,handlelength=1.2)
        return fig
    with simulator(backend,result.config) as world:
        world.configure_view(result)
        fig=compose(world.render(result.q[len(result.q)//2],2100,1620),2100)
        fig.savefig(folder/'scene.png',dpi=600);plt.close(fig)
        for count,index in enumerate(ids):
            fig=compose(world.render(result.q[index],width,height),width)
            fig.canvas.draw()
            images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[...,:3].copy()).quantize(colors=256))
            plt.close(fig)
            if count%10==0:print(f'{backend} render {count+1}/{len(ids)}',flush=True)
        if backend=='mujoco':(folder/'scene.xml').write_text(world.xml)
    durations=np.maximum(10,np.round(np.diff(result.time[ids])*100).astype(int)*10).tolist()
    durations.append(durations[-1])
    images[0].save(folder/'trajectory.gif',save_all=True,append_images=images[1:],duration=durations,loop=0,optimize=False)
    for image in images:image.close()
    save(folder/'manifest.json',dict(backend=backend,mode='trajectory_state_replay',physics_integrated=False,
        planner_success=bool(result.success),state_indices=ids.tolist(),png_pixels=[2100,1620],gif_pixels=[width,height],
        note='Rendered by the named engine. TCP curves are display-only segments; planned motion uses analytic joint splines.'))
    return folder
