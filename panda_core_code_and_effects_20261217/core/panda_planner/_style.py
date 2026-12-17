"""One-axis IEEE-size plots and unobtrusive native-scene endpoint symbols."""
from pathlib import Path
import json
import os
import subprocess
import numpy as np
import pybullet as p
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
from ._labels import numeric_label, install as install_numeric_arm_labels
# Public rendering supplies numerical labels explicitly; do not monkey-patch
# Matplotlib Text process-wide when this library is imported by another project.

SIZE=(3.5,2.7);DPI=600
FIGURE_DIR=os.environ.get('MPD_FIGURE_DIR','figures')
MOVIE_SIZE=(1400,1080);MOVIE_DPI=400
BLUE='#0072B2';ORANGE='#D55E00';GRAY='#7B8188';GREEN='#009E73';PURPLE='#8055A5'
COLORS=[BLUE,ORANGE,GREEN,PURPLE,'#CC79A7','#56B4E9','#666666','#A68514']
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman', 'DejaVu Serif'],'font.size':9,
    'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
    'axes.linewidth':.6,'lines.linewidth':1.0,'lines.markersize':3.0,'mathtext.fontset':'stix',
    'grid.alpha':.20,'grid.linewidth':.4,'figure.facecolor':'white','savefig.facecolor':'white',
    'svg.fonttype':'none','legend.framealpha':.94,'legend.edgecolor':'.4','legend.fancybox':False})


def read(path):return json.loads(Path(path).read_text())
def load(path):
    with np.load(path) as f:return {k:f[k].copy() for k in f.files}
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


class Export:
    def __init__(self,folder,preserve=False):
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.records=read(self.folder/'manifest.json') if preserve and (self.folder/'manifest.json').exists() else []
    def save(self,fig,name,source=None):
        assert len(fig.axes)==1,'A publication PNG must contain exactly one axes.'
        assert fig._suptitle is None and not fig.axes[0].get_title()
        fig.set_size_inches(*SIZE);path=self.folder/(name+'.png')
        fit_canvas(fig)
        place_inset_legend(fig)
        if fig.axes[0].name=='3d' and not getattr(fig.axes[0],'_eight_arm_legend',False) and getattr(fig.axes[0],'_legend_data_intersections',0)>0:
            ax=fig.axes[0];best=(ax._legend_data_intersections,ax.elev,ax.azim)
            handles=getattr(ax.get_legend(),'legend_handles',None)
            if handles is None:handles=ax.get_legend().legendHandles
            for elev,azim in [(27,43),(27,135),(27,-45),(27,-135),(32,70),(22,110),(35,180),(25,0)]:
                ax.view_init(elev,azim);legend(fig,ax,handles=handles,ncol=2,compact=True)
                fit_canvas(fig);place_inset_legend(fig)
                score=getattr(ax,'_legend_data_intersections',0)
                if score<best[0]:best=(score,elev,azim)
                if score==0:break
            if score!=0:
                ax.view_init(best[1],best[2]);fit_canvas(fig);place_inset_legend(fig)
            if getattr(ax,'_legend_data_intersections',0)>0:
                lo,hi=ax.get_zlim();ax.set_zlim(lo,hi+.45*(hi-lo))
                legend(fig,ax,handles=handles,ncol=2,compact=True)
                fit_canvas(fig);place_inset_legend(fig)
        ax=fig.axes[0];native=bool(ax.images)
        fig.canvas.draw();renderer=fig.canvas.get_renderer();leg=ax.get_legend()
        inside=True;legend_box=None
        if leg is not None:
            lb=leg.get_window_extent(renderer);ab=ax.get_window_extent(renderer)
            inside=bool(lb.x0>=ab.x0-1 and lb.y0>=ab.y0-1 and lb.x1<=ab.x1+1 and lb.y1<=ab.y1+1)
            legend_box=[float((lb.x0-ab.x0)/ab.width),float((lb.y0-ab.y0)/ab.height),
                        float(lb.width/ab.width),float(lb.height/ab.height)]
            assert inside,(name,lb.bounds,ab.bounds)
        svg=None
        fig.savefig(path,dpi=DPI,facecolor='white')
        self.records=[r for r in self.records if r['file']!=path.name]
        self.records.append(dict(file=path.name,size_inches=SIZE,pixels=[2100,1620],dpi=DPI,
            axes=1,titles=False,in_scene_text_boxes=False,source=source,style='compact_inset_legend_v1.4',
            legend_inside=inside,has_legend=leg is not None,vector_file=svg,
            axes_bounds=list(ax.get_position().bounds),legend_bounds_axes=legend_box,
            legend_data_intersections=getattr(ax,'_legend_data_intersections',None),
            legend_font_pt=float(leg.get_texts()[0].get_fontsize()) if leg is not None else None,axis_label_font_pt=9,tick_font_pt=8))
        plt.close(fig)
    def finish(self):write(self.folder/'manifest.json',self.records)


def axes(xlabel='',ylabel='',three=False):
    fig=plt.figure(figsize=SIZE)
    if three:
        ax=fig.add_axes([.11,.17,.86,.80],projection='3d')
        ax.dist=9.5
        ax.set(xlabel='x (m)',ylabel='y (m)',zlabel='z (m)');ax.view_init(27,43)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.labelpad=1;axis.pane.set_facecolor((1,1,1,0));axis.pane.set_edgecolor((.8,.8,.8,.2))
            axis._axinfo['grid'].update(color=(.6,.6,.6,.2),linewidth=.3)
            axis.set_major_locator(plt.MaxNLocator(2))
        ax.tick_params(pad=0,labelsize=8)
    else:
        ax=fig.add_axes([.18,.18,.795,.79]);ax.set(xlabel=xlabel,ylabel=ylabel);ax.grid();ax.set_axisbelow(True)
        ax.tick_params(direction='in',top=True,right=True,length=3,width=.6)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5));ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    return fig,ax


def legend(fig,ax=None,handles=None,ncol=3,loc=None,compact=False):
    if ax is None:ax=fig.axes[0]
    if handles is None:handles=ax.get_legend_handles_labels()[0]
    if handles:
        if loc is None:loc='upper left' if ax.name=='3d' or ax.images else 'best'
        item=ax.legend(handles=handles,loc=loc,ncol=min(ncol,len(handles)),
                       frameon=True,handlelength=.8 if compact else 1.55,columnspacing=.65,
                       handletextpad=.25 if compact else .4,
                       borderpad=.24 if compact else .32,labelspacing=.25,borderaxespad=.45)
        item.get_frame().set_linewidth(.5)
        item.set_zorder(10000)


def fit_canvas(fig):
    """Keep axis labels/ticks inside a fixed-size canvas, never tight-crop output."""
    ax=fig.axes[0]
    if ax.images:return
    for _ in range(4):
        fig.canvas.draw();renderer=fig.canvas.get_renderer()
        box=ax.get_tightbbox(renderer).transformed(fig.transFigure.inverted())
        left=max(.015-box.x0,0);right=max(box.x1-.99,0)
        bottom=max(.015-box.y0,0);top=max(box.y1-.99,0)
        if max(left,right,bottom,top)<.002:break
        p=ax.get_position();ax.set_position([p.x0+left,p.y0+bottom,p.width-left-right,p.height-bottom-top])


def place_inset_legend(fig):
    """Search interior whitespace before allocating an in-axis legend strip."""
    ax=fig.axes[0];leg=ax.get_legend()
    if leg is None or ax.images:return
    if ax.name=='3d' and len(leg.get_texts())>=10:
        # Eight arm labels plus endpoints need a shallow, compact legend, not
        # the inherited six-arm fallback's ten-row column over the data.
        if not getattr(ax,'_eight_arm_legend',False):
            handles=getattr(leg,'legend_handles',None)
            if handles is None:handles=leg.legendHandles
            ax.set_box_aspect(ax.get_box_aspect(),zoom=.80)
            leg=ax.legend(handles=handles,loc='upper left',ncol=4,fontsize=6.5,
                handlelength=.85,handletextpad=.25,columnspacing=.45,
                borderpad=.25,labelspacing=.22,borderaxespad=.25,framealpha=.95)
            leg.get_frame().set_linewidth(.45)
            ax._eight_arm_legend=True
        fig.canvas.draw();renderer=fig.canvas.get_renderer()
        bbox=leg.get_window_extent(renderer)
        ax._legend_data_intersections=sum(line.get_path().transformed(line.get_transform()).intersects_bbox(bbox,filled=False) for line in ax.lines)
        return
    for attempt in range(4):
        fig.canvas.draw();renderer=fig.canvas.get_renderer();ab=ax.get_window_extent(renderer)
        lb=leg.get_window_extent(renderer);w=lb.width/ab.width;h=lb.height/ab.height
        if w > .96:
            handles=getattr(leg,'legend_handles',None)
            if handles is None:handles=leg.legendHandles
            legend(fig,ax,handles=handles,ncol=1,compact=True)
            leg=ax.get_legend()
            fig.canvas.draw();lb=leg.get_window_extent(fig.canvas.get_renderer())
            w=lb.width/ab.width;h=lb.height/ab.height
        paths=[line.get_path().transformed(line.get_transform()) for line in ax.lines if line.get_visible()]
        patches=[p.get_window_extent(renderer) for p in ax.patches if p.get_visible()]
        if ax.name=='3d':
            labels=[text for axis in (ax.xaxis,ax.yaxis,ax.zaxis)
                    for text in [axis.label,*axis.get_ticklabels()]]
            patches.extend(text.get_window_extent(renderer) for text in labels
                           if text.get_visible() and text.get_text())
        points=[]
        for collection in ax.collections:
            offsets=np.asarray(collection.get_offsets())
            if offsets.ndim==2 and offsets.shape[1]==2:
                points.append(collection.get_offset_transform().transform(offsets))
        candidates=[]
        for x in np.linspace(.018,max(.018,1-w-.018),9):
            for y in np.linspace(.018,max(.018,1-h-.018),11):
                box=Bbox.from_bounds(ab.x0+x*ab.width,ab.y0+y*ab.height,lb.width,lb.height)
                pad=box.expanded(1.03,1.10)
                bad=sum(p.intersects_bbox(pad,filled=False) for p in paths)
                bad+=sum(p.overlaps(pad) for p in patches)
                bad+=sum(np.any((p[:,0]>=pad.x0)&(p[:,0]<=pad.x1)&(p[:,1]>=pad.y0)&(p[:,1]<=pad.y1)) for p in points)
                # Prefer a corner among equally clear locations, then the top.
                edge=min(x,1-w-x)+min(y,1-h-y)
                candidates.append((int(bad),float(edge),float(-y),float(x),float(y)))
        best=min(candidates);leg._loc=(best[3],best[4])
        if best[0]==0:break
        if ax.name=='3d':
            # After drawing, Line3D paths and scatter offsets are projected
            # into display coordinates. Search those paths without changing
            # any metric axis limits to make room for a legend.
            if attempt<2:
                handles=getattr(leg,'legend_handles',None)
                if handles is None:handles=leg.legendHandles
                legend(fig,ax,handles=handles,ncol=3 if attempt==0 else 1,compact=True)
                leg=ax.get_legend();continue
            break
        if getattr(ax,'_fixed_limits',False):
            if attempt<2:
                legend(fig,ax,ncol=1,compact=attempt==1);leg=ax.get_legend();continue
            if attempt==2:
                # A fixed vertical zoom can leave no clear rectangle. Add only
                # horizontal display padding; trajectory timestamps stay intact.
                lo,hi=ax.get_xlim();ax.set_xlim(lo,hi+.14*(hi-lo));continue
            break
        if attempt:break
        transform=ax.yaxis.get_transform();lo,hi=transform.transform(np.array(ax.get_ylim()))
        hi=lo+(hi-lo)/max(.5,1-h-.055)
        ax.set_ylim(transform.inverted().transform([lo,hi]))
    ax._legend_data_intersections=best[0]
    fig.canvas.draw()


def series(out,name,x,items,ylabel,xlabel='Time (s)',source=None,yscale=None,reference=None,ncol=3,ylim=None):
    fig,ax=axes(xlabel,ylabel)
    for i,item in enumerate(items):
        y,label,*options=item;color=options[0] if options else COLORS[i%len(COLORS)]
        ls=options[1] if len(options)>1 else '-'
        separate=isinstance(x,(list,tuple)) and len(x)>0 and np.ndim(x[0])>0
        xx=x[i] if separate else x
        ax.plot(xx,y,label=label,color=color,ls=ls,lw=.9,
                zorder=2.1 if label=='Reference' and ls=='--' else 2)
    if reference is not None:ax.axhline(reference,c='black',ls=':',lw=.65,label='Margin')
    if yscale=='log':ax.set_yscale('log');ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10,numticks=4))
    if yscale=='symlog':ax.set_yscale('symlog',linthresh=.001)
    if ylim is not None:ax.set_ylim(*ylim);ax._fixed_limits=True
    legend(fig,ax,ncol=ncol);out.save(fig,name,source)


def draw_geometry(ax,geometry,limits=None):
    for obj in geometry:
        c=np.asarray(obj['center']);color=ORANGE if obj.get('extra') else '#84939F'
        role=obj.get('role','');alpha=.10 if role else .17
        if role=='floor':continue
        if obj['kind']=='sphere':
            u=np.linspace(0,2*np.pi,24);v=np.linspace(0,np.pi,16);r=obj['radius']
            xx=c[0]+r*np.outer(np.cos(u),np.sin(v));yy=c[1]+r*np.outer(np.sin(u),np.sin(v));zz=c[2]+r*np.outer(np.ones_like(u),np.cos(v))
            if limits is not None:
                lo,hi=limits;valid=(xx>=lo[0])&(xx<=hi[0])&(yy>=lo[1])&(yy<=hi[1])&(zz>=lo[2])&(zz<=hi[2])
                xx=np.where(valid,xx,np.nan);yy=np.where(valid,yy,np.nan);zz=np.where(valid,zz,np.nan)
            ax.plot_surface(xx,yy,zz,color=color,alpha=alpha,linewidth=0,shade=False)
        else:
            h=np.asarray(obj['size'])/2
            low,high=c-h,c+h
            if limits is not None:
                low=np.maximum(low,limits[0]);high=np.minimum(high,limits[1])
                if np.any(high<=low):continue
            verts=np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
            faces=[[verts[j] for j in ids] for ids in ((0,1,3,2),(4,5,7,6),(0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5))]
            ax.add_collection3d(Poly3DCollection(faces,facecolors=color,edgecolors=color,alpha=alpha,linewidths=.25))


def spatial(out,name,paths,geometry,source=None,overview=False,bases=None):
    fig,ax=axes(three=True);points=[]
    for xyz,label,color,ls in paths:
        xyz=np.asarray(xyz);points.append(xyz)
        flow=label=='APF-guided Flow'
        ax.plot(*xyz.T,c=color,ls=ls,label=label,lw=.85 if flow else 1.1,
            zorder=2.3 if flow else (2.1 if ls=='--' else 2))
    if overview:
        for obj in geometry:
            if obj.get('role')=='floor':continue
            c=np.asarray(obj['center']);h=np.repeat(obj['radius'],3) if obj['kind']=='sphere' else np.array(obj['size'])/2
            points.append(np.array([c-h,c+h]))
    flat=np.concatenate(points);lo=flat.min(0);hi=flat.max(0);pad=np.maximum((hi-lo)*.07,.025)
    draw_geometry(ax,geometry,limits=(lo-pad,hi+pad))
    ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]);ax.set_ylim(lo[1]-pad[1],hi[1]+pad[1]);ax.set_zlim(lo[2]-pad[2],hi[2]+pad[2])
    spans=hi-lo+2*pad
    # Axes retain numerical metre scales; a minimum display width prevents
    # tick overlap when a trajectory is nearly planar. No data are altered.
    ax.set_box_aspect(np.maximum(spans,.50*spans.max()))
    for xyz,label,color,ls in paths:
        if ls!='-':continue
        ax.scatter(*xyz[0],edgecolors=color,facecolors='none',marker='o',s=13,linewidths=.7,depthshade=False)
        ax.scatter(*xyz[-1],c=color,marker='*',s=14,linewidths=.5,depthshade=False)
    handles=ax.get_legend_handles_labels()[0]
    handles+= [Line2D([],[],c='black',ls='',marker='o',mfc='none',ms=3.2,label='Start'),
               Line2D([],[],c='black',ls='',marker='*',ms=4.2,label='Goal')]
    legend(fig,handles=handles,ncol=1 if any(max(map(len,h.get_label().splitlines()))>16 for h in handles) else (3 if len(paths)>=5 else 2))
    if name.startswith('03_stages'):
        fit_canvas(fig)
        best=(10**9,27,43)
        for elevation,azimuth in [(27,43),(27,-50),(27,130),(27,220),(40,0),(40,90),(17,43),(17,130)]:
            ax.view_init(elevation,azimuth);place_inset_legend(fig)
            score=getattr(ax,'_legend_data_intersections',10**9)
            if score<best[0]:best=(score,elevation,azimuth)
            if score==0:break
        ax.view_init(best[1],best[2])
    out.save(fig,name,source)


def rgb(color):return [int(color[i:i+2],16)/255 for i in (1,3,5)]+[1.]
def tube(world,points,color,radius=.0025):
    if len(points)>181:
        for k in range(0,len(points)-1,180):tube(world,points[k:k+181],color,radius)
        return
    verts=[];indices=[]
    for a,b in zip(points[:-1],points[1:]):
        d=b-a;length=np.linalg.norm(d)
        if length<1e-9:continue
        d=d/length;helper=np.array([0.,0.,1.]) if abs(d[2])<.9 else np.array([1.,0.,0.])
        u=np.cross(d,helper);u/=np.linalg.norm(u);v=np.cross(d,u);angle=np.arange(6)*np.pi/3
        ring=radius*(np.cos(angle)[:,None]*u+np.sin(angle)[:,None]*v);offset=len(verts)
        verts.extend(a+ring);verts.extend(b+ring)
        for j in range(6):k=(j+1)%6;indices.extend([offset+j,offset+k,offset+6+j,offset+k,offset+6+k,offset+6+j])
    if not verts:return
    vis=p.createVisualShape(p.GEOM_MESH,vertices=np.array(verts).tolist(),indices=indices,rgbaColor=rgb(color),physicsClientId=world.client)
    p.createMultiBody(baseMass=0,baseCollisionShapeIndex=-1,baseVisualShapeIndex=vis,physicsClientId=world.client)


def camera(world,states,geometry,overview=True,sample_count=11,framing=.90):
    points=[];robots=world.robots if hasattr(world,'robots') else [world.robot]
    for row in states[::max(1,len(states)//max(1,sample_count-1))]:
        world.reset(row)
        for robot in robots:
            # The close view deliberately frames upper links and the grasp
            # region, rather than requiring every fixed base to fit in frame.
            for link in range(-1 if overview else 3,p.getNumJoints(robot,physicsClientId=world.client)):
                lo,hi=p.getAABB(robot,link,physicsClientId=world.client)
                points.extend([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
    for obj in geometry:
        if obj.get('role')=='floor':continue
        if not overview:continue
        c=np.asarray(obj['center']);h=np.repeat(obj['radius'],3) if obj['kind']=='sphere' else np.array(obj['size'])/2
        points.extend([c+h*[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    points=np.array(points);target=(points.min(0)+points.max(0))/2
    proj=p.computeProjectionMatrixFOV(42,SIZE[0]/SIZE[1],.05,15)
    P=np.array(proj).reshape(4,4,order='F');homo=np.c_[points,np.ones(len(points))];low=.4;high=7.
    for _ in range(30):
        d=(low+high)/2;view=p.computeViewMatrixFromYawPitchRoll(target,d,35,-27,0,2)
        clip=homo@(P@np.array(view).reshape(4,4,order='F')).T
        ndc=clip[:,:2]/clip[:,3:4]
        if np.all(clip[:,3]>0) and np.max(np.ptp(ndc,axis=0))/2<framing:high=d
        else:low=d
    view=p.computeViewMatrixFromYawPitchRoll(target,high,35,-27,0,2)
    clip=homo@(P@np.array(view).reshape(4,4,order='F')).T
    ndc=clip[:,:2]/clip[:,3:4]
    # Recenter projected motion bounds, removing perspective-induced empty
    # margins while keeping one fixed camera for the complete motion.
    center=(ndc.min(0)+ndc.max(0))/2
    P[:2,2]+=center
    return view,P.reshape(-1,order='F').tolist()


def native_canvas(world,view,proj,paths,width=2100,height=1620):
    im=np.array(p.getCameraImage(width,height,view,proj,renderer=p.ER_TINY_RENDERER,
        lightDirection=[-3,-4,8],lightAmbientCoeff=.40,lightDiffuseCoeff=.55,lightSpecularCoeff=.10,
        shadow=0,physicsClientId=world.client)[2],dtype=np.uint8).reshape(height,width,4)
    fig=plt.figure(figsize=SIZE);ax=fig.add_axes([0,0,1,1]);ax.imshow(im[:,:,:3]);ax.set_axis_off()
    P=np.array(proj).reshape(4,4,order='F');V=np.array(view).reshape(4,4,order='F')
    for xyz,label,color in paths:
        # Camera projection of the recorded TCP curve. This is a plot overlay,
        # not a new visual/collision mesh added to the simulated environment.
        clip=np.c_[xyz,np.ones(len(xyz))]@(P@V).T
        ndc=clip[:,:3]/clip[:,3:4]
        ax.plot((ndc[:,0]+1)*width/2,(1-ndc[:,1])*height/2,color=color,lw=.95,alpha=.90)
        for point,marker,ms,mfc in ((xyz[0],'o',3.8,'none'),(xyz[-1],'*',4.2,color)):
            c=P@V@np.r_[point,1];n=c[:3]/c[3]
            ax.plot((n[0]+1)*width/2,(1-n[1])*height/2,marker=marker,ms=ms,mfc=mfc,mec=color,mew=.65,ls='')
    handles=[Line2D([],[],c=c,label=label,lw=1.1) for _,label,c in paths]
    handles += [Line2D([],[],c='black',ls='',marker='o',mfc='none',ms=3.2,label='Start'),
                Line2D([],[],c='black',ls='',marker='*',ms=4.2,label='Goal')]
    if len(paths)>=8:
        leg=ax.legend(handles=handles,ncol=5,loc='upper left',fontsize=6.5,
            handlelength=1.05,handletextpad=.25,columnspacing=.55,borderpad=.25,
            labelspacing=.23,borderaxespad=.45,framealpha=.96)
        leg.get_frame().set_linewidth(.45)
    else:
        legend(fig,ax,handles=handles,ncol=3 if len(paths)>=5 else (2 if len(paths)>=2 else 1),loc='upper left')
    return fig


def native_movie(out,world,states,paths,geometry,source,closeup=False):
    """Fixed robot-motion framing; replay literal saved states, never dynamics."""
    indices=list(range(0,len(states),100));indices+=[indices[-1]]*10
    if closeup:
        # Fit every displayed motion state, without enlarging the frame for
        # the floor, shelves, legs, or other distant static scene objects.
        view,proj=camera(world,states[np.unique(indices)],geometry,False,
                         sample_count=len(np.unique(indices)),framing=.94)
    else:view,proj=camera(world,states,geometry,True)
    stem='execution_closeup' if closeup else 'execution';proc=None
    target=out.folder/(stem+'.mp4')
    for k in indices:
        world.reset(states[k]);fig=native_canvas(world,view,proj,paths,*MOVIE_SIZE);fig.set_dpi(MOVIE_DPI);fig.canvas.draw()
        pix=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy();plt.close(fig)
        if proc is None:proc=subprocess.Popen(['/opt/homebrew/bin/ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
            '-s',f'{pix.shape[1]}x{pix.shape[0]}','-r','10','-i','-','-an','-threads','1','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',str(target)],stdin=subprocess.PIPE)
        proc.stdin.write(pix.tobytes())
    proc.stdin.close();assert proc.wait()==0
    subprocess.run(['/opt/homebrew/bin/ffmpeg','-v','error','-y','-i',str(target),'-filter_complex_threads','1','-filter_complex',
                    'split[a][b];[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=3',
                    '-loop','0',str(out.folder/(stem+'.gif'))],check=True)
    manifest='animation_closeup_manifest.json' if closeup else 'animation_manifest.json'
    write(out.folder/manifest,dict(frames=len(indices),fps=10,recorded_state_indices=indices,
          interpolation=False,scene_text_boxes=False,camera_mode='robot_motion_closeup' if closeup else 'scene_overview',
          camera_fixed=True,view_matrix=view,projection_matrix=proj,source=source,
          dimensions=list(MOVIE_SIZE),motion_time_s=10.,end_hold_s=1.1,
          style='compact_inset_legend_v1.4',legend_inside=True,legend_location='upper left'))


def native_exports(out,world,states,paths,geometry,source,chosen=None,movie=False):
    chosen=len(states)//2 if chosen is None else chosen
    for overview,name in ((True,'native_scene'),(False,'native_workspace')):
        view,proj=camera(world,states,geometry,overview);world.reset(states[chosen])
        out.save(native_canvas(world,view,proj,paths),'01_'+name,source)
    if movie:
        native_movie(out,world,states,paths,geometry,source,closeup=False)
        native_movie(out,world,states,paths,geometry,source,closeup=True)
