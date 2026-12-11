"""Data-grounded figures for the longer academic talk; originals are preserved."""
from pathlib import Path
import json,os
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/robot-talk-mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.patches import Circle,Rectangle
from matplotlib.collections import LineCollection,PatchCollection
import cairosvg
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[2];OUT=ROOT/'assets/figures'
for font in (ROOT/'assets/fonts').glob('*.ttf'):font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family':'Open Sans','font.size':14,'axes.labelsize':14,'axes.titlesize':16,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b5c5ce','text.color':'#173c50','axes.labelcolor':'#173c50','xtick.color':'#536b79','ytick.color':'#536b79','svg.fonttype':'none','pdf.fonttype':42})
BLUE='#236b91';TEAL='#22877c';AMBER='#c08331';RED='#c74953';GRAY='#869eac'
manifest=[]
def save(fig,name,source):
 for a in fig.findobj():
  if hasattr(a,'set_clip_on'):a.set_clip_on(False)
 fig.savefig(OUT/f'{name}.editable.svg',facecolor='white')
 fig.savefig(OUT/f'{name}.png',dpi=160,facecolor='white')
 with plt.rc_context({'svg.fonttype':'path'}):fig.savefig(OUT/f'{name}.svg',facecolor='white')
 cairosvg.svg2pdf(url=str(OUT/f'{name}.svg'),write_to=str(OUT/f'{name}.pdf'))
 plt.close(fig);manifest.append(dict(figure=name,source=source,editable=f'{name}.editable.svg'))
# Equation (7), as implemented, with R=3 m.
d=np.linspace(0,4,401);R=3.;sigma=R**4/np.log(2);smooth=np.expm1(np.maximum(R*R-d*d,0)**2/sigma)
fig,ax=plt.subplots(figsize=(13.8,4.6),layout='constrained');ax.plot(d,(d<=R).astype(float),color=GRAY,lw=3,label='Hard support');ax.plot(d,smooth,color=TEAL,lw=4,label='Smooth weight');ax.axvline(3,ls=':',color=AMBER,lw=2);ax.text(3.06,.85,'R = 3 m',color=AMBER);ax.set(xlabel='Robot separation [m]',ylabel='Communication weight',ylim=(-.05,1.1),xlim=(0,4));ax.grid(alpha=.16);ax.legend(frameon=False,loc='upper right');save(fig,'connectivity','planning/connectivity.py::smooth_adjacency / hard_adjacency; direct equation evaluation')
# Exact per-pair penalty, before the implementation's pair/time aggregation.
d=np.linspace(.05,.4,300);fig,ax=plt.subplots(figsize=(13.8,4.6),layout='constrained');ax.plot(d,1000*np.maximum(.25-d,0)**2,color=RED,lw=4);ax.axvline(.20,color=AMBER,lw=2,ls='--',label='Body diameter 0.20 m');ax.axvline(.25,color=GRAY,lw=2,ls=':',label='Soft threshold 0.25 m');ax.set(xlabel='Center distance [m]',ylabel='Per-pair penalty (weight 1000)',xlim=(.05,.4),ylim=(-1,42));ax.grid(alpha=.16);ax.legend(frameon=False);save(fig,'collision-penalty','planning/svgd_cp_planner.py::_smooth_cost_single; per-pair term before aggregation')
rows=json.loads((REPO/'reports/trials/12-07/v1_no_path_collision_sweep/summary.json').read_text());weights=[100,300,1000,3000,10000];seeds=[42,43,44]
fig,axes=plt.subplots(1,2,figsize=(14.4,4.7),layout='constrained')
for ax,key,title,ylabel in [(axes[0],'physical_overlap_pairs','Body overlaps remain frequent','Distinct overlapping pairs'),(axes[1],'goal_mean_error_m','All robots still reach goal tolerance','Mean terminal error [m]')]:
 matrix=[]
 for seed,color,marker in zip(seeds,[GRAY,AMBER,TEAL],['o','s','^']):
  vals=[next(r for r in rows if r['seed']==seed and r['collision_weight']==w)[key] for w in weights];matrix.append(vals)
  ax.plot(weights,vals,color=color,marker=marker,lw=1.4,ms=6,label=f'Seed {seed}')
 ax.plot(weights,np.mean(matrix,axis=0),color=BLUE,marker='D',lw=3,ms=6,label='Mean of 3 seeds')
 ax.set(xscale='log',xlabel='Collision weight',ylabel=ylabel,title=title);ax.set_xticks(weights,labels=[str(w) for w in weights]);ax.minorticks_off();ax.grid(alpha=.16)
axes[0].set_ylim(240,300);axes[1].set_ylim(0,.06);axes[1].legend(frameon=False,fontsize=10,loc='upper left');save(fig,'collision-weight-results','reports/trials/12-07/v1_no_path_collision_sweep/summary.json; all 15 matched trials; count axis is zoomed')
# Direct geometry of the matched seed-42 selected trajectories at the same time.
trials=[json.loads((REPO/f'reports/trials/12-07/v1_no_path_collision_sweep/weight_{w}/seed_42/svgd.json').read_text()) for w in [1000,10000]]
def clip_segment(a,b,lo,hi):
 delta=b-a;t0=0.;t1=1.
 for axis in range(2):
  if abs(delta[axis])<1e-12:
   if a[axis]<lo[axis] or a[axis]>hi[axis]:return None
  else:
   near=(lo[axis]-a[axis])/delta[axis];far=(hi[axis]-a[axis])/delta[axis]
   t0=max(t0,min(near,far));t1=min(t1,max(near,far))
   if t0>t1:return None
 return np.stack((a+t0*delta,a+t1*delta))
step=160;states=[np.asarray(t['waypoints'])[step-1] for t in trials];allp=np.concatenate(states);lo=allp.min(0)-.30;hi=allp.max(0)+.30
fig,axes=plt.subplots(1,2,figsize=(14.4,4.7),layout='constrained')
for ax,t,p,w in zip(axes,trials,states,[1000,10000]):
 path=np.concatenate((np.asarray(t['start'])[None],t['waypoints']));dist=np.linalg.norm(p[:,None]-p[None,:],axis=-1);overlap=((dist<.2)&(~np.eye(len(p),dtype=bool))).any(1)
 for x0,y0,x1,y1 in t['config']['rectangular_obstacles']:
  corner=np.maximum([x0,y0],lo);end=np.minimum([x1,y1],hi)
  if (end>corner).all():ax.add_patch(Rectangle(corner,*(end-corner),color='#d4dde3',zorder=1))
 segments=[]
 for robot in range(len(p)):
  for a,b in zip(path[step-20:step,robot],path[step-19:step+1,robot]):
   clipped=clip_segment(a,b,lo,hi)
   if clipped is not None:segments.append(clipped)
 ax.add_collection(LineCollection(segments,colors=BLUE,alpha=.35,linewidths=1,zorder=2))
 ax.add_collection(PatchCollection([Circle(x,.1) for x in p],facecolors=[RED if b else BLUE for b in overlap],edgecolors='white',linewidths=.6,zorder=3))
 ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),aspect='equal',xlabel='x [m]',ylabel='y [m]',title=f'Weight {w}, t = 8 s');ax.grid(alpha=.1)
 ax.text(.02,.03,f'{int(overlap.sum())} robots overlapping at this frame',transform=ax.transAxes,fontsize=11,color=RED,bbox={'facecolor':'white','edgecolor':'none','alpha':.9})
save(fig,'corridor-packing','Matched seed 42 selected paths, t=8.0 s; physical disks r=0.10 m; recent 1 s path trails; red marks robots in any instantaneous overlap')
(OUT/'figure-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');print('Generated',len(manifest),'figure families')
