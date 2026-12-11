"""Publication figures and supplementary movies for the r=10 waiting study."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/mpl_staggered_paper')
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,FFMpegWriter
from matplotlib.collections import LineCollection,PatchCollection
from matplotlib.patches import Circle
import matplotlib.patheffects as pe
from visualization.visualize_obstacle_trials import link_segments
from planning.collision_metrics import linear_separation
from planning.obstacles import waiting_summary,obstacle_check,two_sided_summary
from planning.svgd_cp_planner import PlannerConfig

RED='#bf3038';GREEN='#277d62';BLUE='#315c9b';ORANGE='#d48716';GRAY='#b2b4b8';PURPLE='#795693'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':8,
    'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.linewidth':.65,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white'})


def prepare(data,kind):
    cfg=PlannerConfig(**data['config']);start=np.array(data['start']);goal=np.array(data['goal'])
    candidate=None if kind=='selected' else data.get('waiting_candidate' if kind=='waiting' else 'two_sided_candidate')
    if kind!='selected' and candidate is None:return None
    p=np.array(data['waypoints'] if candidate is None else candidate['positions'])
    u=np.array(data['controls'] if candidate is None else candidate['controls'])
    graphs=data['graphs'] if candidate is None else candidate['graphs']
    accepted=data['summary']['status']=='feasible' if candidate is None else candidate['passes_final_filters']
    label=('Selected trajectory' if accepted else 'Rejected diagnostic') if kind=='selected' else ('Eligible waiting candidate' if accepted else 'Rejected waiting candidate') if kind=='waiting' else ('Eligible two-sided candidate' if accepted else 'Rejected two-sided candidate')
    full=np.concatenate((start[None],p));dt=cfg.sampling_time;time=np.arange(len(full))*dt
    # u[k] is held over the interval that starts at full[k].
    before=full[:-1];speed=np.linalg.norm(u,axis=-1)
    paused=(speed<.05)&(np.linalg.norm(before-goal,axis=-1)>.5)
    near=np.linalg.norm(before-np.array(cfg.circular_obstacles[0][:2]),axis=-1)<cfg.circular_obstacles[0][2]+3
    intermediate=paused&(np.linalg.norm(before-start,axis=-1)>.5)&near
    waiting=np.r_[paused.sum(1),0];near_wait=np.r_[intermediate.sum(1),0]
    pairs=np.triu_indices(len(start),1);separation=np.linalg.norm(full[:,pairs[0]]-full[:,pairs[1]],axis=-1).min(axis=1)
    snapshot=int(np.argmax(near_wait))
    if near_wait[snapshot]==0:snapshot=int(np.argmin(np.linalg.norm(full.mean(1)-np.array(cfg.circular_obstacles[0][:2]),axis=-1)))
    collision=linear_separation(start,p,cfg.minimum_separation,robot_radius=cfg.robot_radius)
    error=float(np.max(np.abs(start+dt*np.cumsum(u,axis=0)-p)))
    assert error<2e-4 and np.linalg.norm(u,axis=-1).max()<cfg.maximum_speed+1e-5
    assert obstacle_check(start,p,cfg)['clear']
    if accepted:
        assert min(graphs['cp_bound'])>=cfg.required_robustness and min(graphs['min_degree'])>=cfg.required_robustness and max(graphs['components'])==1
    return dict(cfg=cfg,start=start,goal=goal,p=p,u=u,full=full,time=time,paused=paused,waiting=waiting,near_wait=near_wait,
                separation=separation,snapshot=snapshot,graphs=graphs,accepted=bool(accepted),label=label,kind=kind,
                provenance=dict(population=data['planner_report'].get('selected_population') if candidate is None else candidate['population'],particle=data['planner_report'].get('index') if candidate is None else candidate['index'],cost=data['planner_report'].get('cost') if candidate is None else candidate['cost']),
                validation=dict(rollout_max_error_m=error,maximum_speed_m_s=float(np.linalg.norm(u,axis=-1).max())),
                metrics=dict(waiting=waiting_summary(u,p,start,goal,cfg),collision=collision,
                minimum_cp_bound=min(graphs['cp_bound']),minimum_degree=min(graphs['min_degree']),maximum_components=max(graphs['components']),
                goal_mean_error_m=float(np.linalg.norm(p[-1]-goal,axis=-1).mean()),route_sides=two_sided_summary(p,start,goal,cfg)))


def map_base(ax,v,labels=False):
    cfg=v['cfg'];cx,cy,r=cfg.circular_obstacles[0]
    ax.set_aspect('equal',adjustable='box');ax.set_xlabel('$x$ (m)');ax.set_ylabel('$y$ (m)')
    ax.add_patch(Circle((cx,cy),r,fc='#e0e1e4',ec='#5e6169',lw=.8,zorder=1))
    ax.add_patch(Circle((cx,cy),r+cfg.robot_radius+cfg.obstacle_margin,fill=False,ec='#8c8e95',ls=':',lw=.7,zorder=1))
    ax.text(cx,cy,f'Obstacle\n$r_o={r:g}$ m',ha='center',va='center',fontsize=8,color='#54565d',clip_on=True)
    a,b=v['start'],v['goal'];ax.scatter(a[:,0],a[:,1],s=6,facecolors='none',edgecolors=RED,linewidths=.35,alpha=.45,zorder=2)
    ax.scatter(b[:,0],b[:,1],s=7,c=GREEN,alpha=.6,zorder=2)
    for trajectory in np.swapaxes(v['full'],0,1):ax.plot(trajectory[:,0],trajectory[:,1],c='#999ca3',alpha=.25,lw=.35,zorder=1)
    links=LineCollection([],colors='#777a80',linewidths=.35,linestyles='dashed',alpha=.5,zorder=2);ax.add_collection(links)
    robots=PatchCollection([Circle(x,cfg.robot_radius) for x in a],fc=RED,ec='white',lw=.2,zorder=4);ax.add_collection(robots)
    rings=PatchCollection([],facecolors='none',edgecolors=ORANGE,linewidths=1.,zorder=5);ax.add_collection(rings)
    if labels:
        for i,point in enumerate(b):ax.text(*point,str(i+1),ha='center',va='center',fontsize=4,color=GREEN,zorder=3,clip_on=True)
    ids=[ax.text(*point,str(i+1),ha='center',va='center',fontsize=5,color='#202124',zorder=6,clip_on=True,path_effects=[pe.withStroke(linewidth=1,foreground='white',alpha=.85)]) for i,point in enumerate(a)] if labels else []
    return links,robots,rings,ids


def set_map(artists,v,seconds,zoom=None):
    t=min(seconds/v['cfg'].sampling_time,len(v['full'])-1);i=int(t);j=min(i+1,len(v['full'])-1);fraction=t-i
    p=(1-fraction)*v['full'][i]+fraction*v['full'][j]
    links,robots,rings,ids=artists;cfg=v['cfg']
    links.set_segments(link_segments(p,cfg.circular_obstacles[0],cfg.communication_radius))
    robots.set_paths([Circle(x,cfg.robot_radius) for x in p])
    mask=v['paused'][min(i,len(v['paused'])-1)] if i<len(v['paused']) else np.zeros(len(p),bool)
    rings.set_paths([Circle(x,cfg.robot_radius+.045) for x in p[mask]])
    for label,point in zip(ids,p):label.set_position(point)
    if zoom is not None:
        center=np.mean(p,axis=0);span=max(5.,float(np.ptp(p,axis=0).max())+1.2)
        zoom.set_xlim(center[0]-span/2,center[0]+span/2);zoom.set_ylim(center[1]-span/2,center[1]+span/2)
    return i


def limits(ax,v):
    xy=np.concatenate((v['full'].reshape(-1,2),v['goal']));lo=xy.min(0)-1;hi=xy.max(0)+1
    cx,cy,r=v['cfg'].circular_obstacles[0];lo=np.minimum(lo,np.array([cx,cy])-r-1);hi=np.maximum(hi,np.array([cx,cy])+r+1)
    ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1])


def metrics_axes(fig,grid,v):
    time=v['time'];g=v['graphs'];target=v['cfg'].required_robustness
    cp=fig.add_subplot(grid[0]);degree=fig.add_subplot(grid[1]);wait=fig.add_subplot(grid[2]);sep=fig.add_subplot(grid[3])
    cp.plot(time,g['cp_bound'],c=BLUE,lw=1.,label='CP prediction');cp.axhline(target,c='black',ls='--',lw=.7,label='Required $r$');cp.set_ylabel('Predicted bound');cp.set_ylim(0,26)
    degree.plot(time,g['min_degree'],c=GREEN,lw=1.,label='Minimum degree');degree.axhline(target,c='black',ls='--',lw=.7,label='Required degree');degree.set_ylabel('Degree');degree.set_ylim(0,50)
    cc=degree.twinx();cc.plot(time,g['components'],c=PURPLE,lw=.8,ls=':',label='Components');cc.set_ylabel('Components',color=PURPLE);cc.set_ylim(.8,max(2.2,max(g['components'])+.3));cc.set_yticks(range(1,max(2,max(g['components']))+1))
    wait.step(time,v['waiting'],where='post',c=ORANGE,lw=1.,label='Paused before goal');wait.step(time,v['near_wait'],where='post',c=RED,lw=.8,label='Paused near obstacle');wait.set_ylabel('Waiting robots');wait.set_ylim(0,max(5,int(v['waiting'].max())+2))
    sep.plot(time,v['separation'],c=RED,lw=.9,label='Sampled minimum');sep.axhline(v['cfg'].minimum_separation,c='black',ls='--',lw=.7,label='Soft-cost threshold');sep.axhline(2*v['cfg'].robot_radius,c='#888888',ls=':',lw=.7,label='Body diameter');sep.set_ylabel('Separation (m)');sep.set_ylim(bottom=0)
    for letter,ax in zip('bcde',(cp,degree,wait,sep)):
        ax.set_xlabel('Time (s)');ax.set_xlim(time[0],time[-1]);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15,lw=.4);ax.text(-.15,1.04,f'({letter})',transform=ax.transAxes,fontweight='bold')
        if ax is degree:
            handles,labels=degree.get_legend_handles_labels();extra,extra_labels=cc.get_legend_handles_labels()
            ax.legend(handles+extra,labels+extra_labels,loc='best',frameon=False,fontsize=6)
        else:ax.legend(loc='best',frameon=False,fontsize=6)
    return (cp,degree,wait,sep)


def figures(v,out):
    fig=plt.figure(figsize=(7.2,6.3),layout='constrained');gs=fig.add_gridspec(3,2,height_ratios=(2.3,1,1))
    ax=fig.add_subplot(gs[0,:]);artists=map_base(ax,v);limits(ax,v);seconds=v['time'][v['snapshot']];set_map(artists,v,seconds)
    ax.set_title(f"(a) {v['label']}, $t={seconds:.2f}$ s",loc='left',pad=5)
    ax.scatter([],[],s=10,c=RED,label='Robot');ax.scatter([],[],s=10,c=GREEN,label='Assigned goal');ax.scatter([],[],s=16,facecolors='none',edgecolors=ORANGE,label='Waiting (<0.05 m/s)');ax.legend(loc='lower left',ncol=3,frameon=False,fontsize=6)
    metrics_axes(fig,(gs[1,0],gs[1,1],gs[2,0],gs[2,1]),v)
    for extension in ('pdf','svg','png'):fig.savefig(out/f"{v['kind']}_figure.{extension}",dpi=600)
    plt.close(fig)
    # Large snapshots focus on the obstacle and show temporal staging.
    fig,axes=plt.subplots(1,3,figsize=(7.2,3.2),layout='constrained');cx,cy,r=v['cfg'].circular_obstacles[0]
    for ax,t,label in zip(axes,(4.,8.,12.),'abc'):
        artists=map_base(ax,v);set_map(artists,v,t);ax.set_xlim(cx-r-4,cx+r+4);ax.set_ylim(cy-r-2,cy+r+3);ax.set_title(f'({label}) $t={t:g}$ s',loc='left')
    for extension in ('pdf','svg','png'):fig.savefig(out/f"{v['kind']}_snapshots.{extension}",dpi=600)
    plt.close(fig)


def movie(v,out):
    fig=plt.figure(figsize=(12.8,7.2));gs=fig.add_gridspec(2,2,height_ratios=(2.2,1),hspace=.30,wspace=.22,left=.06,right=.94,bottom=.12,top=.86)
    main=fig.add_subplot(gs[0,0]);zoom=fig.add_subplot(gs[0,1]);cp=fig.add_subplot(gs[1,0]);wait=fig.add_subplot(gs[1,1])
    first=map_base(main,v);second=map_base(zoom,v,labels=True);limits(main,v)
    main.set_title('(a) Full trajectory',loc='left');zoom.set_title('(b) Robot detail · orange rings indicate waiting',loc='left')
    time=v['time'];g=v['graphs'];target=v['cfg'].required_robustness
    cp.plot(time,g['cp_bound'],c=BLUE,label='CP prediction');cp.plot(time,g['min_degree'],c=GREEN,lw=.9,label='Minimum degree');cp.axhline(target,c='black',ls='--',lw=.8,label='Required $r$');cp.set(xlim=(0,time[-1]),ylim=(0,50),xlabel='Time (s)',ylabel='Bound / degree');cp.legend(frameon=False,ncol=3,loc='upper right');cp.set_title('(c) Connectivity metrics (sampled)',loc='left')
    wait.step(time,v['waiting'],where='post',c=ORANGE,label='Waiting robots');wait.step(time,v['near_wait'],where='post',c=RED,lw=.8,label='Waiting near obstacle');wait.set(xlim=(0,time[-1]),ylim=(0,max(5,v['waiting'].max()+2)),xlabel='Time (s)',ylabel='Robot count');wait.legend(frameon=False,loc='upper right');wait.set_title('(d) Staggered passage',loc='left')
    cursors=[ax.axvline(0,c='#555555',lw=.7) for ax in (cp,wait)]
    fig.text(.5,.97,f"{v['label']} · $r_{{req}}=10$ · 50 single-integrator robots",ha='center',fontsize=12)
    state=fig.text(.5,.925,'',ha='center',fontsize=10)
    contact=fig.text(.5,.025,'',ha='center',fontsize=8)
    fig.text(.5,.895,'Body radius 0.10 m · soft separation target 0.25 m · communication range 3 m · obstacle radius 5 m',ha='center',fontsize=8,color='#555555')
    def update(seconds):
        i=set_map(first,v,seconds);set_map(second,v,seconds,zoom)
        for line in cursors:line.set_xdata([seconds,seconds])
        cc=g['components'][i]
        state.set_text(f"$t={seconds:.2f}$ s   |   CP prediction {g['cp_bound'][i]}   |   minimum degree {g['min_degree'][i]}   |   components {cc}   |   waiting {int(v['waiting'][i])}/50")
        state.set_color(RED if cc>1 else '#333333')
        pi,pj=np.triu_indices(len(v['start']),1);dist=np.linalg.norm(v['full'][i,pi]-v['full'][i,pj],axis=-1)
        overlaps=int((dist<2*v['cfg'].robot_radius-1e-9).sum())
        contact.set_text(f'Robot-pair avoidance: soft cost only   |   current body-overlap pairs: {overlaps}   |   current minimum separation: {dist.min():.3f} m')
        contact.set_color(RED if overlaps else '#555555')
    update(v['time'][v['snapshot']]);fig.savefig(out/f"{v['kind']}_preview.png",dpi=150)
    animation=FuncAnimation(fig,update,frames=np.arange(len(v['full']))*v['cfg'].sampling_time,interval=50,blit=False)
    animation.save(str(out/f"{v['kind']}_motion.mp4"),writer=FFMpegWriter(fps=20,codec='libx264',extra_args=['-crf','20','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart']),dpi=150)
    plt.close(fig)


def write_report(data,out,manifest):
    rows=[]
    for kind,entry in manifest.items():
        m=entry['metrics'];w=m['waiting'];c=m['collision']
        rows.append(dict(view=kind,alias=entry.get('same_as',''),passes_final_filters=entry.get('passes_final_filters',manifest.get(entry.get('same_as',''),{}).get('passes_final_filters')),
            minimum_cp_bound=m['minimum_cp_bound'],minimum_degree=m['minimum_degree'],maximum_components=m['maximum_components'],
            waiting_robot_seconds=w['robot_wait_seconds'],obstacle_wait_robot_seconds=w['obstacle_wait_seconds'],robots_with_wait=w['robots_with_wait'],
            physical_overlap_pairs=c['physical_overlap_pairs'],minimum_continuous_separation_m=c['minimum_continuous_separation_m'],goal_mean_error_m=m['goal_mean_error_m']))
    with (out/'metrics.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    table=['| View | Passes configured filters | Min CP | Min degree | Max components | Wait near obstacle (robot·s) | Body overlap pairs | Goal error (m) |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        table.append(f"| {row['view']} | {row['passes_final_filters']} | {row['minimum_cp_bound']} | {row['minimum_degree']} | {row['maximum_components']} | {row['obstacle_wait_robot_seconds']:.2f} | {row['physical_overlap_pairs']} | {row['goal_mean_error_m']:.3f} |")
    links=[]
    for kind,entry in manifest.items():
        name=entry.get('same_as',kind)
        links.append(f"- **{kind.capitalize()}**: [video]({name}_motion.mp4), [vector PDF]({name}_figure.pdf), [editable SVG]({name}_figure.svg), [600 dpi PNG]({name}_figure.png), [snapshot PDF]({name}_snapshots.pdf).")
    report="""# r=10: staggered passage with smaller robots

The single-integrator dynamics allow a robot to wait by commanding zero velocity. Earlier proposals sent robots through the obstacle region at similar times. This experiment introduces launch delays, intermediate pauses, and separate radial lanes as initial control proposals; the optimizer may change those controls. Waiting is proposed, not enforced as a motion constraint.

A thin chain can maintain connectivity without meeting r=10. The planner still applies the CP target, hard obstacle clearance, and necessary degree/connectivity checks. A positive learned CP prediction and sufficient degree do not prove exact r-robustness for this 50-robot system.

## Configuration

- Required robustness: **10 only**; 50 robots and 100 particles.
- Single integrator; dt=0.05 s, 320 future steps, 16 s horizon; hard velocity norm ≤3 m/s.
- Robot body radius **0.10 m**, diameter 0.20 m. Collision-penalty threshold **0.25 m** gives a nominal 0.05 m surface margin.
- Robot collision weight **1000**; robot-pair collision rejection **off**. Overlaps are measured, not removed by the final filter.
- Circular obstacle radius 5 m; communication range 3 m; obstacle blocks motion and line-of-sight communication. Goal arrival remains soft.
- 10 optimization updates, seed 42. Initial proposals use 5 spatially ordered cohorts, launch/intermediate delays, 1.2 m lane variation, 80% waiting proposals and 40% independent shortest-side proposals. No 25/25 side ratio is imposed.
- Same saved start/goal assignments as the previous study, about 20.7–27.1 m apart.

## Results

"""+'\n'.join(table)+f"\n\nOptimization plus final filtering took **{data['summary']['solving_seconds']:.1f} s**, excluding model calibration/setup, seed construction, diagnostics and rendering.\n\n"+"""Waiting uses speed <0.05 m/s while more than 0.5 m from the assigned goal. Final stopping at the goal is excluded. Near-obstacle waiting also excludes the initial start neighborhood and uses a band within 3 m of the obstacle surface. Waiting totals are **robot-seconds**, not elapsed scene time. For example, ten robots pausing for one second contribute ten robot-seconds.

`selected` is the planner's lowest-cost accepted trajectory when available. `waiting` is the lowest-cost eligible waiting example if one exists, otherwise an explicitly rejected diagnostic. If they are identical, the waiting links refer to the selected files. The JSON provenance records the selected population and particle: population 0 means an initial proposal remained best after optimization. Movies show physical motion time, not optimization iterations. `split` is an archived two-sided candidate and is not substituted for the selected plan. Its eligibility is reported independently. These examples do not establish that another feasible or lower-cost schedule does not exist.

CP traces are learned predictions on hard graphs. Calibration coverage has not been validated for adaptive trajectory selection in this environment. Exact r is not computed for 50 robots. Multiple connected components establish r=0 at those samples; a connected graph with degree ≥10 is only a necessary check. Neither acceptance nor the smaller collision threshold certifies collision-free motion.

## Publication assets

"""+'\n'.join(links)+"""

Vector figures are 7.2 inches wide, with embedded TrueType fonts in PDF and editable text in SVG. PNG exports are 600 dpi. Static figures avoid repeating 50 ID labels in every panel; the video detail view retains robot/goal IDs. Movies use H.264, 1920×1080, 20 fps synchronized with the simulation timestep. No artificial coordinate smoothing is applied.

**Suggested caption:** Staggered passage of 50 single-integrator robots around a circular obstacle with required robustness r=10. Red disks show robot bodies to scale; green markers indicate assigned goals; orange outlines identify waiting robots (<0.05 m/s before goal arrival). Gray dashed edges are communication links within 3 m with unobstructed line of sight. The lower panels show the predicted CP lower bound, hard-graph degree and component count, waiting-robot counts, and sampled pairwise separation. The 0.25 m separation target is a soft penalty; the robot diameter is 0.20 m. CP predictions and necessary graph checks do not establish exact r-robustness after trajectory selection.

## Reproduce

```bash
cd /home/robin/Seans_Project/DASC/GNN-Based_r-robustness_multi_robot/jax_GNN
JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_obstacle_trials --targets 10 --conditions obstacle --obstacle-radius 5 --robot-radius .1 --minimum-separation .25 --individual-route-fraction .4 --bounded-seed-timing --waiting-fraction .8 --lane-width 1.2 --iterations 10 --record-split --output reports/trials/11-15/r10_staggered_small_robots
JAX_PLATFORMS=cpu .venv/bin/python -m visualization.publish_staggered --include-split-video
```

Use `--figures-only` to export static assets without encoding movies. The CSV and JSON manifest contain continuous collision metrics, waiting statistics, and independent rollout/speed/obstacle checks. Historical result folders are preserved.
"""
    (out/'README.md').write_text(report)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',type=Path,default=Path('reports/trials/11-15/r10_staggered_small_robots/r10_obstacle.json'));parser.add_argument('--output',type=Path);parser.add_argument('--figures-only',action='store_true');parser.add_argument('--include-split-video',action='store_true');args=parser.parse_args()
    data=json.loads(args.input.read_text());out=args.output or args.input.parent/'paper';out.mkdir(parents=True,exist_ok=True)
    assert data['config']['required_robustness']==10
    assert data['config']['robot_radius']==.1 and data['config']['minimum_separation']==.25
    views=[];manifest={}
    for kind in ('selected','waiting','split'):
        v=prepare(data,kind)
        if v is None:continue
        if kind=='waiting' and views and np.array_equal(v['u'],views[0]['u']):
            manifest[kind]=dict(same_as='selected',metrics=v['metrics']);continue
        print('Publishing',kind,v['label'],flush=True);figures(v,out)
        if not args.figures_only and (kind!='split' or args.include_split_video):movie(v,out)
        manifest[kind]=dict(label=v['label'],passes_final_filters=v['accepted'],metrics=v['metrics'],validation=v['validation'],provenance=v['provenance'])
        views.append(v)
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    write_report(data,out,manifest)

if __name__=='__main__':main()
