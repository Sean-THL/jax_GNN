"""Matplotlib playback of recorded optimizer iterates, not physical rollout.

Record: python -m planning.run_outward_coverage --record-particles --output DIR
Render: python -m visualization.visualize_optimizer_updates --input DIR
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/optimizer-update-mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection,PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from planning.svgd_cp_planner import PlannerConfig
from planning.robust_growth import trajectory_certificate
from planning.obstacles import obstacle_check,necessary_graph_check
BLUE='#246b91';RED='#ca3d4c';GRAY='#9caab2';ORANGE='#c47b21';GREEN='#23805c';INK='#203b4b'


def fixed_candidate_paths(snapshots,start,index):
    """Preserve candidate identity and prepend the common fixed start."""
    snapshots=np.asarray(snapshots);start=np.asarray(start)
    if snapshots.ndim!=5 or snapshots.shape[-2:]!=start.shape or not 0<=index<snapshots.shape[1]:
        raise ValueError('expected [population,particle,step,robot,xy] snapshots and a valid particle index')
    selected=snapshots[:,index]
    return np.concatenate((np.broadcast_to(start,(len(selected),1,*start.shape)),selected),axis=1)


def candidate_check(start,path,bound,config):
    if bound<config.required_robustness:return False
    if not obstacle_check(start,path,config)['clear']:return False
    if config.block_communication and not necessary_graph_check(start,path,config)['passes']:return False
    if config.robust_core or config.adaptive_robust_core:
        if not trajectory_certificate(start,path,config)['passes']:return False
    return True


def load(directory):
    metadata=json.loads((directory/'svgd.json').read_text())
    if metadata['summary']['optimizer']!='svgd':raise ValueError('fixed candidate identity is supported for SVGD; MPPI resamples')
    with np.load(directory/'svgd_populations.npz',allow_pickle=False) as a:arrays={k:a[k] for k in a.files}
    shapes=arrays['particle_snapshots'].shape
    if arrays['population_costs'].shape!=shapes[:2] or arrays['population_bounds'].shape!=shapes[:2]:
        raise ValueError('population metrics do not match recorded trajectories')
    return metadata,arrays


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('reports/trials/12-07/outward_coverage_v7_optimizer_recording'))
    parser.add_argument('--output',type=Path,help='Default: INPUT/optimizer_visualization')
    parser.add_argument('--particle',type=int,help='Default: selected candidate ID, followed consistently')
    parser.add_argument('--seconds-per-update',type=float,default=2.)
    parser.add_argument('--fps',type=int,default=20)
    args=parser.parse_args()
    if args.seconds_per_update<=0 or args.fps<1:parser.error('positive playback timing required')
    out=args.output or args.input/'optimizer_visualization';out.mkdir(parents=True,exist_ok=True)
    meta,arrays=load(args.input);report=meta['planner_report']
    index=args.particle if args.particle is not None else report['index']
    if index is None:index=int(np.nanargmin(arrays['population_costs'][-1]))
    start=arrays['start'];paths=fixed_candidate_paths(arrays['particle_snapshots'],start,index)
    if not np.isfinite(paths).all():raise ValueError('non-finite recorded positions')
    cfg=PlannerConfig(**meta['config']);updates=len(paths)-1;robots=len(start);times=np.linspace(0,(paths.shape[1]-1)*cfg.sampling_time,paths.shape[1])
    tracked_cost=arrays['population_costs'][:,index];tracked_cp=arrays['population_bounds'][:,index]
    passed=[candidate_check(start,p[1:],cp,cfg) for p,cp in zip(paths,tracked_cp)]
    initial_eligible=[float(c) for p,c,b in zip(arrays['particle_snapshots'][0],arrays['population_costs'][0],arrays['population_bounds'][0])
                      if np.isfinite(c) and candidate_check(start,p,b,cfg)]
    incumbent=np.array([min(initial_eligible) if initial_eligible else np.nan]+[h['incumbent_cost'] if h['incumbent_cost'] is not None else np.nan for h in report['history']])
    if len(incumbent)!=len(paths):raise ValueError('history and snapshot count differ')
    shifts=np.linalg.norm(paths[-1]-paths[0],axis=-1)
    focus=int(np.argmax(np.sqrt(np.mean(shifts**2,axis=0))))
    for face in Path(__file__).with_name('figure_assets').joinpath('fonts').glob('*.ttf'):font_manager.fontManager.addfont(face)
    plt.rcParams.update({'font.family':'Open Sans','font.size':11,'axes.labelcolor':INK,'text.color':INK,
        'axes.edgecolor':'#aebcc4','axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(16,9),facecolor='#f6f8fa')
    grid=fig.add_gridspec(2,2,width_ratios=[1.22,1],height_ratios=[1.1,1],left=.065,right=.965,bottom=.23,top=.79,wspace=.25,hspace=.48)
    team=fig.add_subplot(grid[:,0]);detail=fig.add_subplot(grid[0,1]);cost=fig.add_subplot(grid[1,1])
    fig.suptitle('How SVGD updates a multi-robot trajectory',x=.065,y=.982,ha='left',fontsize=23,fontweight='bold')
    fig.text(.065,.900,f'{robots} SI robots | {arrays["particle_snapshots"].shape[1]} candidate team plans | {updates} updates | horizon {times[-1]:.0f} s | required r = {cfg.required_robustness}',fontsize=12,color='#5d7380')
    status=fig.text(.065,.842,'',fontsize=13,color=BLUE)
    for ax in [team,detail,cost]:ax.set_facecolor('white');ax.grid(alpha=.18);ax.set_axisbelow(True)
    lo=paths.min(axis=(0,1,2));hi=paths.max(axis=(0,1,2));center=(lo+hi)/2;half=max(hi-lo)/2+.28
    team.set(xlim=(center[0]-half,center[0]+half),ylim=(center[1]-half,center[1]+half),aspect='equal',xlabel='x [m]',ylabel='y [m]',title=f'Team plan: all {robots} robot trajectories')
    initial=LineCollection(paths[0].transpose(1,0,2),colors=GRAY,linestyles='--',linewidths=.9,alpha=.65)
    current=LineCollection([],colors=BLUE,linewidths=1.3,alpha=.7)
    team.add_collection(initial);team.add_collection(current)
    team.scatter(*start.T,s=15,facecolors='white',edgecolors='#556b79',linewidths=.6,zorder=5)
    endpoints=PatchCollection([Circle((0,0),cfg.robot_radius) for _ in start],facecolors=RED,edgecolors='white',linewidths=.5,zorder=4)
    team.add_collection(endpoints)
    highlighted=team.plot([],[],color=ORANGE,lw=2.2,zorder=6)[0]
    detail.set(aspect='equal',xlabel='x [m]',ylabel='y [m]',title=f'Robot {focus+1}: waypoint shifts from update 0')
    fp=paths[:,:,focus];flo=fp.min(axis=(0,1));fhi=fp.max(axis=(0,1));fc=(flo+fhi)/2;fh=max(fhi-flo)/2+.10
    detail.set_xlim(fc[0]-fh,fc[0]+fh);detail.set_ylim(fc[1]-fh,fc[1]+fh)
    detail.plot(*fp[0].T,'--',color=GRAY,lw=1.5)
    focus_line=detail.plot([],[],color=BLUE,lw=2)[0]
    waypoint_ids=np.round(np.linspace(0,len(times)-1,5)).astype(int)
    dots=detail.scatter([],[],s=40,color=BLUE,zorder=5)
    labels=[detail.text(0,0,f'{times[t]:g} s',fontsize=9,ha='left',va='bottom',color=BLUE) for t in waypoint_ids]
    quiver=detail.quiver(fp[0,waypoint_ids,0],fp[0,waypoint_ids,1],np.zeros(5),np.zeros(5),angles='xy',scale_units='xy',scale=1,color=ORANGE,width=.006,zorder=6)
    cost.set(xlim=(-.15,updates+.2),xlabel='Optimizer update (0 = initialization)',ylabel='Weighted cost',title='Cost of this candidate and best passing plan')
    cost.plot(range(len(paths)),tracked_cost,color=BLUE,alpha=.2,lw=1)
    cost.plot(range(len(paths)),incumbent,color=GREEN,alpha=.2,lw=1)
    tracked_line=cost.plot([],[],color=BLUE,lw=2,marker='o',ms=4,label='Tracked candidate')[0]
    best_line=cost.plot([],[],color=GREEN,lw=2,marker='s',ms=3,label='Best passing plan so far')[0]
    cost.set_xticks(range(len(paths)));cost.legend(loc='upper right',fontsize=9,frameon=False)
    handles=[Line2D([],[],color=GRAY,ls='--',label='Initial plan'),Line2D([],[],color=BLUE,label='Updated full-horizon paths'),
        Line2D([],[],color=ORANGE,label='Focused robot / waypoint shift'),Line2D([],[],color=RED,marker='o',ls='',label=f'Planned endpoints at {times[-1]:g} s'),
        Line2D([],[],color='#556b79',marker='o',mfc='white',ls='',label='Fixed starts')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.51,.113),ncol=5,frameon=False,fontsize=10)
    fig.text(.065,.065,f'The frame changes optimizer iteration, not simulation time. Each line shows the complete {times[-1]:g} s planned motion.',fontsize=10,color='#536c7b')
    fig.text(.065,.035,'Recorded iterates are held without interpolation. Targets at (±6, 0) and (0, ±6) m are outside the team close-up. Pair avoidance stays soft.',fontsize=9,color='#536c7b')
    def update(k):
        p=paths[k];current.set_segments(p.transpose(1,0,2));endpoints.set_paths([Circle(x,cfg.robot_radius) for x in p[-1]])
        highlighted.set_data(*p[:,focus].T);focus_line.set_data(*fp[k].T);dots.set_offsets(fp[k,waypoint_ids])
        for label,xy in zip(labels,fp[k,waypoint_ids]):label.set_position(xy+np.array([.018,.012]))
        delta=fp[k,waypoint_ids]-fp[0,waypoint_ids];quiver.set_UVC(delta[:,0],delta[:,1])
        tracked_line.set_data(range(k+1),tracked_cost[:k+1]);best_line.set_data(range(k+1),incumbent[:k+1])
        status.set_text(f'Update {k}/{updates} | candidate ID {index} (fixed) | hard CP minimum {tracked_cp[k]:.0f} | filters: {"PASS" if passed[k] else "REJECT"} | cost {tracked_cost[k]:.2f}')
    for k in sorted({0,updates//2,updates}):
        update(k);fig.savefig(out/f'update_{k:02}.png',dpi=160,facecolor=fig.get_facecolor())
    update(updates)
    # Fixed limits include every recorded point. Disable redundant clipping for
    # portable vector export; no visible geometry is removed.
    for artist in fig.findobj():
        if hasattr(artist,'set_clip_on'):artist.set_clip_on(False)
    fig.savefig(out/'optimizer_updates.editable.svg',facecolor=fig.get_facecolor())
    with plt.rc_context({'svg.fonttype':'path'}):fig.savefig(out/'optimizer_updates.svg',facecolor=fig.get_facecolor())
    import cairosvg
    cairosvg.svg2pdf(url=str(out/'optimizer_updates.svg'),write_to=str(out/'optimizer_updates.pdf'))
    frames_per_update=max(1,round(args.seconds_per_update*args.fps))
    writer=FFMpegWriter(fps=args.fps,codec='libx264',extra_args=['-crf','18','-pix_fmt','yuv420p','-movflags','+faststart'])
    with writer.saving(fig,str(out/'optimizer_updates.mp4'),dpi=120):
        for k in range(len(paths)):
            update(k)
            for _ in range(frames_per_update):writer.grab_frame(facecolor=fig.get_facecolor())
    plt.close(fig)
    metrics=dict(tracked_particle=index,focused_robot=focus+1,populations=len(paths),tracked_cost=tracked_cost.tolist(),tracked_cp=tracked_cp.tolist(),tracked_filter_pass=passed,
        incumbent_cost=incumbent.tolist(),maximum_recorded_waypoint_shift_m=float(shifts.max()),
        mean_endpoint_shift_m=float(shifts[-1].mean()),frames_per_update=frames_per_update,fps=args.fps,
        video_duration_seconds=len(paths)*frames_per_update/args.fps,interpolation='none',
        input_sha256={name:hashlib.sha256((args.input/name).read_bytes()).hexdigest() for name in ['svgd.json','svgd_populations.npz']})
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>SVGD trajectory updates</title><style>body{margin:3% auto;max-width:1200px;background:#f6f8fa;color:#203b4b;font:18px system-ui}video{width:100%}p{line-height:1.5}</style><h1>How SVGD updates the robot trajectories</h1><p>Each frame is a recorded optimizer update. The complete 16-second plan changes; this is not playback of robots executing that plan.</p><video controls src="optimizer_updates.mp4"></video><p>Dashed gray: initialization. Blue: updated paths. Red: planned endpoints. Orange: focused robot and waypoint shifts. Starts stay fixed.</p><p><a href="optimizer_updates.pdf">PDF</a> | <a href="optimizer_updates.editable.svg">Editable SVG</a> | <a href="metrics.json">Recorded measurements</a></p>')
    print(json.dumps(metrics),flush=True)


if __name__=='__main__':main()
