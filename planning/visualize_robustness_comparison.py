"""Three synchronized 3D views of actual matched V7 robustness trials."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/mpl_robustness_comparison')
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Line3DCollection,Poly3DCollection

COLORS=('#2563eb','#8b5cf6','#ea580c')


def load_trials(root):
    trials=[]
    for required in (10,15,20):
        file=root/f'r{required}'/'svgd.json';data=json.loads(file.read_text())
        if data['summary']['status']!='feasible' or not data['robustness_certificate']['passes']:
            raise ValueError(f'{file}: no accepted continuously certified plan; do not animate a rejected candidate as successful')
        if data['config']['required_robustness']!=required:raise ValueError('Incorrect robustness target')
        data['_source']=str(file)
        trials.append(data)
    first=trials[0]
    for data in trials[1:]:
        np.testing.assert_array_equal(data['start'],first['start'])
        if data['coverage_settings']!=first['coverage_settings']:raise ValueError('Coverage objectives differ')
        for key in ('robots','particles','iterations','steps','sampling_time','seed'):
            if data['parameters'][key]!=first['parameters'][key]:raise ValueError(f'Unmatched budget: {key}')
        a=dict(data['config']);b=dict(first['config']);a.pop('required_robustness');b.pop('required_robustness')
        if a!=b:raise ValueError('Planner settings differ beyond the robustness requirement')
    return trials


def validate(trials):
    from planning.outward_coverage import CoverageConfig,proposals
    from planning.svgd_cp_planner import PlannerConfig
    from planning.robust_growth import trajectory_certificate
    from planning.collision_metrics import linear_separation
    rows=[];hashes=[]
    for data in trials:
        cfg=PlannerConfig(**data['config']);exp=data['parameters'];start=np.array(data['start']);p=np.array(data['waypoints']);u=np.array(data['controls'])
        error=float(np.abs(np.diff(np.concatenate([start[None],p]),axis=0)-cfg.sampling_time*u).max())
        if error>3e-5 or np.linalg.norm(u,axis=-1).max()>cfg.maximum_speed+1e-5:raise ValueError('Saved path does not match bounded SI dynamics')
        certificate=trajectory_certificate(start,p,cfg)
        if not certificate['passes']:raise ValueError('Continuous robustness certificate failed recheck')
        if min(data['graphs']['cp_bound'])<cfg.required_robustness:raise ValueError('Final CP filter failed recheck')
        collision=linear_separation(start,p,cfg.minimum_separation,robot_radius=cfg.robot_radius)
        scenario=json.loads(Path(exp['scenario']).read_text())
        controls,_=proposals(start,exp['particles'],exp['steps'],cfg,CoverageConfig(**data['coverage_settings']),
            scenario['sampling']['maximum_extension'],exp['seed'])
        hashes.append(hashlib.sha256(controls.tobytes()).hexdigest())
        rows.append(dict(required_r=cfg.required_robustness,status=data['summary']['status'],
            final_area_m2=data['dispersion']['hull_area_m2'][-1],final_diameter_m=data['dispersion']['diameter_m'][-1],
            final_rms_radius_m=data['dispersion']['rms_radius_m'][-1],minimum_cp_bound=min(data['graphs']['cp_bound']),
            continuous_certified_r=certificate['certified_r'],solving_seconds=data['summary']['solving_seconds'],
            physical_overlap_pairs=collision['physical_overlap_pairs'],maximum_rollout_error_m=error,
            source_sha256=hashlib.sha256(Path(data['_source']).read_bytes()).hexdigest(),initial_controls_sha256=hashes[-1]))
    if len(set(hashes))!=1:raise ValueError('The three runs did not use identical initial proposals')
    return dict(renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),matched_initial_controls=True,matched_starts=True,rows=rows,
        observed_area_order_r10_r15_r20=bool(rows[0]['final_area_m2']>=rows[1]['final_area_m2']>=rows[2]['final_area_m2']),
        note='One seed and fixed optimization budget. Convex-hull area measures footprint; not a global maximum coverage proof. CP is distinct from the rechecked continuous r certificate.')


def render(trials,output,fps=30,preview_only=False,panels_only=False):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.edgecolor':'#cbd5e1','text.color':'#172b43'})
    fontdir=Path('planning/figure_assets/fonts')
    for name in ('OpenSans-Regular.ttf','OpenSans-Bold.ttf'):
        if (fontdir/name).exists():
            from matplotlib import font_manager
            font_manager.fontManager.addfont(fontdir/name)
            plt.rcParams['font.family']='Open Sans'
    n=len(trials[0]['start']);dt=trials[0]['config']['sampling_time'];steps=len(trials[0]['waypoints']);duration=steps*dt
    targets=np.array(trials[0]['coverage_settings']['targets']);center=np.array(trials[0]['coverage_settings']['center'])
    paths=[np.concatenate([np.array(d['start'])[None],np.array(d['waypoints'])]) for d in trials]
    # One fixed world view, shared by all panels, includes all four real targets.
    extent=max(float(np.abs(targets-center).max()),max(float(np.abs(p-center).max()) for p in paths))+.85
    fig=plt.figure(figsize=(19.2,10.8),dpi=100,facecolor='#f5f7fb')
    fig.text(.035,.955,'Swarm spread under robustness requirements' if panels_only else 'How far can a robust swarm spread?',fontsize=25,fontweight='bold')
    e=trials[0]['parameters'];cfg=trials[0]['config']
    fig.text(.035,.917,f'{n} robots  •  Single integrator  •  R = {cfg["communication_radius"]:g} m  •  {e["particles"]} particles × {e["iterations"]} SVGD updates  •  Same starts, proposals and outward targets',fontsize=11,color='#52647a')
    clock=fig.text(.965,.953,'',ha='right',fontsize=16,fontweight='bold')
    panels=[]
    from scipy.spatial import ConvexHull
    for j,(data,path,color) in enumerate(zip(trials,paths,COLORS)):
        left=.025+j*.325
        fig.add_artist(FancyBboxPatch((left,.10 if panels_only else .305),.30,.78 if panels_only else .575,boxstyle='round,pad=0.008,rounding_size=0.012',transform=fig.transFigure,facecolor='white',edgecolor='#e2e8f0',linewidth=1,zorder=-5))
        required=data['config']['required_robustness']
        fig.text(left+.015,.844,f'Required robustness  r ≥ {required}',fontsize=17,fontweight='bold',color=color)
        if panels_only:
            fig.text(left+.015,.796,f'Final spread area: {data["summary"]["final_area_m2"]:.2f} m²',fontsize=19,fontweight='bold',color=color)
        else:
            fig.text(left+.015,.812,f'Accepted plan  •  continuously certified r ≥ {required}',fontsize=10,color='#16794b')
        ax=fig.add_axes([left-.002,.20 if panels_only else .37,.304,.55 if panels_only else .425],projection='3d')
        ax.set_facecolor('white');ax.set_proj_type('ortho');ax.view_init(elev=67,azim=-65)
        ax.set_box_aspect((1,1,.04));ax.set_xlim(center[0]-extent,center[0]+extent);ax.set_ylim(center[1]-extent,center[1]+extent);ax.set_zlim(0,.4)
        ax.set_xticks([-6,-3,0,3,6]);ax.set_yticks([-6,-3,0,3,6]);ax.set_zticks([])
        ax.set_xlabel('x (m)',labelpad=-2,fontsize=8);ax.set_ylabel('y (m)',labelpad=-2,fontsize=8)
        ax.tick_params(labelsize=7,pad=-3)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.pane.fill=False;axis.pane.set_edgecolor((1,1,1,0));axis._axinfo['grid'].update(color='#e6ebf2',linewidth=.55)
        initial_vertices=ConvexHull(path[0]).vertices
        outline=path[0,np.r_[initial_vertices,initial_vertices[0]]]
        ax.plot(outline[:,0],outline[:,1],np.full(len(outline),.025),color='#64748b',ls='--',lw=.8,alpha=.8)
        ax.zaxis.line.set_visible(False)
        ax.scatter(targets[:,0],targets[:,1],np.full(len(targets),.025),marker='*',s=120,c='#15945c',edgecolors='white',linewidths=.7,depthshade=False)
        for label,p in zip(('E','N','W','S'),targets):ax.text(p[0],p[1],.15,f' {label}',fontsize=9,color='#137647')
        # Physical SI motion remains planar; the 3D camera is only a view.
        links=Line3DCollection([],colors='#94a3b8',linewidths=.42,linestyles='dashed',alpha=.26);ax.add_collection3d(links,autolim=False)
        trails=Line3DCollection([],colors=color,linewidths=.8,alpha=.55);ax.add_collection3d(trails,autolim=False)
        footprint=Poly3DCollection([],facecolors=color,edgecolors=color,alpha=.07,linewidths=.8);ax.add_collection3d(footprint,autolim=False)
        robots=ax.scatter(path[0,:,0],path[0,:,1],np.full(n,.065),s=23,c=color,edgecolors='white',linewidths=.45,depthshade=False,zorder=6)
        metrics=fig.text(left+.015,.145 if panels_only else .345,'',fontsize=11,fontweight='bold')
        bounds=fig.text(left+.015,.115 if panels_only else .318,'',fontsize=9,color='#52647a')
        panels.append((robots,links,trails,footprint,metrics,bounds))
    fig.text(.035,.071 if panels_only else .283,'Green stars: shared outward targets (soft)     •     Paths: flown trajectories     •     Shaded area: current footprint     •     Dashed outline: initial footprint',fontsize=10,color='#52647a')
    if not panels_only:
        graph=fig.add_axes([.07,.105,.68,.135],facecolor='white')
        graph.set_xlim(0,duration);max_area=max(max(d['dispersion']['hull_area_m2']) for d in trials)
        graph.set_ylim(0,max_area*1.13);graph.set_ylabel('Footprint area (m²)',fontsize=10);graph.set_xlabel('Time (s)',fontsize=10)
        graph.grid(alpha=.15);graph.spines[['top','right']].set_visible(False)
        time=np.arange(steps+1)*dt;area_lines=[];dots=[]
        for data,color in zip(trials,COLORS):
            area=np.array(data['dispersion']['hull_area_m2']);graph.plot(time,area,color=color,alpha=.15,lw=1.3)
            line,=graph.plot([],[],color=color,lw=2.5);dot,=graph.plot([],[],marker='o',color=color,ms=5)
            area_lines.append(line);dots.append(dot)
        cursor=graph.axvline(0,color='#64748b',lw=.8,alpha=.5)
        for j,(data,color) in enumerate(zip(trials,COLORS)):
            fig.text(.795,.217-j*.041,f'r ≥ {data["config"]["required_robustness"]}   {data["summary"]["final_area_m2"]:.2f} m² final',fontsize=12,color=color,fontweight='bold')
    fig.text(.035,.035,'SI: pₖ₊₁ = pₖ + Δt uₖ   |   Δt = 0.05 s   |   Targets and robot-pair separation are soft. CP filter + separate continuous robustness certificate.',fontsize=9,color='#52647a')
    fig.text(.035,.016,'Same axis scale and camera in all panels. CP / degree labels refer to sampled waypoints; displayed motion interpolates the actual held-velocity rollout.',fontsize=8,color='#718096')
    ii,jj=np.triu_indices(n,1)
    def update(seconds):
        seconds=min(seconds,duration);q=seconds/dt;k=min(int(q),steps);following=min(k+1,steps);fraction=q-k
        clock.set_text(f'{seconds:05.2f} / {duration:.0f} s')
        for j,(data,path,artists,color) in enumerate(zip(trials,paths,panels,COLORS)):
            robots,links,trails,footprint,metrics,bounds=artists;p=(1-fraction)*path[k]+fraction*path[following]
            robots._offsets3d=(p[:,0],p[:,1],np.full(n,.065))
            keep=np.linalg.norm(p[ii]-p[jj],axis=1)<=data['config']['communication_radius']
            ends=np.stack([p[ii[keep]],p[jj[keep]]],axis=1)
            links.set_segments(np.concatenate([ends,np.full((*ends.shape[:2],1),.015)],axis=-1))
            flown=np.concatenate([path[:k+1],p[None]],axis=0)
            trails.set_segments([np.c_[flown[:,i],np.full(len(flown),.035)] for i in range(n)])
            hull=ConvexHull(p);polygon=p[hull.vertices];footprint.set_verts([np.c_[polygon,np.zeros(len(polygon))]])
            diameter=float(np.linalg.norm(p[:,None]-p[None,:],axis=-1).max())
            metrics.set_text(f'Final diameter: {data["summary"]["final_diameter_m"]:.2f} m' if panels_only else f'Area  {hull.volume:.2f} m²     Diameter  {diameter:.2f} m')
            bounds.set_text('' if panels_only else f'CP: {data["graphs"]["cp_bound"][k]}   •   Min degree: {data["graphs"]["min_degree"][k]}   •   Components: {data["graphs"]["components"][k]}')
            if not panels_only:
                area=np.array(data['dispersion']['hull_area_m2']);area_lines[j].set_data(time[:k+1],area[:k+1]);dots[j].set_data([time[k]],[area[k]])
        if not panels_only:cursor.set_xdata([seconds,seconds])
    for name,seconds in [('start',0),('midpoint',duration/2),('poster',duration)]:
        update(seconds);fig.savefig(output/f'{name}.png',dpi=100,facecolor=fig.get_facecolor())
    if not preview_only:
        video=output/'robustness_10_15_20.mp4'
        if video.exists():raise FileExistsError('Video exists: choose a fresh output directory')
        writer=FFMpegWriter(fps=fps,codec='libx264',extra_args=['-crf','19','-threads','4','-pix_fmt','yuv420p','-movflags','+faststart'],metadata={'title':'Matched V7 outward coverage: r=10, 15, 20'})
        with writer.saving(fig,str(video),dpi=100):
            for frame in range(round((duration+3)*fps)+1):
                update(frame/fps);writer.grab_frame(facecolor=fig.get_facecolor())
                if frame%(fps*4)==0:print(f'Rendered frame {frame}/{round((duration+3)*fps)}',flush=True)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('reports/trials/12-08/v7_robustness_comparison'))
    parser.add_argument('--output',type=Path,default=Path('reports/demos/V7_robustness_comparison'))
    parser.add_argument('--fps',type=int,default=30);parser.add_argument('--preview-only',action='store_true')
    parser.add_argument('--panels-only',action='store_true',help='Three panels only, with final spread area inside each panel')
    args=parser.parse_args()
    if not 1<=args.fps<=60:parser.error('fps must be in [1,60]')
    trials=load_trials(args.root);args.output.mkdir(parents=True,exist_ok=True)
    checks=validate(trials);(args.output/'validation.json').write_text(json.dumps(checks,indent=2)+'\n')
    render(trials,args.output,args.fps,args.preview_only,args.panels_only)
    if not args.preview_only:
        (args.output/'playback.html').write_text('''<!doctype html><html><head><meta charset="utf-8"><title>Robustness and spreading — V7 comparison</title><style>body{margin:0;padding:32px;background:#f5f7fb;font:16px system-ui;color:#172b43}main{max-width:1400px;margin:auto}video{width:100%;border-radius:14px;background:white}p{color:#52647a;line-height:1.6}a{color:#2563eb}</style></head><body><main><h1>Outward coverage: required robustness 10, 15, 20</h1><video controls playsinline poster="poster.png" src="robustness_10_15_20.mp4"></video><p>Actual SVGD + GNN–CP autodiff runs. Same 50 robots, starts, proposals, weights and targets. Green stars are shared soft targets; final robot positions are not forced to reach them. Views use the same fixed scale. Robot-pair avoidance remains soft.</p><p><a href="validation.json">Results and validation</a></p></main></body></html>''')
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__':main()
