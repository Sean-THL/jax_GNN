"""Readable SI motion movies and comparative plots for circle-obstacle trials."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/matplotlib_obstacle_trials')
import argparse
import json
import subprocess
from copy import deepcopy
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,FFMpegWriter
from matplotlib.collections import LineCollection,PatchCollection
from matplotlib.patches import Circle


def link_segments(p,circle,radius):
    a,b=np.triu_indices(len(p),1);delta=p[b]-p[a]
    keep=np.linalg.norm(delta,axis=-1)<=radius
    if circle:
        cx,cy,r=circle;center=np.array([cx,cy])
        t=np.clip(np.sum((center-p[a])*delta,axis=-1)/np.maximum(np.sum(delta*delta,axis=-1),1e-12),0,1)
        keep&=np.linalg.norm(p[a]+t[:,None]*delta-center,axis=-1)>r+1e-6
    return np.stack((p[a[keep]],p[b[keep]]),axis=1)


def render(path,fps=15):
    data=json.loads(path.read_text());cfg=data['config'];row=data['summary'];start=np.array(data['start']);goal=np.array(data['goal'])
    positions=np.concatenate((start[None],np.array(data['waypoints'])));dt=cfg['sampling_time'];horizon=(len(positions)-1)*dt
    circle=cfg['circular_obstacles'][0] if cfg['circular_obstacles'] else None
    fig=plt.figure(figsize=(16,10),facecolor='white');fig.subplots_adjust(top=.81,bottom=.13,left=.06,right=.93);grid=fig.add_gridspec(2,2,height_ratios=(2.4,1),hspace=.32,wspace=.22)
    overview=fig.add_subplot(grid[0,0]);zoom=fig.add_subplot(grid[0,1]);cpax=fig.add_subplot(grid[1,0]);degax=fig.add_subplot(grid[1,1])
    name='Circular obstacle + blocked links' if circle else 'No-obstacle baseline'
    if data.get('visualization_kind')=='two_sided_candidate':
        split=data['two_sided_summary'];name=f"Two-sided candidate · {split['robots_routed_top']} above / {split['robots_routed_bottom']} below"
    fig.suptitle(f'{name} | 50 robots | required r = {row["target"]}\nSingle integrator · GNN–CP–autodiff · collision weight 1000',fontsize=18,y=.99)
    status=fig.text(.5,.88,'',ha='center',fontsize=12,color='#a02121')
    policy='Robot collisions: soft cost only (no final robot-pair filter)' if not cfg.get('collision_filter',False) else 'Hard final robot-pair collision filter ON'
    policy_text=fig.text(.5,.925,policy,ha='center',fontsize=10.5,color='#555555')
    disconnect=zoom.text(.5,.03,'',transform=zoom.transAxes,ha='center',color='#a12222',fontsize=11,zorder=10,bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
    artists=[]
    for ax in (overview,zoom):
        ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.15);ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
        if circle:
            cx,cy,r=circle
            ax.add_patch(Circle((cx,cy),r,facecolor='#535968',edgecolor='#303642',zorder=2))
            ax.add_patch(Circle((cx,cy),r+(cfg.get('robot_radius') or .2)+cfg.get('obstacle_margin',.05),fill=False,edgecolor='#c38d24',linestyle='--',lw=1.2))
            ax.text(cx,cy,f'OBSTACLE\nradius {r:g} m',ha='center',va='center',color='white',fontsize=10,zorder=4,clip_on=True)
        ax.scatter(start[:,0],start[:,1],s=18,facecolors='none',edgecolors='#e9a3a3',zorder=1)
        ax.scatter(goal[:,0],goal[:,1],s=25,c='#188451',alpha=.65,zorder=3)
        for i,g in enumerate(goal):ax.text(*g,str(i+1),fontsize=5,color='#146b42',ha='center',va='center',zorder=4,clip_on=True)
        links=LineCollection([],colors='#777777',linewidths=.5,linestyles='dashed',alpha=.5,zorder=2);ax.add_collection(links)
        robots=PatchCollection([Circle(x,.2) for x in start],facecolors='#df332c',edgecolors='white',linewidths=.35,zorder=5);ax.add_collection(robots)
        labels=[ax.text(*p,str(i+1),fontsize=6,color='white',ha='center',va='center',zorder=6,clip_on=True) for i,p in enumerate(start)]
        artists.append((links,robots,labels))
    extent=np.concatenate((start,goal,positions.reshape(-1,2)));lo=extent.min(0)-2;hi=extent.max(0)+2
    if circle:lo=np.minimum(lo,np.array(circle[:2])-circle[2]-1);hi=np.maximum(hi,np.array(circle[:2])+circle[2]+1)
    overview.set_xlim(lo[0],hi[0]);overview.set_ylim(lo[1],hi[1]);overview.set_title('Full route — goals in green',fontsize=12)
    zoom.set_title('Following view — disks show actual 0.2 m body radius',fontsize=12)
    time=np.arange(len(positions))*dt
    cpax.plot(time,data['graphs']['cp_bound'],color='#25529b',label='CP bound: actual graph')
    if circle:cpax.plot(time,data['radius_only_graphs']['cp_bound'],color='#9d731f',ls='--',label='Same motion, links through obstacle allowed')
    cpax.axhline(row['target'],c='#a12222',ls=':',label='Required r')
    baseline=path.with_name(path.name.replace('obstacle','baseline'))
    if circle and baseline.exists():
        base=json.loads(baseline.read_text());cpax.plot(time,base['graphs']['cp_bound'],c='#299677',alpha=.6,lw=1,label='No-obstacle run')
    cpax.set(xlabel='Time (s)',ylabel='Predicted CP lower bound',ylim=(-.5,26),xlim=(0,horizon));cpax.legend(fontsize=8,loc='lower left');cpax.grid(alpha=.2)
    degax.plot(time,data['graphs']['min_degree'],color='#1b8656',label='Minimum hard degree')
    degax.axhline(row['target'],c='#a12222',ls=':',label='Required degree ≥ r');degax.set(xlabel='Time (s)',ylabel='Minimum degree',ylim=(-1,50),xlim=(0,horizon));degax.grid(alpha=.2)
    ccax=degax.twinx();ccax.plot(time,data['graphs']['components'],c='#a351b2',lw=1,label='Connected components');ccax.set_ylabel('Components (1 = connected)',color='#a351b2');ccax.set_ylim(.5,max(3,max(data['graphs']['components'])+1))
    lines,labels=degax.get_legend_handles_labels();ls,lb=ccax.get_legend_handles_labels();degax.legend(lines+ls,labels+lb,fontsize=8,loc='upper right')
    cursors=[ax.axvline(0,c='black',alpha=.4) for ax in (cpax,degax)]
    note=(f'Gray dashed links: distance ≤ 3 m and clear line of sight. Gold ring: required robot-center clearance {circle[2]+(cfg.get('robot_radius') or .2)+cfg.get('obstacle_margin',.05):g} m.' if circle else 'Gray dashed links: distance ≤ 3 m. Green dots: assigned goals. Red disks: robot bodies.')
    fig.text(.5,.018,note+'\nGraphs sampled every 0.05 s. CP coverage under occlusion is unvalidated; exact r is not computed.',ha='center',fontsize=10,color='#555555')
    def update(seconds):
        t=min(float(seconds)/dt,len(positions)-1);k=int(np.floor(t));n=min(k+1,len(positions)-1);fraction=t-k
        p=positions[k]*(1-fraction)+positions[n]*fraction
        segments=link_segments(p,circle,cfg['communication_radius'])
        pair_i,pair_j=np.triu_indices(len(p),1)
        pair_distances=np.linalg.norm(p[pair_i]-p[pair_j],axis=-1)
        overlaps=int((pair_distances<2*(cfg.get('robot_radius') or .2)-1e-9).sum())
        policy_text.set_text(policy+f' | Current body-overlap pairs: {overlaps} | min separation: {pair_distances.min():.2f} m')
        policy_text.set_color('#a12222' if overlaps else '#555555')
        for links,robots,labels in artists:
            links.set_segments(segments);robots.set_paths([Circle(x,.2) for x in p])
            for label,point in zip(labels,p):label.set_position(point)
        # Follow all robots, with enough context to see the obstacle near crossing.
        center=p.mean(0);span=max(8.,float(np.ptp(p,axis=0).max())+2.)
        if circle:
            c=np.array(circle[:2]);r=circle[2]
            lower=np.minimum(p.min(0),c-r);upper=np.maximum(p.max(0),c+r)
            context_center=(lower+upper)/2;context_span=max(8.,float((upper-lower).max())+1.4)
            blend=np.clip((r+7.-np.linalg.norm(p.mean(0)-c))/3.,0.,1.)
            center=center*(1-blend)+context_center*blend;span=span*(1-blend)+context_span*blend
        zoom.set_xlim(center[0]-span/2,center[0]+span/2);zoom.set_ylim(center[1]-span/2,center[1]+span/2)
        for cursor in cursors:cursor.set_xdata([seconds,seconds])
        disconnect.set_text('DISCONNECTED — actual r = 0' if data['graphs']['components'][k]>1 else '')
        label=('ACCEPTED BY CP / OBSTACLE / GRAPH FILTERS'+(' — robot collisions remain a soft cost' if not cfg.get('collision_filter',False) else '')) if row['shown_trajectory']=='accepted' else 'REJECTED DIAGNOSTIC — no feasible trajectory returned'
        if data.get('visualization_kind')=='two_sided_candidate':
            label=('ELIGIBLE' if data['candidate_passes_final_filters'] else 'REJECTED')+' TWO-SIDED CANDIDATE — NOT THE SELECTED PLAN'
        status.set_text(f'{label}\nt = {seconds:.2f} / {horizon:.1f} s   |   sampled CP = {data["graphs"]["cp_bound"][k]}   |   min degree = {data["graphs"]["min_degree"][k]}   |   components = {data["graphs"]["components"][k]}')
    # Preview nearest approach of the group center to the obstacle, rather than an empty endpoint.
    preview=int(np.argmin(np.linalg.norm(positions.mean(1)-np.array(circle[:2]),axis=1))) if circle else len(positions)//2
    update(preview*dt);fig.savefig(path.with_suffix('.png'),dpi=140)
    animation=FuncAnimation(fig,update,frames=np.linspace(0,horizon,int(horizon*fps)+1),interval=1000/fps,blit=False)
    animation.save(str(path.with_suffix('.mp4')),writer=FFMpegWriter(fps=fps,codec='libx264',extra_args=['-crf','21','-pix_fmt','yuv420p']),dpi=100)
    plt.close(fig)


def combine_videos(root):
    videos=[root/f'r{target}_obstacle.mp4' for target in (10,20,25)]
    if not all(path.exists() for path in videos):raise ValueError('combination requires all three obstacle videos')
    listing=root/'comparison_inputs.txt'
    listing.write_text(''.join(f"file '{path.name}'\n" for path in videos))
    subprocess.run(['ffmpeg','-y','-v','error','-f','concat','-safe','0','-i',str(listing),'-c','copy','-movflags','+faststart',str(root/'three_targets.mp4')],check=True)


def render_split_candidates(root):
    from planning.collision_metrics import linear_separation
    output=root/'split_candidates';output.mkdir(exist_ok=True)
    for path in sorted(root.glob('r*_obstacle.json')):
        data=json.loads(path.read_text());candidate=data.get('two_sided_candidate')
        if candidate is None:continue
        clone=deepcopy(data);clone.pop('two_sided_candidate',None)
        clone.update(visualization_kind='two_sided_candidate',source_trial=path.name,
                     candidate_passes_final_filters=candidate['passes_final_filters'],two_sided_summary=candidate['split'],
                     waypoints=candidate['positions'],controls=candidate['controls'],graphs=candidate['graphs'],radius_only_graphs=candidate['radius_only_graphs'])
        collisions=linear_separation(np.asarray(clone['start']),np.asarray(clone['waypoints']),clone['config']['minimum_separation'],robot_radius=clone['config']['robot_radius'])
        clone['collision_metrics']=collisions
        clone['diagnostic_metadata']={k:v for k,v in candidate.items() if k not in ('positions','controls','graphs','radius_only_graphs')}
        reasons=[]
        if min(candidate['graphs']['cp_bound'])<clone['summary']['target']:reasons.append('CP bound below target')
        if min(candidate['graphs']['min_degree'])<clone['summary']['target']:reasons.append('degree below necessary condition')
        if max(candidate['graphs']['components'])>1:reasons.append('disconnected: actual r = 0')
        if collisions['physical_overlap_pairs']:reasons.append('robot overlaps (soft cost only)')
        clone['summary']['failure_reasons']=reasons
        clone['summary'].update(status='diagnostic_candidate',shown_trajectory='candidate only',
            minimum_cp_bound=min(candidate['graphs']['cp_bound']),minimum_degree=min(candidate['graphs']['min_degree']),
            maximum_components=max(candidate['graphs']['components']),physical_overlap_pairs=collisions['physical_overlap_pairs'])
        clone['planner_report']=dict(status='diagnostic_candidate',note='This candidate is not substituted for the planner selection.',
                                    population=candidate['population'],index=candidate['index'],cost=candidate['cost'])
        target=output/path.name;target.write_text(json.dumps(clone)+'\n')
        if not target.with_suffix('.mp4').exists():
            print('Rendering two-sided candidate',target,flush=True);render(target)
    return output


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,default=Path('reports/trials/11-15/single_integrator_obstacle_soft_collision'));parser.add_argument('--all',action='store_true');parser.add_argument('--split-candidates',action='store_true',help='Render archived natural two-sided candidates with eligibility labels');parser.add_argument('--combine',action='store_true',help='Join r=10,20,25 videos sequentially at full resolution');args=parser.parse_args()
    split_root=render_split_candidates(args.root) if args.split_candidates else None
    for path in sorted(args.root.glob('r*_*.json')):
        if 'baseline' in path.name and not args.all:continue
        if path.with_suffix('.mp4').exists():continue
        print('Rendering',path,flush=True);render(path)
    if args.combine:combine_videos(args.root)
    if args.combine and split_root is not None:combine_videos(split_root)

if __name__=='__main__':main()
