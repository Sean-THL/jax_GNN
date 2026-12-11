"""Paper-style network-spreading panels from an accepted recorded SI plan."""
from pathlib import Path
import argparse,hashlib,json,os
import numpy as np
os.environ.setdefault('MPLCONFIGDIR','/tmp/spread-robustness-figure')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import cairosvg
from planning.robustness_milp import robustness_bounds
from planning.robust_growth import trajectory_certificate
from planning.svgd_cp_planner import PlannerConfig

BLUE='#2478aa';GRAY='#667785';AMBER='#d0872c';GREEN='#238164';PURPLE='#7959a6';INK='#203746'


def support(p,radius):
    delta=p[:,None]-p[None,:];distance=np.sqrt(np.sum(delta*delta,axis=-1))
    a=distance<=radius;np.fill_diagonal(a,False)
    return a,distance


def spread_indices(areas):
    a=np.asarray(areas);gain=a[-1]-a[0]
    if gain<=0:raise ValueError('selected plan has no net area expansion')
    indices=[0]
    for fraction in [1/3,2/3]:
        available=np.flatnonzero((a>=a[0]+fraction*gain)&(np.arange(len(a))>indices[-1]))
        if not len(available):raise ValueError('cannot select distinct spreading phases')
        indices.append(int(available[0]))
    indices.append(len(a)-1)
    if len(set(indices))!=4:raise ValueError('spreading phases coincide')
    return indices


def save(fig,stem):
    # All plotted geometry is within fixed limits; redundant clipping can be
    # disabled without removing visible lines, for portable vector delivery.
    for artist in fig.findobj():
        if hasattr(artist,'set_clip_on'):artist.set_clip_on(False)
    fig.savefig(stem.with_suffix('.png'),dpi=300,facecolor='white')
    fig.savefig(stem.with_name(stem.name+'.editable.svg'),facecolor='white')
    with plt.rc_context({'svg.fonttype':'path'}):fig.savefig(stem.with_suffix('.svg'),facecolor='white')
    cairosvg.svg2pdf(url=str(stem.with_suffix('.svg')),write_to=str(stem.with_suffix('.pdf')))
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=Path('reports/trials/12-08/spread_25robots_F2_paper/svgd.json'))
    parser.add_argument('--output',type=Path,default=Path('reports/figures/12-08/spread_25robots_F2'))
    parser.add_argument('--milp-seconds',type=float,default=30.)
    args=parser.parse_args();d=json.loads(args.input.read_text());out=args.output;out.mkdir(parents=True,exist_ok=True)
    if d['summary']['status']!='feasible':raise ValueError('no accepted plan to present')
    cfg=PlannerConfig(**d['config']);path=np.concatenate((np.asarray(d['start'])[None],d['waypoints']))
    cert=trajectory_certificate(np.asarray(d['start']),np.asarray(d['waypoints']),cfg)
    if not cert['passes']:raise ValueError('continuous requested-r certificate failed on saved plan')
    fault_budget=(cfg.required_robustness-1)//2
    if 2*fault_budget+1!=cfg.required_robustness:raise ValueError('F annotation requires odd required r = 2F+1')
    indices=spread_indices(d['dispersion']['hull_area_m2']);source_hash=hashlib.sha256(args.input.read_bytes()).hexdigest()
    cache=out/'snapshot_analysis.json'
    if cache.exists():
        analysis=json.loads(cache.read_text())
        if analysis['source_sha256']!=source_hash or analysis['indices']!=indices:raise ValueError('analysis source changed; use a new output folder')
    else:
        rows=[]
        for step in indices:
            a,dist=support(path[step],cfg.communication_radius)
            result=robustness_bounds(a,time_limit=args.milp_seconds)
            rows.append(dict(step=step,time_s=step*cfg.sampling_time,robustness=result,
                cp_prediction=d['graphs']['cp_bound'][step],minimum_degree=int(a.sum(1).min()),
                diameter_m=float(dist.max()),area_m2=d['dispersion']['hull_area_m2'][step],edges=int(a.sum()//2)))
            print('Snapshot',step,json.dumps(rows[-1]),flush=True)
        analysis=dict(source=str(args.input),source_sha256=source_hash,indices=indices,snapshots=rows,
            continuous_certificate=cert,required_r=cfg.required_robustness,F=fault_budget,robots=len(path[0]),
            communication_radius_m=cfg.communication_radius,near_range_threshold_m=.85*cfg.communication_radius,
            source_sha256_by_file={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in ['planning/robustness_milp.py','visualization/publish_spread_robustness.py']})
        cache.write_text(json.dumps(analysis,indent=2)+'\n')
    for face in Path(__file__).with_name('figure_assets').joinpath('fonts').glob('*.ttf'):font_manager.fontManager.addfont(face)
    plt.rcParams.update({'font.family':'Open Sans','font.size':7.5,'text.color':INK,'axes.labelcolor':INK,'axes.edgecolor':'#77858e',
        'axes.linewidth':.55,'xtick.color':'#667785','ytick.color':'#667785','xtick.labelsize':6.6,'ytick.labelsize':6.6,
        'axes.labelsize':7.5,'axes.titlesize':8.3,'axes.titleweight':'bold','svg.fonttype':'none','pdf.fonttype':42})
    half=np.ceil((np.abs(path[indices]).max()+.35)*2)/2
    fig,axes=plt.subplots(1,4,figsize=(7.2,2.85),sharex=True,sharey=True)
    fig.subplots_adjust(left=.065,right=.99,top=.78,bottom=.38,wspace=.22)
    fig.suptitle(f'{len(path[0])} Robots   |   F = {fault_budget}   |   Required r ≥ {cfg.required_robustness}   |   R = {cfg.communication_radius:g} m',y=.985,fontsize=9,fontweight='bold')
    titles=['Initial Network','Early Spread','Wider Spread','Final Spread']
    for k,(ax,step,row,title) in enumerate(zip(axes,indices,analysis['snapshots'],titles)):
        p=path[step];a,dist=support(p,cfg.communication_radius);i,j=np.nonzero(np.triu(a,1));pairs=np.stack((i,j),axis=1)
        near=dist[i,j]>=.85*cfg.communication_radius
        ax.add_collection(LineCollection(p[pairs[~near]],colors=GRAY,linestyles='--',linewidths=.35,alpha=.42,zorder=1))
        ax.add_collection(LineCollection(p[pairs[near]],colors=AMBER,linestyles='--',linewidths=.45,alpha=.8,zorder=2))
        ax.scatter(*p.T,s=13,facecolors=BLUE,edgecolors='white',linewidths=.25,zorder=3)
        ax.set(xlim=(-half,half),ylim=(-half,half),aspect='equal',xlabel='x [m]')
        ax.set_title(f'{title}\nt = {row["time_s"]:.2f} s',pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3));ax.tick_params(length=2,width=.5)
        ax.text(.03,.035,f'({chr(97+k)})',transform=ax.transAxes,fontsize=7.5)
        rr=row['robustness'];label=f'r = {rr["robustness"]}' if rr['exact'] else f'r ∈ [{rr["lower_bound"]}, {rr["upper_bound"]}]'
        ax.text(.5,-.37,f'{label}   |   CP = {row["cp_prediction"]}\nMin degree = {row["minimum_degree"]}   |   D = {row["diameter_m"]:.2f} m',
            transform=ax.transAxes,ha='center',va='top',fontsize=6.7,color=GREEN,linespacing=1.65)
    axes[0].set_ylabel('y [m]')
    handles=[Line2D([],[],marker='o',color=BLUE,ls='',markersize=4,label='Robots'),Line2D([],[],color=GRAY,ls='--',lw=.6,label='Communication Links'),
        Line2D([],[],color=AMBER,ls='--',lw=.8,label=f'Near-Range Links (d ≥ {cfg.communication_radius*.85:g} m)')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.53,.014),ncol=3,frameon=False,fontsize=6.8,handlelength=2)
    save(fig,out/'network_spread')
    # Companion trace preserves physical-time ordering; exact r is shown only
    # at independently checked snapshots, never interpolated between them.
    cp=np.asarray(d['graphs']['cp_bound']);degree=np.asarray(d['graphs']['min_degree']);diameter=np.asarray(d['dispersion']['diameter_m'])
    fig,ax=plt.subplots(figsize=(7.2,3.0),layout='constrained')
    ax.plot(diameter,degree,color=GRAY,lw=1.1,alpha=.8,label='Minimum Degree')
    ax.plot(diameter,cp,color=BLUE,lw=1.7,label='Sampled CP Prediction')
    ax.axhline(cfg.required_robustness,color=AMBER,ls='--',lw=1.2,label=f'Required r = {cfg.required_robustness} (F = {fault_budget})')
    for k,row in enumerate(analysis['snapshots']):
        rr=row['robustness'];x=row['diameter_m']
        if rr['exact']:ax.scatter([x],[rr['robustness']],s=32,color=PURPLE,zorder=5,label='Exact r at Shown Snapshots' if k==0 else None)
        else:ax.errorbar([x],[(rr['lower_bound']+rr['upper_bound'])/2],yerr=[(rr['upper_bound']-rr['lower_bound'])/2],fmt='o',color=PURPLE,capsize=3)
        ax.annotate(f'({chr(97+k)})',(x,rr['robustness'] if rr['exact'] else rr['upper_bound']),xytext=(5,7),textcoords='offset points',fontsize=7,color=PURPLE)
    ax.set(xlabel='Swarm Diameter [m]',ylabel='Robustness / Degree',ylim=(0,len(path[0])+1))
    ax.grid(alpha=.15);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False,fontsize=7,loc='upper right')
    save(fig,out/'robustness_vs_spread')
    collision=d['summary']['physical_overlap_pairs']
    caption=(f'{len(path[0])} single-integrator robots spread from a compact initial network while the required robustness r ≥ {cfg.required_robustness} (F = {fault_budget}) is enforced. '
        'All panels use the same spatial scale. Blue markers show robot positions; dashed gray/orange lines are present communication edges within R=3 m, with orange marking distances at least 85% of R. '
        'The four states are the start, the first states reaching one-third and two-thirds of net convex-hull-area growth, and the terminal state. '
        'Snapshot r values are exact only when the independent graph analysis proves matching lower/upper bounds; otherwise the proven interval is shown. '
        'CP is the separate hard-graph GNN–CP prediction. No attacks or designated malicious robots are simulated. '
        f'Pair avoidance is soft; {collision} distinct body-overlap pairs occur over the accepted trajectory. Node marker size is graphical, not a scaled collision footprint.')
    lines=['# Spreading network: 25 robots, F=2','',caption,'','## Snapshot values','','| Panel | Time [s] | r / proven interval | CP prediction | Min degree | Diameter [m] | Area [m²] |','|---|---:|---|---:|---:|---:|---:|']
    for k,row in enumerate(analysis['snapshots']):
        rr=row['robustness'];value=str(rr['robustness']) if rr['exact'] else f"[{rr['lower_bound']}, {rr['upper_bound']}]"
        lines.append(f"| ({chr(97+k)}) | {row['time_s']:.2f} | {value} | {row['cp_prediction']} | {row['minimum_degree']} | {row['diameter_m']:.2f} | {row['area_m2']:.2f} |")
    lines+=['','## Interpretation','',
        'F=2 sets the design requirement r≥5; it does not force the initial graph to have exactly r=5. The complete initial 25-node graph is 13-robust. The required r is certified continuously over all 320 SI intervals using the existing clique-growth construction; exact snapshot values are separate offline checks.',
        '', 'The MILP uses disjoint, nonempty membership vectors x,y and minimizes rho subject to degree_i*x_i − Σ_j A_ij*x_j ≤ rho and the analogous y constraints. This equals the minimum over subset pairs of their maximum external-neighbor reachability. Exactness requires optimal solver bounds or a matching independent certificate/upper bound. The new postprocessor is checked against independent exhaustive enumeration on small graphs. It does not change planner gradients or acceptance.',
        '', f"Original start-to-goal dynamics and soft costs come from `{args.input}`. The new setup uses SI, 100 particles, 10 updates, 320 × 0.05 s, R=3 m, collision weight 1000, path weight zero, robot radius 0.10 m and soft separation threshold 0.25 m. Shared coverage targets are outside the network close-up. The shown plan is best among tested passing candidates, not a globally maximum-spread proof.",
        '', '## Reproduce','','```bash',
        'JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_outward_coverage \\',
        '  --scenario examples/spread_25robots_F2_paper.json \\',
        '  --output reports/trials/12-08/spread_25robots_F2_paper',
        'JAX_PLATFORMS=cpu .venv/bin/python -m visualization.publish_spread_robustness','```',
        '', 'PNG, editable SVG, outlined SVG and PDF exports are included for both the network panels and the companion metric plot. `snapshot_analysis.json` stores independent bounds, subset witnesses and provenance. Original V7/V8 scenes are preserved.']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Created',out/'network_spread.png',flush=True)


if __name__=='__main__':main()
