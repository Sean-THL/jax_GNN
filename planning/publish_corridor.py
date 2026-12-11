"""Offline playback HTML, vector snapshots and motion videos from saved trials."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/mpl_corridor')
import argparse
import json
from pathlib import Path
import numpy as np


def publish(directory,video=True,html_only=False,destination=None,two_d_only=False,visualization=None,result_names=None):
    if html_only and two_d_only:
        raise ValueError('--html-only and --2d-only are mutually exclusive')
    names=result_names if result_names is not None else ('svgd','mppi')
    if result_names and any(not (directory/f'{name}.json').is_file() for name in names):
        raise FileNotFoundError('a requested result JSON does not exist')
    paths=[directory/f'{name}.json' for name in names if (directory/f'{name}.json').exists()]
    if not paths:paths=[directory/'initial_proposal.json']
    data=[json.loads(p.read_text()) for p in paths]
    # Keep the embedded playback payload small; raw results retain all controls,
    # filter counters and proposal metadata for reproducibility.
    keys=('start','goal','config','parameters','summary','waypoints','controls','graphs','motion','collision_metrics','visualization','field_traversal','task','dispersion','robustness_certificate','coverage_settings','coverage_cost_components')
    payload=[{k:d[k] for k in keys if k in d} for d in data]
    for compact,raw in zip(payload,data):
        if visualization:
            compact['visualization']={**raw.get('visualization',{}),**visualization}
        if 'planner_report' in raw:
            compact['summary']=dict(compact['summary'],cost=raw['planner_report']['cost'],selected_population=raw['planner_report']['selected_population'])
    template=Path(__file__).with_name('corridor_viewer.html').read_text()
    template=template.replace('__STYLE_CODE__',Path(__file__).with_name('corridor_demo.css').read_text())
    template=template.replace('__SCENE_CODE__',Path(__file__).with_name('corridor_scene.js').read_text())
    html_path=Path(destination) if destination is not None else directory/'playback.html'
    if not two_d_only:
        html_path.parent.mkdir(parents=True,exist_ok=True)
        html_path.write_text(template.replace('__CORRIDOR_DATA__',json.dumps(payload).replace('</','<\\/')))
    if html_only:
        print(f'Created {html_path}',flush=True)
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle,Circle
    from matplotlib.animation import FFMpegWriter
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    for d in data:
        name=d['summary']['optimizer'].replace(' ','_');cfg=d['config'];dt=cfg['sampling_time']
        path=np.concatenate((np.asarray(d['start'])[None],d['waypoints']));goal=np.asarray(d.get('task',{}).get('coverage_targets',d['goal']))
        fig=plt.figure(figsize=(16,9),layout='constrained')
        fig.set_facecolor('#f4f6f8')
        gs=fig.add_gridspec(2,1,height_ratios=[3,1]);full=fig.add_subplot(gs[0]);chart=fig.add_subplot(gs[1])
        title=d.get('visualization',{}).get('title','Multi-robot motion')
        fig.suptitle(f"{title} · {name.upper()} · {len(path[0])} robots",fontsize=16,weight='bold')
        plot_items=[]
        colors=plt.colormaps['turbo'](np.linspace(.05,.95,len(path[0])))
        for ax,bounds,title in ((full,cfg['workspace_bounds'],'Position and travelled paths'),):
            ax.set(xlim=(bounds[0],bounds[2]),ylim=(bounds[1],bounds[3]),xlabel='x (m)',ylabel='y (m)',title=title,aspect='equal')
            ax.grid(alpha=.12);ax.set_axisbelow(True)
            for x0,y0,x1,y1 in cfg['rectangular_obstacles']:ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor='#8793a3',edgecolor='#536075',zorder=3))
            for x,y,r in cfg.get('circular_obstacles',[]):ax.add_patch(Circle((x,y),r,facecolor='#8793a3',edgecolor='#536075',zorder=3))
            ax.scatter(goal[:,0],goal[:,1],s=18,c='#17835c',label='Shared targets' if d.get('task',{}).get('coverage_targets') else 'Assigned goals',alpha=.65)
            ax.scatter(path[0,:,0],path[0,:,1],s=12,facecolors='none',edgecolors='#bf8585',alpha=.4)
            links=LineCollection([],colors='#707985',linewidths=.65,linestyles='--',alpha=.5,zorder=1);ax.add_collection(links)
            trails=LineCollection([],colors=colors,linewidths=.9,alpha=.7,zorder=2);ax.add_collection(trails)
            dots=[]
            for i in range(len(path[0])):
                dot=Circle(path[0,i],cfg['robot_radius'],facecolor='#dc4141',edgecolor='white',linewidth=.4,zorder=5);ax.add_patch(dot);dots.append(dot)
            plot_items.append((links,trails,dots))
            ax.legend(loc='upper left',frameon=False)
        t=np.arange(len(path))*dt
        chart.plot(t,d['graphs']['cp_bound'],color='#007da8',label='CP prediction')
        chart.plot(t,d['graphs']['min_degree'],color='#8856a7',label='Minimum degree')
        chart.axhline(cfg['required_robustness'],color='#17835c',ls='--',label='Required r (target)')
        cursor=chart.axvline(0,color='#333333',lw=1)
        chart.set(xlabel='Simulation time (s)',ylabel='Sampled metric',xlim=(0,t[-1]));chart.grid(alpha=.15);chart.legend(loc='upper right',ncols=3,frameon=False)
        status=full.text(.5,1.12,'',transform=full.transAxes,ha='center',fontsize=10)
        note=f"{d['summary']['status']} · body radius {cfg['robot_radius']} m · separation {cfg['minimum_separation']} m (soft cost) · R = {cfg['communication_radius']} m\nCP prediction on occluded graphs is uncalibrated; exact r is not computed. Goals are a soft cost."
        fig.supxlabel(note,fontsize=9,color='#555555')
        fig.set_constrained_layout_pads(h_pad=.3,w_pad=.06,hspace=.06,wspace=.06)
        def draw(k):
            p=path[k];edges=np.asarray(d['graphs']['edges'][k],int).reshape(-1,2)
            for links,trails,dots in plot_items:
                links.set_segments(p[edges]);trails.set_segments(path[:k+1].transpose(1,0,2))
                for i,dot in enumerate(dots):dot.center=p[i]
            cursor.set_xdata([t[k],t[k]])
            status.set_text(f"t = {t[k]:.2f} / {t[-1]:.2f} s     CP prediction: {d['graphs']['cp_bound'][k]}     min degree: {d['graphs']['min_degree'][k]}     components: {d['graphs']['components'][k]}")
        k=len(path)//2
        draw(k);fig.savefig(directory/f'{name}_snapshot.pdf');fig.savefig(directory/f'{name}_snapshot.png',dpi=180)
        if video:
            writer=FFMpegWriter(fps=20,codec='libx264',extra_args=['-crf','20','-pix_fmt','yuv420p'])
            with writer.saving(fig,str(directory/f'{name}_motion.mp4'),dpi=120):
                for time in np.linspace(0,t[-1],round(t[-1]*20)+1):draw(min(round(time/dt),len(path)-1));writer.grab_frame()
        plt.close(fig)
        print(f'Created {directory}/{name}_snapshot.png' + (f' and {directory}/{name}_motion.mp4' if video else ''),flush=True)
    if not two_d_only:print(f'Created {html_path}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=Path('reports/trials/11-24/corridor_flow'));p.add_argument('--video',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--html-only',action='store_true',help='Refresh interactive playback without rendering figures or movies')
    p.add_argument('--2d-only',dest='two_d_only',action='store_true',help='Render top-down figures/video without creating HTML')
    p.add_argument('--destination',type=Path,help='Write playback HTML to this path while reading the original saved results')
    p.add_argument('--version',help='Presentation version label; saved trajectory results remain unchanged')
    p.add_argument('--title',help='Override the interactive presentation title')
    p.add_argument('--persistent-paths',action=argparse.BooleanOptionalAction,default=None,help='Show growing flown paths by default')
    p.add_argument('--results',nargs='+',help='Result JSON stems to include, in selector order; default: svgd mppi')
    a=p.parse_args()
    if a.html_only and a.two_d_only:p.error('--html-only and --2d-only are mutually exclusive')
    visual={key:value for key,value in dict(version=a.version,title=a.title,persistent_paths=a.persistent_paths).items() if value is not None}
    publish(a.input,a.video,a.html_only,a.destination,a.two_d_only,visual,a.results)


if __name__=='__main__':main()
