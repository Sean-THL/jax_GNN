"""Offline playback HTML, vector snapshots and motion videos from saved trials."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/mpl_corridor')
import argparse
import json
from pathlib import Path
import numpy as np


def publish(directory,video=True,html_only=False,destination=None):
    paths=[directory/f'{name}.json' for name in ('svgd','mppi') if (directory/f'{name}.json').exists()]
    if not paths:paths=[directory/'initial_proposal.json']
    data=[json.loads(p.read_text()) for p in paths]
    # Keep the embedded playback payload small; raw results retain all controls,
    # filter counters and proposal metadata for reproducibility.
    keys=('start','goal','config','parameters','summary','waypoints','controls','graphs','motion','collision_metrics','visualization','field_traversal')
    payload=[{k:d[k] for k in keys if k in d} for d in data]
    for compact,raw in zip(payload,data):
        if 'planner_report' in raw:
            compact['summary']=dict(compact['summary'],cost=raw['planner_report']['cost'],selected_population=raw['planner_report']['selected_population'])
    template=Path(__file__).with_name('corridor_viewer.html').read_text()
    template=template.replace('__STYLE_CODE__',Path(__file__).with_name('corridor_demo.css').read_text())
    template=template.replace('__SCENE_CODE__',Path(__file__).with_name('corridor_scene.js').read_text())
    html_path=Path(destination) if destination is not None else directory/'playback.html'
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
        path=np.concatenate((np.asarray(d['start'])[None],d['waypoints']));goal=np.asarray(d['goal']);u=np.asarray(d['controls'])
        fig=plt.figure(figsize=(16,9),layout='constrained')
        gs=fig.add_gridspec(2,2,height_ratios=[1.8,1]);full=fig.add_subplot(gs[0,0]);zoom=fig.add_subplot(gs[0,1]);chart=fig.add_subplot(gs[1,:])
        fig.suptitle(f"{name.upper()} · narrow passage · {len(goal)} single-integrator robots",fontsize=16,weight='bold')
        plot_items=[]
        for ax,bounds,title in ((full,cfg['workspace_bounds'],'Full route'),(zoom,[-4.7,-2.5,4.7,2.5],'Entrance detail')):
            ax.set(xlim=(bounds[0],bounds[2]),ylim=(bounds[1],bounds[3]),xlabel='x (m)',ylabel='y (m)',title=title,aspect='equal')
            ax.grid(alpha=.12);ax.set_axisbelow(True)
            for x0,y0,x1,y1 in cfg['rectangular_obstacles']:ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor='#8793a3',edgecolor='#536075',zorder=3))
            ax.scatter(goal[:,0],goal[:,1],s=18,c='#17835c',label='Assigned goals',alpha=.65)
            ax.scatter(path[0,:,0],path[0,:,1],s=12,facecolors='none',edgecolors='#bf8585',alpha=.4)
            links=LineCollection([],colors='#707985',linewidths=.65,linestyles='--',alpha=.5,zorder=1);ax.add_collection(links)
            waiting=ax.scatter([],[],s=65,facecolors='none',edgecolors='#ce9a17',linewidths=1.2,zorder=6)
            dots=[];labels=[]
            for i in range(len(goal)):
                dot=Circle(path[0,i],cfg['robot_radius'],facecolor='#dc4141',edgecolor='white',linewidth=.4,zorder=5);ax.add_patch(dot);dots.append(dot)
                if ax is zoom:labels.append(ax.text(*path[0,i],str(i+1),fontsize=7,zorder=7,clip_on=True))
            plot_items.append((ax,links,waiting,dots,labels))
        t=np.arange(len(path))*dt
        chart.plot(t,d['graphs']['cp_bound'],color='#007da8',label='CP prediction')
        chart.plot(t,d['graphs']['min_degree'],color='#8856a7',label='Minimum degree')
        chart.axhline(cfg['required_robustness'],color='#17835c',ls='--',label='Required r (target)')
        cursor=chart.axvline(0,color='#333333',lw=1)
        chart.set(xlabel='Simulation time (s)',ylabel='Sampled metric',xlim=(0,t[-1]));chart.grid(alpha=.15);chart.legend(loc='upper right',ncols=3,frameon=False)
        status=fig.text(.5,.895,'',ha='center',fontsize=10)
        note=f"{d['summary']['status']} · robot radius {cfg['robot_radius']} m · pair separation {cfg['minimum_separation']} m is a soft cost · R = {cfg['communication_radius']} m\nCP prediction on occluded graphs is uncalibrated; exact r is not computed. Yellow rings indicate waiting."
        fig.text(.5,.005,note,ha='center',fontsize=9,color='#555555')
        fig.set_constrained_layout_pads(h_pad=.3,w_pad=.06,hspace=.06,wspace=.06)
        def draw(k):
            p=path[k];edges=np.asarray(d['graphs']['edges'][k],int).reshape(-1,2)
            waiting=(np.linalg.norm(u[min(k,len(u)-1)],axis=-1)<.05)&(np.linalg.norm(p-goal,axis=-1)>.5)
            for ax,links,ring,dots,labels in plot_items:
                links.set_segments(p[edges]);ring.set_offsets(p[waiting])
                for i,dot in enumerate(dots):dot.center=p[i]
                for i,label in enumerate(labels):label.set_position(p[i]+[.08,.09])
            cursor.set_xdata([t[k],t[k]])
            status.set_text(f"t = {t[k]:.2f} / {t[-1]:.2f} s     CP prediction: {d['graphs']['cp_bound'][k]}     min degree: {d['graphs']['min_degree'][k]}     components: {d['graphs']['components'][k]}     waiting: {waiting.sum()}")
        # Capture the peak entrance waiting period, rather than an empty end view.
        crossings=np.asarray(d['motion']['crossed_robots']);k=int(np.argmin(np.abs(crossings-len(goal)/2)))
        draw(k);fig.savefig(directory/f'{name}_snapshot.pdf');fig.savefig(directory/f'{name}_snapshot.png',dpi=180)
        if video:
            writer=FFMpegWriter(fps=20,codec='libx264',extra_args=['-crf','20','-pix_fmt','yuv420p'])
            with writer.saving(fig,str(directory/f'{name}_motion.mp4'),dpi=120):
                for time in np.linspace(0,t[-1],round(t[-1]*20)+1):draw(min(round(time/dt),len(path)-1));writer.grab_frame()
        plt.close(fig)
    print(f'Created {html_path}',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=Path('reports/trials/11-24/corridor_flow'));p.add_argument('--video',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--html-only',action='store_true',help='Refresh interactive playback without rendering figures or movies')
    p.add_argument('--destination',type=Path,help='Write playback HTML to this path while reading the original saved results')
    a=p.parse_args();publish(a.input,a.video,a.html_only,a.destination)


if __name__=='__main__':main()
