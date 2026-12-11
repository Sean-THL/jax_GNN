"""Matplotlib playback for saved and newly planned SI experiments."""
import os

import numpy as np


def visualize(result,output,show=True):
    import matplotlib
    gui=show and bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
    matplotlib.use('TkAgg' if gui else 'Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle,Rectangle
    from matplotlib.collections import LineCollection
    from matplotlib.widgets import Slider,Button
    from matplotlib.animation import FuncAnimation
    cfg=result['config'];start=np.array(result['start']);goal=np.array(result['goal']);raw=result.get('waypoints')
    path=None if raw is None else np.concatenate([start[None],np.array(raw)])
    fig,ax=plt.subplots(figsize=(13,6),facecolor='#f7f8fa');fig.subplots_adjust(top=.76,bottom=.22)
    ax.set_facecolor('white');ax.grid(alpha=.18);ax.set_aspect('equal');ax.set_xlabel('x (m)');ax.set_ylabel('y (m)')
    bounds=cfg['workspace_bounds'];ax.set_xlim(bounds[0],bounds[2]);ax.set_ylim(bounds[1],bounds[3])
    for x,y,r in cfg['circular_obstacles']:ax.add_patch(Circle((x,y),r,color='#64748b',alpha=.9))
    for x,y,x1,y1 in cfg['rectangular_obstacles']:ax.add_patch(Rectangle((x,y),x1-x,y1-y,color='#64748b',alpha=.9))
    ax.scatter(*start.T,s=30,facecolors='none',edgecolors='#2563eb',label='Starts',zorder=3)
    ax.scatter(*goal.T,s=32,c='#16a34a',marker='x',label='Assigned goals',zorder=3)
    robots=ax.scatter(*start.T,s=25,c=np.arange(len(start)),cmap='turbo',label='Robots',zorder=5)
    lines=LineCollection([],colors='#475569',linestyles='dashed',alpha=.35,linewidths=.6);ax.add_collection(lines)
    trails=LineCollection([],cmap='turbo',linewidths=1.2,alpha=.65);trails.set_array(np.arange(len(start)));ax.add_collection(trails)
    status=result['display_status'];fig.suptitle(status,fontsize=13,fontweight='bold',color='#b91c1c' if path is None else '#164e63',y=.96)
    text=fig.text(.5,.86,'',ha='center',fontsize=10)
    pair_label='hard robot-pair filter' if cfg['collision_filter'] else 'soft robot-pair avoidance'
    fig.text(.5,.035,f"SI dynamics • SVGD + GNN–CP {cfg['cp_gradient']} • R = {cfg['communication_radius']:g} m • soft goals • {pair_label}\nCP passing is not a proof of actual robustness along the selected trajectory.",ha='center',fontsize=9,color='#475569')
    ax.legend(loc='upper left',fontsize=8,ncol=3)
    if path is None:
        text.set_text(result.get('precheck_reason','No candidate passed the final filter within this search budget.\nNo accepted trajectory is available to animate.'))
        ax.text(.5,.5,'NO ACCEPTED MOTION',transform=ax.transAxes,ha='center',fontsize=15,color='#b91c1c',bbox=dict(facecolor='white',alpha=.9,edgecolor='none'))
        animation=None
    else:
        metric=result['graphs'];dt=cfg['sampling_time'];state={'playing':False}
        slider=Slider(fig.add_axes([.28,.12,.56,.035]),'Step',0,len(path)-1,valinit=0,valstep=1)
        button=Button(fig.add_axes([.08,.105,.09,.055]),'Play / pause')
        def draw(value):
            k=int(value);p=path[k];robots.set_offsets(p)
            trails.set_segments([path[:k+1,i] for i in range(len(start))])
            edges=np.array(metric['edges'][k],dtype=int).reshape(-1,2);lines.set_segments(p[edges])
            text.set_text(f't = {k*dt:.2f} / {(len(path)-1)*dt:.2f} s   |   CP lower bound = {metric["cp_bound"][k]}   |   min degree = {metric["min_degree"][k]}   |   required r = {cfg["required_robustness"]}\nSolver: {result["solving_seconds"]:.2f} s   |   goals reached at end: {result["arrived_robots"]}/{len(start)}\nPhysical overlap pairs (whole plan): {result["collision_metrics"]["physical_overlap_pairs"]}')
            fig.canvas.draw_idle()
        slider.on_changed(draw);button.on_clicked(lambda _:state.update(playing=not state['playing']))
        def tick(_):
            if state['playing']:slider.set_val((int(slider.val)+1)%len(path))
        animation=FuncAnimation(fig,tick,interval=50,cache_frame_data=False) if gui else None
        slider.set_val(len(path)-1);fig.savefig(output/'experiment.png',dpi=180);slider.set_val(0)
    if path is None:fig.savefig(output/'experiment.png',dpi=180)
    if gui:plt.show()
    else:
        if show:print('No graphical display detected; saved experiment.png. Use --replay on your desktop to open the Matplotlib window.')
        plt.close(fig)
    return animation
