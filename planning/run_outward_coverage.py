"""Dedicated V7 outward-coverage runner; previous task runners are unchanged."""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
from planning import outward_coverage
from planning.outward_coverage import CoverageConfig
from planning.svgd_cp_planner import PlannerConfig,ConformalGraphScorer
from planning.control_integrator_planner import plan_control_integrator
from planning.run_corridor import graphs  # shared output utility only; no task generation
from planning.robust_growth import trajectory_certificate
from planning.collision_metrics import linear_separation
from planning.obstacles import obstacle_check


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario',type=Path,default=Path('planning/examples/outward_coverage_v7.json'))
    parser.add_argument('--output',type=Path,default=Path('reports/trials/12-07/outward_coverage_v7'))
    parser.add_argument('--particles',type=int);parser.add_argument('--iterations',type=int)
    parser.add_argument('--optimizers',nargs='+',choices=['svgd','mppi'])
    parser.add_argument('--record-particles',action='store_true',help='Save every evaluated population for optimizer visualization; disables restart checkpoints')
    args=parser.parse_args();setup=json.loads(args.scenario.read_text());exp=dict(setup['experiment'])
    if args.particles is not None:exp['particles']=args.particles
    if args.iterations is not None:exp['iterations']=args.iterations
    methods=args.optimizers or setup.get('optimizers',['svgd'])
    if exp['particles']<2 or exp['iterations']<1 or exp['steps']<2:parser.error('invalid coverage budget')
    args.output.mkdir(parents=True,exist_ok=True)
    settings=CoverageConfig(**setup['coverage'])
    sampling=setup.get('sampling',{})
    start,goal,bounds,task=outward_coverage.scene(exp['robots'],exp['seed'],settings,
        sampling.get('initial_radius',1.35),sampling.get('minimum_separation',.26))
    cfg=replace(PlannerConfig(**setup['planner']),dynamics='single_integrator',goal_weight=0.,goal_mask=(),
        spread_weight=0.,fixed_goal=False,collision_filter=False,robust_core=(),adaptive_robust_core=True,
        sampling_time=exp['sampling_time'],required_robustness=exp['required_robustness'],
        workspace_bounds=bounds,circular_obstacles=(),rectangular_obstacles=(),block_communication=True)
    if max(2,2*cfg.required_robustness-1)>len(start):parser.error('too few robots for requested global-r certificate')
    controls,proposal_metadata=outward_coverage.proposals(start,exp['particles'],exp['steps'],cfg,settings,
        sampling.get('maximum_extension',6.),exp['seed'])
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    scorer=ConformalGraphScorer(Path(setup['checkpoint']),Path(setup['calibration']),cfg.cp_coverage,cfg.cp_kind)
    scorer.cache_hard_batches=True;scorer.circular_obstacles=();scorer.rectangular_obstacles=();scorer.block_communication=True
    scorer.checkpoint_signature=hashlib.sha256(Path(setup['checkpoint']).read_bytes()+Path(setup['calibration']).read_bytes()).hexdigest()
    signature=json.dumps(dict(settings=asdict(settings),
        source=hashlib.sha256(Path(outward_coverage.__file__).read_bytes()).hexdigest()),sort_keys=True)
    task_cost=lambda p:outward_coverage.trajectory_cost(p,settings)
    parameters=dict(exp,scenario=str(args.scenario),output=str(args.output),optimizers=methods,motion_mode='coverage',
        scenario_sha256=hashlib.sha256(args.scenario.read_bytes()).hexdigest(),scorer_signature=scorer.checkpoint_signature)
    if args.record_particles:parameters['record_particles']=True
    rows=[]
    for method in methods:
        filename=args.output/f'{method}.json'
        if filename.exists():
            prior=json.loads(filename.read_text())
            if (prior['parameters']!=parameters or prior['coverage_settings']!=json.loads(json.dumps(asdict(settings)))
                    or prior['config']!=json.loads(json.dumps(asdict(cfg))) or prior['task_signature']!=signature):
                raise ValueError('saved settings differ; use a new output directory')
            if args.record_particles and not (args.output/f'{method}_populations.npz').is_file():
                raise ValueError('recorded populations missing; use a new output directory')
            rows.append(prior['summary']);continue
        selected,report=plan_control_integrator(start,goal,controls.copy(),scorer,cfg,exp['iterations'],exp['seed'],
            optimizer=method,mppi_noise=exp.get('mppi_noise',.08),mppi_temperature=exp.get('mppi_temperature',1.),
            checkpoint_path=None if args.record_particles else args.output/f'{method}_restart.npz',
            record_particles=args.record_particles,task_cost=task_cost,task_signature=signature)
        if args.record_particles:
            arrays={key:report.pop(key) for key in ('particle_snapshots','population_costs','population_bounds')}
            np.savez_compressed(args.output/f'{method}_populations.npz',start=start,
                selected=np.asarray(selected) if selected is not None else np.empty((0,*start.shape)),**arrays)
        diagnostic=report.pop('diagnostic_candidate')
        p=np.asarray(selected if selected is not None else diagnostic['positions'] if diagnostic else start+cfg.sampling_time*np.cumsum(controls[0],axis=0))
        u=np.asarray(report['controls'] if selected is not None else diagnostic['controls'] if diagnostic else controls[0])
        dispersion,motion=outward_coverage.metrics(start,p,settings)
        metric=graphs(np.concatenate((start[None],p)),scorer,cfg)
        certificate=trajectory_certificate(start,p,cfg)
        collision=linear_separation(start,p,cfg.minimum_separation,robot_radius=cfg.robot_radius)
        components=outward_coverage.cost_components(p[-1],settings)
        parts={k:np.asarray(v).tolist() for k,v in components.items()}
        row=dict(optimizer=method,status=report['status'],solving_seconds=report['solver_elapsed_seconds'],
            minimum_cp_bound=min(metric['cp_bound']),minimum_degree=min(metric['min_degree']),
            maximum_components=max(metric['components']),certified_r=certificate['certified_r'],
            continuous_robustness_certified=certificate['passes'],
            physical_overlap_pairs=collision['physical_overlap_pairs'],minimum_separation_m=collision['minimum_continuous_separation_m'],
            goal_mean_error_m=motion['goal_mean_error_m'],final_arrived_robots=motion['arrived_robots'][-1],
            accepted_candidates=report['passing_candidates'],shown_trajectory='accepted selection' if selected is not None else 'rejected diagnostic',
            initial_area_m2=dispersion['initial_area_m2'],final_area_m2=dispersion['final_area_m2'],
            initial_diameter_m=dispersion['initial_diameter_m'],final_diameter_m=dispersion['final_diameter_m'],
            robots_with_positive_radial_gain=dispersion['robots_with_positive_radial_gain'],
            robots_above_01m=dispersion['robots_above_01m'],min_radial_gain_m=dispersion['final_min_radial_gain_m'],
            median_radial_gain_m=dispersion['final_median_radial_gain_m'],
            changed_nearest_target_count=dispersion['changed_nearest_target_count'])
        payload=dict(start=start.tolist(),goal=goal.tolist(),waypoints=p.tolist(),controls=u.tolist(),
            config=asdict(cfg),parameters=parameters,coverage_settings=asdict(settings),coverage_cost_components=parts,
            task=task,visualization=setup['visualization'],summary=row,graphs=metric,motion=motion,dispersion=dispersion,
            collision_metrics=collision,robustness_certificate=certificate,obstacle_check=obstacle_check(start,p,cfg),
            planner_report=report,initial_proposal_metadata=proposal_metadata,task_signature=signature,
            checkpoint=setup['checkpoint'],calibration=setup['calibration'],
            warning='Every robot has the same shared coverage cost. No leader/follower masks, fixed per-robot destinations or fixed core identities. Pair collisions remain soft; CP predictions differ from the separate continuous global-r certificate. Best tested weighted-cost result, not a global coverage optimum.')
        filename.write_text(json.dumps(payload));rows.append(row)
        (args.output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
        print(json.dumps(row),flush=True)


if __name__=='__main__':main()
