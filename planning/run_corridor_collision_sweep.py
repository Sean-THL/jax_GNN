"""Matched CUDA V1 SI trials: collision weights, path cost disabled, soft goals.

Run from jax_GNN: JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor_collision_sweep
Each case is checkpointed and stored separately. Re-running reuses identical
completed cases; mismatched configurations or code require a new output folder.
"""
from dataclasses import asdict,replace
import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path
import numpy as np
from planning.corridor import scene,flow_controls,motion_metrics
from planning.svgd_cp_planner import PlannerConfig,ConformalGraphScorer
from planning.control_integrator_planner import plan_control_integrator
from planning.collision_metrics import linear_separation
from planning.obstacles import obstacle_check
from planning.run_corridor import graphs

SOURCE_FILES=('planning/corridor.py','planning/control_integrator_planner.py','planning/svgd_cp_planner.py',
    'planning/connectivity.py','planning/obstacles.py','planning/rectangles.py','planning/collision_metrics.py',
    'planning/run_corridor_collision_sweep.py')


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def canonical(x):return json.loads(json.dumps(x))


def write_reports(output,rows,weights,seeds,setup):
    rows=sorted(rows,key=lambda r:(r['collision_weight'],r['seed']))
    (output/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
    if rows:
        with (output/'summary.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    aggregates=[]
    for weight in weights:
        group=[r for r in rows if r['collision_weight']==weight];valid=[r for r in group if r['status']=='feasible']
        aggregates.append(dict(collision_weight=weight,completed=len(group),requested=len(seeds),feasible=len(valid),
            zero_body_overlap_runs=sum(r['physical_overlap_pairs']==0 for r in valid),
            mean_body_overlap_pairs=float(np.mean([r['physical_overlap_pairs'] for r in valid])) if valid else None,
            min_body_overlap_pairs=min((r['physical_overlap_pairs'] for r in valid),default=None),
            max_body_overlap_pairs=max((r['physical_overlap_pairs'] for r in valid),default=None),
            mean_goal_error_m=float(np.mean([r['goal_mean_error_m'] for r in valid])) if valid else None,
            mean_arrived_robots=float(np.mean([r['final_arrived_robots'] for r in valid])) if valid else None,
            mean_solving_seconds=float(np.mean([r['solving_seconds'] for r in group])) if group else None))
    (output/'aggregate.json').write_text(json.dumps(aggregates,indent=2)+'\n')
    lines=['# V1 narrow corridor: no path cost, soft pair avoidance','',
        f'Completed {len(rows)} / {len(weights)*len(seeds)} trials. Weights: {weights}; seeds: {seeds}.',
        '', '50 single-integrator robots; one 0.80 m passage; R = 3 m; required r = 10; 100 joint candidates; 10 SVGD updates; 320 × 0.05 s = 16 s; GNN–CP autodiff; hard SI speed bound 3 m/s.',
        '', '`path_weight=0`, `collision_filter=false`, `fixed_goal=false`. Robot-pair avoidance and terminal goals are soft. Hard CP, necessary graph, wall-clearance and workspace checks remain active. Historical configurations and demos are preserved.',
        '', 'Body radius is 0.10 m. Body overlaps mean center distance below 0.20 m; the soft penalty threshold is 0.25 m. Both counts are distinct pairs that violate at any time, including motion between waypoints. Passing does not imply collision-free motion or goal arrival. Arrived means terminal error < 0.5 m.',
        '', '## Per-run results','',
        '| Weight | Seed | Status | Min CP | Overlap pairs | Pairs <0.25 m | Min separation [m] | Arrived /50 | Goal error [m] | Solve [s] | Selected update |',
        '|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['collision_weight']:g} | {r['seed']} | {r['status']} | {r['minimum_cp_bound']} | {r['physical_overlap_pairs']} | {r['violating_pairs']} | {r['minimum_separation_m']:.4f} | {r['final_arrived_robots']} | {r['goal_mean_error_m']:.4f} | {r['solving_seconds']:.1f} | {r['selected_population']} |")
    lines+=['','## Across seeds','','| Weight | Completed | Feasible | Zero-overlap runs | Mean overlap pairs | Range | Mean arrived /50 | Mean goal error [m] |','|---:|---:|---:|---:|---:|---|---:|---:|']
    for a in aggregates:
        if a['feasible']:
            lines.append(f"| {a['collision_weight']:g} | {a['completed']}/{a['requested']} | {a['feasible']} | {a['zero_body_overlap_runs']} | {a['mean_body_overlap_pairs']:.1f} | {a['min_body_overlap_pairs']}–{a['max_body_overlap_pairs']} | {a['mean_arrived_robots']:.1f} | {a['mean_goal_error_m']:.4f} |")
        else:lines.append(f"| {a['collision_weight']:g} | {a['completed']}/{a['requested']} | 0 | 0 | — | — | — | — |")
    complete=len(rows)==len(weights)*len(seeds)
    if complete:
        candidates=[a for a in aggregates if a['feasible']==len(seeds)]
        if candidates:
            best=min(candidates,key=lambda a:(-a['zero_body_overlap_runs'],a['mean_body_overlap_pairs'],a['mean_goal_error_m']))
            lines+=['',f"Among weights feasible for all seeds, weight {best['collision_weight']:g} has the best tested ranking by zero-overlap runs, then mean body-overlap pairs, then mean goal error. This is a three-seed observation, not a safety guarantee."]
    lines+=['','## Matching and interpretation','',
        'For a given seed, every weight uses identical starts, goal assignments and initial controls (SHA256 recorded in each case). Seeds vary the scene jitter, assignments and proposal timing noise. Only the collision weight changes within a seed. Seed inputs are saved once in `inputs_seed_*.npz`.',
        '', 'Costs with different weights are different objectives, so their total values are not directly comparable. Collision counts, continuous minimum separation, arrival, CP and acceptance are reported separately. Initial proposals are included in selection; selected update 0 means the best passing proposal was retained.',
        '', 'Solver seconds include compilation, optimization and candidate acceptance; scorer setup, post-run metrics and rendering are excluded. Shared GPU/CPU load can affect timing. No exact global-r certificate is applied in this obstacle corridor; CP is a prediction and graph checks are necessary only. CP coverage on occluded graphs has not been validated.',
        '', 'The older collision-weight studies used different geometry, robustness levels, dynamics, robot radii or budgets. This reruns the requested V1 setup with no path cost, rather than treating older numbers as matched baselines.',
        '', '## Where the costs are defined','',
        '- `planning/svgd_cp_planner.py::PlannerConfig`: weight and flag fields.',
        '- `planning/svgd_cp_planner.py::_smooth_cost_single`: goal, path, robot-pair collision and soft-degree terms. Pair cost is collision_weight × sum over states and ordered nonself pairs of max(0.25 − distance, 0)² / [N(N−1)]. Path cost is path_weight × mean squared waypoint displacement; its weight is zero here.',
        '- `planning/control_integrator_planner.py::control_objective`: SI/DI rollout, physical-speed soft penalty, terminal velocity, control effort, optional control-rate and task terms. Control effort (0.01) and terminal velocity (2) remain active; path_weight=0 does not disable them.',
        '- `planning/svgd_cp_planner.py::make_smooth_cp_value_and_grad`: differentiable expected-class GNN–CP shortfall penalty used by autodiff.',
        '- `planning/svgd_cp_planner.py::cp_cost`: discrete hard-graph CP bounds; these feed final acceptance in this study.',
        '- `planning/obstacles.py::obstacle_cost` and `planning/rectangles.py::wall_cost`: obstacle/workspace soft costs.',
        '- `planning/control_integrator_planner.py::plan_control_integrator`: hard acceptance and cheapest passing archive selection.',
        '- `planning/examples/v1_no_path_collision_sweep.json`: new study defaults. Earlier configs keep their historical weights.',
        '', '## Reproduce','', '```bash',
        'JAX_PLATFORMS=cuda .venv/bin/python -m planning.run_corridor_collision_sweep',
        '```', '', 'A case is saved in `weight_WEIGHT/seed_SEED/svgd.json`, with its own restart checkpoint. Re-running reuses exact matching completed cases and resumes unfinished checkpoints. Use a new output directory if source, model or settings change.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenario',type=Path,default=Path('planning/examples/v1_no_path_collision_sweep.json'))
    parser.add_argument('--output',type=Path,default=Path('reports/trials/12-07/v1_no_path_collision_sweep'))
    parser.add_argument('--weights',type=float,nargs='+');parser.add_argument('--seeds',type=int,nargs='+')
    args=parser.parse_args();setup=json.loads(args.scenario.read_text());exp=setup['experiment']
    weights=args.weights or setup['study']['collision_weights'];seeds=args.seeds or setup['study']['seeds']
    if len(set(weights))!=len(weights) or not all(np.isfinite(w) and w>=0 for w in weights):parser.error('weights must be unique, finite and nonnegative')
    if len(set(seeds))!=len(seeds):parser.error('seeds must be unique')
    base=PlannerConfig(**setup['planner'])
    if base.path_weight!=0 or base.collision_filter or base.fixed_goal or base.dynamics!='single_integrator':
        parser.error('this study requires SI, path_weight=0 and soft pair/goal constraints')
    if base.cp_gradient!='autodiff':parser.error('this study uses GNN–CP autodiff')
    args.output.mkdir(parents=True,exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');logger=logging.getLogger(__name__)
    provenance=dict(source_sha256={p:digest(p) for p in SOURCE_FILES},scenario_sha256=digest(args.scenario),
        checkpoint_sha256=digest(setup['checkpoint']),calibration_sha256=digest(setup['calibration']))
    manifest=dict(scenario=str(args.scenario),weights=weights,seeds=seeds,experiment=exp,provenance=provenance)
    manifest_path=args.output/'study_plan.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=canonical(manifest):raise ValueError('study plan changed; choose a new output')
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
    scorer=ConformalGraphScorer(Path(setup['checkpoint']),Path(setup['calibration']),base.cp_coverage,base.cp_kind)
    scorer.cache_hard_batches=True;scorer.checkpoint_signature=hashlib.sha256(Path(setup['checkpoint']).read_bytes()+Path(setup['calibration']).read_bytes()).hexdigest()
    rows=[]
    for seed in seeds:
        start,goal,walls,bounds=scene(exp['robots'],exp['corridor_width'],seed)
        seed_cfg=replace(base,rectangular_obstacles=walls,circular_obstacles=(),workspace_bounds=bounds,block_communication=True,
            sampling_time=exp['sampling_time'],required_robustness=exp['required_robustness'])
        controls,timing=flow_controls(start,goal,exp['particles'],exp['steps'],seed_cfg,exp['corridor_width'],seed)
        input_sha=hashlib.sha256(start.tobytes()+goal.tobytes()+controls.tobytes()).hexdigest()
        inputs=args.output/f'inputs_seed_{seed}.npz'
        if not inputs.exists():np.savez_compressed(inputs,start=start,goal=goal,controls=controls)
        for weight in weights:
            case=args.output/f'weight_{weight:g}'/f'seed_{seed}';case.mkdir(parents=True,exist_ok=True)
            result=case/'svgd.json';cfg=replace(seed_cfg,collision_weight=float(weight))
            parameters=dict(exp,seed=seed,collision_weight=float(weight),scenario=str(args.scenario),output=str(case),optimizers=['svgd'])
            if result.exists():
                previous=json.loads(result.read_text())
                if previous['parameters']!=canonical(parameters) or previous['config']!=canonical(asdict(cfg)) or previous['provenance']!=provenance or previous['initial_inputs_sha256']!=input_sha:
                    raise ValueError(f'cached configuration differs: {case}')
                rows.append(previous['summary']);write_reports(args.output,rows,weights,seeds,setup);continue
            logger.info('CASE seed=%d collision_weight=%g (%d/%d)',seed,weight,len(rows)+1,len(weights)*len(seeds))
            selected,report=plan_control_integrator(start,goal,controls.copy(),scorer,cfg,exp['iterations'],seed,
                optimizer='svgd',checkpoint_path=case/'svgd_restart.npz')
            diagnostic=report.pop('diagnostic_candidate')
            path=np.asarray(selected if selected is not None else diagnostic['positions'] if diagnostic else start+cfg.sampling_time*np.cumsum(controls[0],axis=0))
            u=np.asarray(report['controls'] if selected is not None else diagnostic['controls'] if diagnostic else controls[0])
            metric=graphs(np.concatenate((start[None],path)),scorer,cfg)
            collision=linear_separation(start,path,cfg.minimum_separation,robot_radius=cfg.robot_radius)
            motion=motion_metrics(start,goal,path,u,cfg.sampling_time)
            residual=float(np.max(np.abs(np.diff(np.concatenate((start[None],path)),axis=0)-cfg.sampling_time*u)))
            max_speed=float(np.linalg.norm(u,axis=-1).max())
            if residual>1e-4 or max_speed>cfg.maximum_speed+1e-5:raise ValueError('saved SI rollout validation failed')
            row=dict(collision_weight=float(weight),seed=seed,optimizer='svgd',status=report['status'],
                physical_overlap_pairs=collision['physical_overlap_pairs'],violating_pairs=collision['violating_pairs'],
                minimum_separation_m=collision['minimum_continuous_separation_m'],minimum_cp_bound=min(metric['cp_bound']),
                minimum_degree=min(metric['min_degree']),maximum_components=max(metric['components']),
                final_arrived_robots=motion['arrived_robots'][-1],goal_mean_error_m=motion['goal_mean_error_m'],
                solving_seconds=report['solver_elapsed_seconds'],selected_population=report['selected_population'],selected_particle=report['index'],
                accepted_candidates=report['passing_candidates'],shown_trajectory='accepted selection' if selected is not None else 'rejected diagnostic')
            payload=dict(start=start.tolist(),goal=goal.tolist(),config=asdict(cfg),parameters=parameters,provenance=provenance,
                initial_inputs_sha256=input_sha,initial_proposal_timing=timing,checkpoint=setup['checkpoint'],calibration=setup['calibration'],
                waypoints=path.tolist(),controls=u.tolist(),summary=row,graphs=metric,motion=motion,collision_metrics=collision,
                obstacle_check=obstacle_check(start,path,cfg),planner_report=report,visualization=setup['visualization'],
                validation=dict(maximum_rollout_residual_m=residual,maximum_velocity_mps=max_speed),
                warning='Robot-pair avoidance and goals are soft; CP/necessary graph/wall/workspace acceptance retained. CP coverage on occluded graphs is unvalidated. One-shot SI planning.')
            temporary=result.with_suffix('.tmp');temporary.write_text(json.dumps(payload));temporary.replace(result)
            rows.append(row);write_reports(args.output,rows,weights,seeds,setup)
            print(json.dumps(row),flush=True)
    print(f'Completed {len(rows)} trials. Report: {args.output/"REPORT.md"}',flush=True)


if __name__=='__main__':main()
