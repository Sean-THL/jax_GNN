"""Shared SVGD over bounded single/double-integrator controls."""
from dataclasses import replace
from time import perf_counter
import logging
import jax
import jax.numpy as jnp
import numpy as np
from planning.dynamics import project_accelerations, rollout, project_velocities, rollout_single_integrator
from planning.acceptance import separation_acceptance
from planning.obstacles import obstacle_check, necessary_graph_check, two_sided_summary, waiting_summary
from planning.svgd_cp_planner import _smooth_cost_single, cp_cost, make_smooth_cp_value_and_grad, svgd_direction

logger = logging.getLogger(__name__)


def bounded_value_and_grad(objective):
    """Evaluate every particle without materializing all pair-distance tapes."""
    return jax.jit(lambda controls: jax.lax.map(jax.value_and_grad(objective), controls, batch_size=8))


def control_objective(u,start,goal,config,task_cost=None):
    """Evaluate base costs using the same dynamics used to simulate candidates."""
    p,v=(rollout_single_integrator(u,start,config.sampling_time) if config.dynamics=='single_integrator'
         else rollout(u,start,jnp.asarray(config.initial_velocity),config.sampling_time))
    speed=jnp.sqrt(jnp.sum(v*v,axis=-1)+1e-12)
    rate_cost=(config.control_rate_weight*jnp.mean((jnp.diff(u,axis=0)/config.sampling_time)**2)
               if config.control_rate_weight else 0.)
    spread_cost=(-config.spread_weight*jnp.mean(jnp.sum((p[-1]-p[-1].mean(axis=0))**2,axis=-1))
                 if config.spread_weight else 0.)
    return (_smooth_cost_single(p,start,goal,replace(config,speed_weight=0.))
        +config.speed_weight*jnp.mean(jnp.maximum(speed-config.maximum_speed,0.)**2)
        +config.terminal_velocity_weight*jnp.mean((v[-1]-jnp.asarray(config.goal_velocity))**2)
        +config.control_weight*jnp.mean(u*u)+rate_cost+spread_cost
        +(task_cost(p) if task_cost is not None else 0.))


def plan_control_integrator(start, goal, initial_controls, scorer, config, iterations, seed=42, record_particles=False, compare_cp_only=False, record_split=False, record_waiting=False, optimizer="svgd", mppi_noise=.15, mppi_temperature=1., checkpoint_path=None, task_cost=None, task_signature=None):
    solve_started=perf_counter();previous_elapsed=0.
    if task_cost is not None and not callable(task_cost):raise ValueError('task_cost must be callable')
    if checkpoint_path and task_cost is not None and not task_signature:
        raise ValueError('checkpointed custom task_cost requires a task_signature')
    if optimizer not in ("svgd","mppi"):raise ValueError("optimizer must be svgd or mppi")
    if optimizer=='mppi' and (not np.isfinite(mppi_noise) or mppi_noise<0 or not np.isfinite(mppi_temperature) or mppi_temperature<=0):
        raise ValueError('MPPI noise must be nonnegative and temperature positive, both finite')
    single = config.dynamics == "single_integrator"
    if config.dynamics not in ("single_integrator", "double_integrator"):
        raise ValueError("control dynamics must be single_integrator or double_integrator")
    start, goal = np.asarray(start, np.float32), np.asarray(goal, np.float32)
    controls = np.asarray(initial_controls, np.float64).copy()
    if start.shape != goal.shape or start.ndim != 2 or start.shape[-1] != 2:
        raise ValueError("start and goal must have shape (robots, 2)")
    if controls.ndim != 4 or controls.shape[2:] != start.shape or min(controls.shape[:2]) < 2:
        raise ValueError("controls must have shape (particles >= 2, steps >= 2, robots, 2)")
    if not np.isfinite(controls).all() or not np.isfinite(start).all() or not np.isfinite(goal).all():
        raise ValueError("states and controls must be finite")
    if iterations < 1 or config.sampling_time <= 0 or (not single and config.maximum_acceleration <= 0) or config.maximum_speed <= 0:
        raise ValueError("iterations, sampling time and bounds must be positive")
    if config.fixed_goal:
        raise ValueError("fixed_goal is unsupported with control dynamics: endpoints must follow the dynamics")
    if compare_cp_only and not config.collision_filter:
        raise ValueError("compare_cp_only requires the primary collision filter to be enabled")
    if config.robot_radius is not None:
        if not np.isfinite(config.robot_radius) or config.robot_radius <= 0:
            raise ValueError("robot_radius must be finite and positive")
        if config.minimum_separation < 2*config.robot_radius:
            raise ValueError("minimum_separation must be at least twice robot_radius")
    if scorer is None or config.cp_gradient not in ("spsa", "autodiff"):
        raise ValueError("a CP scorer and valid cp_gradient are required")
    if config.cp_directions < 1 or config.cp_smoothing <= 0 or not 0 <= config.required_robustness < 26:
        raise ValueError("invalid CP probe settings or robustness target")
    if np.asarray(config.initial_velocity).shape != (2,) or np.asarray(config.goal_velocity).shape != (2,):
        raise ValueError("initial_velocity and goal_velocity must be 2-D vectors")
    if config.obstacle_margin<0 or config.obstacle_weight<0 or config.visibility_temperature<=0:
        raise ValueError('obstacle margin/weight must be nonnegative and visibility temperature positive')
    if not np.isfinite(config.control_rate_weight) or config.control_rate_weight<0:
        raise ValueError('control_rate_weight must be finite and nonnegative')
    if not np.isfinite(config.spread_weight) or config.spread_weight<0:
        raise ValueError('spread_weight must be finite and nonnegative')
    if (config.robust_core or config.adaptive_robust_core) and (not single or config.circular_obstacles or config.rectangular_obstacles):
        raise ValueError('robust_core certification requires obstacle-free single-integrator dynamics')
    if config.goal_mask:
        mask=np.asarray(config.goal_mask)
        if mask.shape!=(len(start),) or not np.isfinite(mask).all() or (mask<0).any() or mask.sum()<=0:
            raise ValueError('goal_mask must have one nonnegative finite weight per robot and a positive sum')
    for circle in config.circular_obstacles:
        if len(circle)!=3 or not np.isfinite(circle).all() or circle[2]<=0:
            raise ValueError('circular obstacles require finite (cx,cy,radius>0)')
    for box in (*config.rectangular_obstacles, *((config.workspace_bounds,) if config.workspace_bounds else ())):
        if len(box)!=4 or not np.isfinite(box).all() or box[0]>=box[2] or box[1]>=box[3]:
            raise ValueError("wall/workspace boxes require finite xmin,ymin,xmax,ymax")
    if (config.circular_obstacles or config.rectangular_obstacles or config.workspace_bounds) and not single:
        raise ValueError("continuous circle avoidance currently supports single_integrator only")
    scorer.rectangular_obstacles=config.rectangular_obstacles
    scorer.circular_obstacles=config.circular_obstacles
    scorer.block_communication=config.block_communication
    dt = config.sampling_time
    simulate = (jax.jit(lambda u: rollout_single_integrator(u,start,dt)) if single else
                jax.jit(lambda u: rollout(u, start, jnp.asarray(config.initial_velocity), dt)))
    project = (jax.jit(lambda u: project_velocities(u,config.maximum_speed)) if single else
               jax.jit(lambda u: project_accelerations(u, config.maximum_acceleration)))
    controls = np.asarray(project(controls), dtype=np.float64)
    def objective(u):
        return control_objective(u,start,goal,config,task_cost)
    base = (bounded_value_and_grad(objective) if optimizer=="svgd" else jax.jit(lambda u:jax.lax.map(objective,u,batch_size=8)))
    learned = (make_smooth_cp_value_and_grad(scorer.model, scorer.quantile, config, differentiate=optimizer=="svgd")
               if config.cp_weight and config.cp_gradient == "autodiff" else None)
    rng = np.random.default_rng(seed)
    snapshots, costs, bounds, history = [], [], [], []
    best = None
    diagnostic = None
    split_diagnostic = None
    waiting_diagnostic = None
    best_waiting = None
    best_cp_only = None
    cp_incumbents = []
    population_acceptance = []
    passing_count = 0
    cp_passing_count=0
    collision_rejected_count=0
    rejection_reasons={}
    def evaluate(u, population):
        nonlocal best, best_cp_only, diagnostic, split_diagnostic, waiting_diagnostic, best_waiting, passing_count,cp_passing_count,collision_rejected_count
        logger.info('Population %d: rollout and base cost/gradient', population)
        p, v = simulate(jnp.asarray(u, dtype=jnp.float32))
        values = base(jnp.asarray(u, dtype=jnp.float32))
        total, gradient = values if optimizer=="svgd" else (values,None)
        total = np.asarray(total, dtype=float)
        if gradient is not None:gradient=np.array(gradient,dtype=float)
        logger.info('Population %d: hard-graph CP bounds', population)
        hard_cost, lower = cp_cost(np.asarray(p), scorer, config)
        if learned is not None:
            logger.info('Population %d: smooth GNN cost/gradient', population)
            learned_values=learned(p)
            if optimizer=="svgd":
                learned_cost, position_gradient = learned_values
                _, pullback = jax.vjp(lambda control: simulate(control)[0], jnp.asarray(u, dtype=jnp.float32))
                gradient += np.asarray(pullback(position_gradient)[0])
            else:learned_cost=learned_values
            total += np.asarray(learned_cost)
        else:
            total += hard_cost
        # The fixed initial configuration belongs to every candidate too.
        initial_lower=int(scorer.lower_bounds(start[None],config.communication_radius,"hard",None)[0])
        lower=np.minimum(lower,initial_lower)
        checks=[obstacle_check(start,np.asarray(path),config) for path in p] if (config.circular_obstacles or config.rectangular_obstacles or config.workspace_bounds) else [dict(clear=True)]*len(p)
        for index in np.argsort(total):
            if np.isfinite(total[index]) and checks[index]['clear']:
                if diagnostic is None or total[index]<diagnostic['cost']:
                    diagnostic=dict(index=int(index),cost=float(total[index]),minimum_lower_bound=int(lower[index]),population=population,
                        positions=np.asarray(p[index]).tolist(),controls=u[index].tolist(),obstacle_check=checks[index])
                break
        if record_split and config.circular_obstacles:
            for index in np.argsort(total):
                if not np.isfinite(total[index]) or not checks[index]['clear']:continue
                split=two_sided_summary(np.asarray(p[index]),start,goal,config)
                if split['two_sided']:
                    if split_diagnostic is None or total[index]<split_diagnostic['cost']:
                        split_diagnostic=dict(index=int(index),cost=float(total[index]),minimum_lower_bound=int(lower[index]),population=population,
                            positions=np.asarray(p[index]).tolist(),controls=u[index].tolist(),obstacle_check=checks[index],split=split)
                    break
        if record_waiting:
            for index in np.argsort(total):
                if not np.isfinite(total[index]) or not checks[index]['clear']:continue
                waiting=waiting_summary(u[index],np.asarray(p[index]),start,goal,config)
                if waiting['qualifies']:
                    if waiting_diagnostic is None or total[index]<waiting_diagnostic['cost']:
                        waiting_diagnostic=dict(index=int(index),cost=float(total[index]),minimum_lower_bound=int(lower[index]),population=population,
                            positions=np.asarray(p[index]).tolist(),controls=u[index].tolist(),waiting=waiting,passes_final_filters=False)
                    break
        eligible = (lower >= config.required_robustness) & np.isfinite(total)
        cp_passing_count += int(eligible.sum())
        indices = np.flatnonzero(eligible)
        previously_accepted=passing_count
        for index in indices:
            index=int(index)
            if compare_cp_only and (best_cp_only is None or total[index] < best_cp_only['cost']):
                best_cp_only = dict(index=index, cost=float(total[index]), minimum_lower_bound=int(lower[index]),
                    selected_population=population, positions=np.asarray(p[index]).copy(),
                    velocities=np.asarray(v[index]).copy(), controls=u[index].copy(), separation_check=None)
            if not checks[index]['clear']:
                rejection_reasons['obstacle_collision']=rejection_reasons.get('obstacle_collision',0)+1
                continue
            separation=None
            if config.collision_filter:
                separation=separation_acceptance(start,np.asarray(p[index]),config.minimum_separation,
                    robot_radius=config.robot_radius,velocities=None if single else np.asarray(v[index]),controls=None if single else u[index],
                    dt=dt,initial_velocity=config.initial_velocity)
                if not separation['zero_collision']:
                    collision_rejected_count+=1
                    reason=separation['rejection_reason']
                    rejection_reasons[reason]=rejection_reasons.get(reason,0)+1
                    continue
            if config.block_communication:
                graph_check=necessary_graph_check(start,np.asarray(p[index]),config)
                if not graph_check['passes']:
                    reason='insufficient_hard_graph'
                    rejection_reasons[reason]=rejection_reasons.get(reason,0)+1
                    continue
            if config.robust_core or config.adaptive_robust_core:
                from planning.robust_growth import trajectory_certificate
                if not trajectory_certificate(start,np.asarray(p[index]),config)['passes']:
                    reason='robust_growth_certificate'
                    rejection_reasons[reason]=rejection_reasons.get(reason,0)+1
                    continue
            if record_waiting:
                waiting=waiting_summary(u[index],np.asarray(p[index]),start,goal,config)
                if waiting['qualifies'] and (best_waiting is None or total[index]<best_waiting['cost']):
                    best_waiting=dict(index=int(index),cost=float(total[index]),minimum_lower_bound=int(lower[index]),population=population,
                        positions=np.asarray(p[index]).tolist(),controls=u[index].tolist(),waiting=waiting,passes_final_filters=True)
            passing_count+=1
            if best is None or total[index] < best['cost']:
                best = dict(index=index, cost=float(total[index]), minimum_lower_bound=int(lower[index]),
                            selected_population=population, positions=np.asarray(p[index]).copy(),
                            velocities=np.asarray(v[index]).copy(), controls=u[index].copy(),
                            separation_check=separation)
        if record_particles:
            snapshots.append(np.asarray(p).copy()); costs.append(total.copy()); bounds.append(lower.copy())
        if compare_cp_only:
            cp_incumbents.append(None if best_cp_only is None else (best_cp_only['cost'],best_cp_only['minimum_lower_bound']))
        population_acceptance.append(dict(population=population,cp_passing_candidates=int(eligible.sum()),
            accepted_candidates=passing_count-previously_accepted))
        logger.info('Population %d: CP passing %d, joint accepted %d',population,int(eligible.sum()),passing_count-previously_accepted)
        return total, lower, gradient
    # Atomic restart state: controls, gradients, incumbents, counters and RNG.
    # This is optional; existing callers retain their original behavior.
    from dataclasses import asdict
    import hashlib,json
    from pathlib import Path
    checkpoint=Path(checkpoint_path) if checkpoint_path else None
    signature=json.dumps(dict(config=asdict(config),seed=seed,optimizer=optimizer,task_signature=task_signature,
        mppi_noise=mppi_noise,mppi_temperature=mppi_temperature,record_particles=record_particles,
        compare_cp_only=compare_cp_only,record_split=record_split,record_waiting=record_waiting,
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs=hashlib.sha256(start.tobytes()+goal.tobytes()+np.asarray(initial_controls).tobytes()).hexdigest(),
        scorer=getattr(scorer,'checkpoint_signature','')),sort_keys=True)
    def save_restart(population):
        if checkpoint is None:return
        if record_particles:raise ValueError('restart checkpoints do not support particle snapshots')
        state=dict(signature=signature,population=population,elapsed_seconds=previous_elapsed+perf_counter()-solve_started,best=best,diagnostic=diagnostic,
            split_diagnostic=split_diagnostic,waiting_diagnostic=waiting_diagnostic,best_waiting=best_waiting,
            best_cp_only=best_cp_only,cp_incumbents=cp_incumbents,population_acceptance=population_acceptance,
            passing_count=passing_count,cp_passing_count=cp_passing_count,collision_rejected_count=collision_rejected_count,
            rejection_reasons=rejection_reasons,history=history,rng=rng.bit_generator.state)
        def encode(x):
            if isinstance(x,np.ndarray):return x.tolist()
            if isinstance(x,np.generic):return x.item()
            raise TypeError(type(x).__name__)
        checkpoint.parent.mkdir(parents=True,exist_ok=True)
        temporary=checkpoint.with_suffix('.tmp')
        with temporary.open('wb') as f:
            np.savez_compressed(f,controls=controls,total=total,lower=lower,
                gradient=np.asarray([]) if gradient is None else gradient,metadata=json.dumps(state,default=encode))
        temporary.replace(checkpoint)
    first_iteration=0
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as saved:
            state=json.loads(str(saved['metadata']))
            if state['signature']!=signature:raise ValueError('restart settings/model/inputs/code differ; use a new output')
            first_iteration=state['population']
            if first_iteration>iterations:raise ValueError('checkpoint already exceeds requested iterations')
            controls=saved['controls'].copy();total=saved['total'].copy();lower=saved['lower'].copy()
            gradient=saved['gradient'].copy() if optimizer=='svgd' else None
        previous_elapsed=state['elapsed_seconds']
        best=state['best'];best_cp_only=state['best_cp_only']
        for item in (best,best_cp_only):
            if item is not None:
                for name in ('positions','velocities','controls'):item[name]=np.asarray(item[name])
        diagnostic=state['diagnostic'];split_diagnostic=state['split_diagnostic']
        waiting_diagnostic=state['waiting_diagnostic'];best_waiting=state['best_waiting']
        cp_incumbents=state['cp_incumbents'];population_acceptance=state['population_acceptance']
        passing_count=state['passing_count'];cp_passing_count=state['cp_passing_count']
        collision_rejected_count=state['collision_rejected_count'];rejection_reasons=state['rejection_reasons']
        history=state['history'];rng.bit_generator.state=state['rng']
        logger.info('Resuming %s at population %d',optimizer,first_iteration)
    else:
        total, lower, gradient = evaluate(controls, 0)
        save_restart(0)
    for iteration in range(first_iteration,iterations):
        began = perf_counter()
        if optimizer=="svgd" and config.cp_weight and learned is None:
            estimate = np.zeros_like(controls)
            for _ in range(config.cp_directions):
                noise = rng.normal(size=controls.shape)
                positive = np.asarray(simulate(project(controls+config.cp_smoothing*noise))[0])
                negative = np.asarray(simulate(project(controls-config.cp_smoothing*noise))[0])
                slopes = (cp_cost(positive, scorer, config)[0]-cp_cost(negative, scorer, config)[0])/(2*config.cp_smoothing)
                estimate += slopes[:, None, None, None]*noise
            gradient += estimate/config.cp_directions
        if optimizer=="svgd":
            direction = svgd_direction(controls, -gradient)
            updated = controls + config.svgd_step_size*direction
        else:
            from planning.mppi import update
            updated=update(controls,total,rng,mppi_noise,mppi_temperature)
        if not np.isfinite(updated).all():
            raise FloatingPointError("non-finite integrator control update")
        controls = np.asarray(project(updated), dtype=float)
        total, lower, gradient = evaluate(controls, iteration+1)
        index = int(np.argmin(total))
        history.append(dict(best_cost=float(total[index]), best_lower_bound=int(lower[index]),
                            incumbent_cost=None if best is None else best['cost'],
                            incumbent_lower_bound=None if best is None else best['minimum_lower_bound'],
                            seconds=perf_counter()-began))
        save_restart(iteration+1)
    report = dict(status="feasible" if best is not None else "no_feasible_trajectory",
                  optimizer=optimizer, dynamics=config.dynamics, control_units="m/s" if single else "m/s^2", cp_gradient=config.cp_gradient,
                  optimization_cp_cost="continuous_expected_class_surrogate" if learned is not None else "hard_cp_shortfall",
                  history=history, passing_candidates=passing_count, evaluated_candidates=len(controls)*(iterations+1))
    report['solver_elapsed_seconds']=previous_elapsed+perf_counter()-solve_started
    report['population_acceptance']=population_acceptance
    report['diagnostic_candidate']=diagnostic
    if record_split:report['two_sided_diagnostic']=split_diagnostic
    if record_waiting:report['waiting_candidate']=best_waiting if best_waiting is not None else waiting_diagnostic
    report.update(collision_filter_enabled=config.collision_filter,cp_passing_candidates=cp_passing_count,
                  collision_rejected_candidates=collision_rejected_count,
                  collision_rejection_reasons=rejection_reasons,separation_threshold_m=config.minimum_separation)
    for key in ('index', 'cost', 'minimum_lower_bound', 'selected_population'):
        report[key] = None if best is None else best[key]
    if best is not None:
        if best['separation_check'] is not None:report['separation_check']=best['separation_check']
        report['controls'] = best['controls'].tolist()
        if not single:report['accelerations'] = best['controls'].tolist()
        report['velocities'] = best['velocities'].tolist()
        if not single:report['maximum_acceleration_norm'] = float(np.linalg.norm(best['controls'], axis=-1).max())
        report['maximum_velocity_norm'] = float(np.linalg.norm(best['velocities'], axis=-1).max())
        report['terminal_velocity_mean_norm'] = float(np.linalg.norm(best['velocities'][-1], axis=-1).mean())
    if record_particles:
        report.update(particle_snapshots=np.asarray(snapshots), population_costs=np.asarray(costs), population_bounds=np.asarray(bounds))
    if compare_cp_only:
        # The final acceptance rule never feeds back into the optimizer. These
        # are exactly the CP-only and joint selections from identical populations.
        alternate = {k:v for k,v in report.items() if k not in
                     ('controls','accelerations','velocities','maximum_acceleration_norm','maximum_velocity_norm',
                      'terminal_velocity_mean_norm','separation_check','particle_snapshots','population_costs','population_bounds','diagnostic_candidate')}
        alternate.update(status='feasible' if best_cp_only is not None else 'no_feasible_trajectory',
            collision_filter_enabled=False, passing_candidates=cp_passing_count,
            collision_rejected_candidates=0, collision_rejection_reasons={})
        alternate['population_acceptance']=[dict(item,accepted_candidates=item['cp_passing_candidates'])
                                            for item in population_acceptance]
        alternate['history'] = [dict(item,incumbent_cost=None if incumbent is None else incumbent[0],
            incumbent_lower_bound=None if incumbent is None else incumbent[1])
            for item,incumbent in zip(history,cp_incumbents[1:])]
        for key in ('index','cost','minimum_lower_bound','selected_population'):
            alternate[key] = None if best_cp_only is None else best_cp_only[key]
        if best_cp_only is not None:
            alternate.update(controls=best_cp_only['controls'].tolist(),
                velocities=best_cp_only['velocities'].tolist(),
                maximum_velocity_norm=float(np.linalg.norm(best_cp_only['velocities'],axis=-1).max()),
                terminal_velocity_mean_norm=float(np.linalg.norm(best_cp_only['velocities'][-1],axis=-1).mean()))
        if best_cp_only is not None and not single:
            alternate.update(accelerations=best_cp_only['controls'].tolist(),
                maximum_acceleration_norm=float(np.linalg.norm(best_cp_only['controls'],axis=-1).max()))
        report['cp_only_comparison'] = dict(waypoints=None if best_cp_only is None else best_cp_only['positions'].tolist(),
                                           planner_report=alternate)
    return (None if best is None else best['positions']), report
