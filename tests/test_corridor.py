from dataclasses import replace
import unittest
import jax
import jax.numpy as jnp
import numpy as np
from planning.rectangles import intersects,rectangle_visibility,wall_cost
from planning.corridor import scene,queued_controls,motion_metrics
from planning.svgd_cp_planner import PlannerConfig,communication_records
from planning.obstacles import obstacle_check
from planning.control_integrator_planner import plan_control_integrator
from planning.mppi import weights,update


class Scorer:
    def lower_bounds(self,positions,*args):return np.full(len(positions),10)


class CorridorTests(unittest.TestCase):
    def config(self):
        return PlannerConfig(3.,.25,3.,.05,10,dynamics='single_integrator',robot_radius=.1,
            rectangular_obstacles=((-0.4,-4.,.4,-.4),(-.4,.4,.4,4.)),workspace_bounds=(-14.,-4.,14.,4.),
            cp_weight=0.,degree_weight=0.,svgd_step_size=0.)

    def test_slab_stationary_parallel_corner_and_crossing(self):
        box=(-1.,-1.,1.,1.)
        a=jnp.array([[-2.,0.],[-2.,2.],[0.,0.],[2.,2.],[-2.,0.]])
        b=jnp.array([[2.,0.],[2.,2.],[0.,0.],[2.,2.],[0.,2.]])
        np.testing.assert_array_equal(intersects(a,b,box),[True,False,True,False,True])

    def test_clear_endpoints_cannot_tunnel_through_wall(self):
        cfg=self.config()
        self.assertFalse(obstacle_check(np.array([[-2.,1.]]),np.array([[[2.,1.]]]),cfg)['clear'])
        self.assertTrue(obstacle_check(np.array([[-2.,0.]]),np.array([[[2.,0.]]]),cfg)['clear'])
        self.assertFalse(obstacle_check(np.array([[-2.,0.]]),np.array([[[15.,0.]]]),cfg)['clear'])

    def test_los_mask_reaches_graph_features(self):
        p=np.array([[-1.,1.],[1.,1.],[-1.,0.]])
        record=communication_records(p[None],3.,rectangles=self.config().rectangular_obstacles,block_communication=True)[0]
        self.assertEqual(record['features'][0,0],1)
        self.assertEqual(np.asarray(rectangle_visibility(p,self.config().rectangular_obstacles))[0,1],0)
        self.assertTrue(np.isfinite(jax.grad(lambda x:rectangle_visibility(x,self.config().rectangular_obstacles,True).sum())(p)).all())
        self.assertTrue(np.isfinite(jax.grad(lambda x:wall_cost(x,self.config()))(p[:,None])).all())

    def test_seeds_wait_follow_dynamics_and_respect_walls_speed_goals(self):
        start,goal,walls,bounds=scene();cfg=replace(self.config(),rectangular_obstacles=walls,workspace_bounds=bounds)
        u,_=queued_controls(start,goal,4,320,cfg)
        self.assertLessEqual(np.linalg.norm(u,axis=-1).max(),3.+1e-5)
        for control in u:
            p=start+.05*np.cumsum(control,axis=0)
            np.testing.assert_allclose(p[-1],goal,atol=1e-5)
            self.assertTrue(obstacle_check(start,p,cfg)['clear'])
            self.assertGreater(motion_metrics(start,goal,p,control,.05)['queue_wait_robot_seconds'],1.)

    def test_normal_flow_has_no_prescribed_holds(self):
        from planning.corridor import flow_controls
        start,goal,walls,bounds=scene();cfg=replace(self.config(),rectangular_obstacles=walls,workspace_bounds=bounds)
        controls,metadata=flow_controls(start,goal,3,320,cfg)
        self.assertTrue(all(not m['prescribed_holds'] for m in metadata))
        self.assertTrue((np.linalg.norm(controls[:,20:-20],axis=-1)>.05).all())
        for u in controls:
            p=start+cfg.sampling_time*np.cumsum(u,axis=0)
            np.testing.assert_allclose(p[-1],goal,atol=1e-5)
            self.assertTrue(obstacle_check(start,p,cfg)['clear'])
            self.assertLessEqual(np.linalg.norm(u,axis=-1).max(),cfg.maximum_speed+1e-5)

    def test_smooth_queued_motion_reduces_velocity_jumps_and_stays_clear(self):
        start,goal,walls,bounds=scene();cfg=replace(self.config(),rectangular_obstacles=walls,workspace_bounds=bounds)
        original,_=queued_controls(start,goal,4,320,cfg)
        smoothed,_=queued_controls(start,goal,4,320,cfg,smoothing_seconds=.25)
        self.assertLess(np.mean(np.diff(smoothed,axis=1)**2),.2*np.mean(np.diff(original,axis=1)**2))
        self.assertLess(np.linalg.norm(np.diff(smoothed,axis=1),axis=-1).max(),.4)
        for u in smoothed:
            p=start+cfg.sampling_time*np.cumsum(u,axis=0)
            self.assertTrue(obstacle_check(start,p,cfg)['clear'])
            self.assertLessEqual(np.linalg.norm(u,axis=-1).max(),cfg.maximum_speed+1e-5)
            np.testing.assert_allclose(p[-1],goal,atol=1e-5)

    def test_control_rate_cost_discourages_abrupt_changes_with_finite_gradient(self):
        from planning.control_integrator_planner import control_objective
        cfg=replace(self.config(),goal_weight=0.,path_weight=0.,collision_weight=0.,speed_weight=0.,degree_weight=0.,
            obstacle_weight=0.,terminal_velocity_weight=0.,control_weight=0.,control_rate_weight=1.)
        start=jnp.array([[-2.,0.],[-2.,1.]])
        steady=jnp.full((8,2,2),.1);abrupt=steady.at[::2].set(-.1)
        self.assertLess(float(control_objective(steady,start,start,cfg)),float(control_objective(abrupt,start,start,cfg)))
        self.assertTrue(np.isfinite(jax.grad(lambda u:control_objective(u,start,start,cfg))(abrupt)).all())

    def test_two_layer_flow_clears_both_narrow_gates(self):
        from planning.corridor import flow_controls
        start,goal,_,bounds=scene()
        centers=(-2.,2.)
        walls=tuple((x-.4,y0,x+.4,y1) for x in centers for y0,y1 in ((-4.,-.4),(.4,4.)))
        cfg=replace(self.config(),rectangular_obstacles=walls,workspace_bounds=bounds)
        controls,metadata=flow_controls(start,goal,3,320,cfg,passage_centers=centers)
        for u in controls:
            p=start+.05*np.cumsum(u,axis=0)
            self.assertTrue(obstacle_check(start,p,cfg)['clear'])
            self.assertLessEqual(np.linalg.norm(u,axis=-1).max(),cfg.maximum_speed+1e-5)
            np.testing.assert_allclose(p[-1],goal,atol=1e-5)
        self.assertTrue(all(not m['prescribed_holds'] for m in metadata))
        for center in centers:
            crossing=np.array([[[center+1.,1.]]])
            self.assertFalse(obstacle_check(np.array([[center-1.,1.]]),crossing,cfg)['clear'])

    def test_restart_matches_uninterrupted_optimizer(self):
        import tempfile
        from pathlib import Path
        cfg=replace(self.config(),required_robustness=0,svgd_step_size=.001)
        start=np.array([[-2.,-1.],[-2.,-.5]]);goal=start+[1.,0.]
        u=np.random.default_rng(4).normal(size=(3,8,2,2))*.01
        for optimizer in ('svgd','mppi'):
            full,report=plan_control_integrator(start,goal,u,Scorer(),cfg,3,optimizer=optimizer)
            with tempfile.TemporaryDirectory() as temp:
                checkpoint=Path(temp)/'state.npz'
                plan_control_integrator(start,goal,u,Scorer(),cfg,1,optimizer=optimizer,checkpoint_path=checkpoint)
                resumed,result=plan_control_integrator(start,goal,u,Scorer(),cfg,3,optimizer=optimizer,checkpoint_path=checkpoint)
                np.testing.assert_allclose(resumed,full,atol=1e-7)
                self.assertAlmostEqual(result['cost'],report['cost'])
                self.assertEqual(result['passing_candidates'],report['passing_candidates'])
                self.assertEqual(len(result['history']),3)
                with self.assertRaises(ValueError):
                    plan_control_integrator(start,goal+1.,u,Scorer(),cfg,3,optimizer=optimizer,checkpoint_path=checkpoint)

    def test_mppi_weighting_and_elite(self):
        np.testing.assert_allclose(weights([1,1,1]),np.ones(3)/3)
        w=weights([1.,2.,np.inf]);self.assertGreater(w[0],w[1]);self.assertEqual(w[2],0.)
        u=np.arange(4*8*2*2,dtype=float).reshape(4,8,2,2)
        result=update(u,[3,1,4,2],np.random.default_rng(1),noise=0.)
        np.testing.assert_allclose(result[0],u[1]);np.testing.assert_allclose(result[1],np.einsum('p,ptnd->tnd',weights([3,1,4,2]),u))

    def test_mppi_keeps_hard_walls_and_soft_robot_collision(self):
        cfg=replace(self.config(),sampling_time=1.,maximum_speed=5.,required_robustness=0)
        start=np.array([[-2.,1.],[-2.,1.]])
        crossing=np.array([[[4.,0.],[4.,0.]],[[0.,0.],[0.,0.]],[[0.,0.],[0.,0.]]])
        # A stationary overlapping alternative is permitted: pair cost is soft.
        selected,report=plan_control_integrator(start,start,np.stack((crossing,np.zeros_like(crossing))),Scorer(),cfg,1,optimizer='mppi',mppi_noise=0.)
        self.assertIsNotNone(selected);self.assertTrue(obstacle_check(start,selected,cfg)['clear'])
        self.assertFalse(report['collision_filter_enabled'])


if __name__=='__main__':unittest.main()
