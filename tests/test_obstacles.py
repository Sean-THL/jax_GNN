from dataclasses import replace
import unittest
import jax
import jax.numpy as jnp
import numpy as np
from planning.obstacles import visibility,obstacle_check,detour_controls,obstacle_cost,necessary_graph_check
from planning.svgd_cp_planner import PlannerConfig,communication_records
from planning.control_integrator_planner import plan_control_integrator

class Scorer:
    def lower_bounds(self,positions,*args):return np.ones(len(positions),int)

class ObstacleTests(unittest.TestCase):
    def config(self):return PlannerConfig(3.,.45,3.,.05,1,dynamics='single_integrator',circular_obstacles=((0.,0.,1.),),robot_radius=.2,block_communication=True,cp_weight=0.,degree_weight=0.,svgd_step_size=0.)
    def test_occlusion_and_clear_links(self):
        p=np.array([[-1.2,0.],[1.2,0.],[-1.2,.8]])
        w=np.asarray(visibility(p,((0,0,1),)))
        self.assertEqual(w[0,1],0);self.assertEqual(w[0,2],1)
        record=communication_records(p[None],3.,obstacles=((0,0,1),),block_communication=True)[0]
        self.assertEqual(record['features'][0,0],1)
        tangent=np.array([[-1.,1.],[1.,1.]])
        self.assertEqual(np.asarray(visibility(tangent,((0,0,1),)))[0,1],0)
    def test_continuous_clearance_rejects_crossing(self):
        cfg=self.config();start=np.array([[-2.,0.]])
        self.assertFalse(obstacle_check(start,np.array([[[2.,0.]]]),cfg)['clear'])
        self.assertTrue(obstacle_check(np.array([[-2.,1.3]]),np.array([[[2.,1.3]]]),cfg)['clear'])
    def test_smooth_gradients_finite(self):
        p=jnp.array([[-2.,.2],[2.,.2],[2.,.2]])
        g=jax.grad(lambda x:visibility(x,((0.,0.,1.),),True).sum())(p)
        self.assertTrue(np.isfinite(g).all())
        g=jax.grad(lambda x:obstacle_cost(x,self.config()))(p[:,None,:])
        self.assertTrue(np.isfinite(g).all())
    def test_seeds_are_clear_and_speed_bounded(self):
        cfg=self.config();start=np.array([[-5.,-.5],[-5.,.5]]);goal=-start
        u=detour_controls(start,goal,5,160,cfg)
        self.assertLessEqual(np.linalg.norm(u,axis=-1).max(),3.000001)
        for control in u:
            p=start+.05*np.cumsum(control,axis=0)
            self.assertTrue(obstacle_check(start,p,cfg)['clear'])
            np.testing.assert_allclose(p[-1],goal,atol=1e-4)
    def test_final_filter_rejects_obstacle_crossing(self):
        cfg=replace(self.config(),sampling_time=1.,maximum_speed=5.)
        start=np.array([[-2.,-.5],[-2.,.5]]);goal=-start
        u=np.array([[[[4.,0.],[4.,0.]],[[0.,0.],[0.,0.]]]]*2)
        selected,report=plan_control_integrator(start,goal,u,Scorer(),cfg,1)
        self.assertIsNone(selected)
        self.assertEqual(report['collision_rejection_reasons']['obstacle_collision'],4)

    def test_safe_alternative_is_selected(self):
        cfg=replace(self.config(),sampling_time=1.,maximum_speed=5.)
        start=np.array([[-2.,-.5],[-2.,.5]]);goal=start+np.array([4.,0.])
        crossing=np.array([[[4.,0.],[4.,0.]],[[0.,0.],[0.,0.]],[[0.,0.],[0.,0.]]])
        detour=np.array([[[0.,-1.5],[0.,-2.]],[[4.,0.],[4.,0.]],[[0.,1.5],[0.,2.]]])
        selected,report=plan_control_integrator(start,goal,np.stack((crossing,detour)),Scorer(),cfg,1)
        self.assertEqual(report['index'],1)
        self.assertTrue(obstacle_check(start,selected,cfg)['clear'])

    def test_initial_cp_failure_is_not_hidden(self):
        class InitialFailure:
            def lower_bounds(self,positions,*args):return (np.asarray(positions).mean(axis=(1,2))>.01).astype(int)
        cfg=replace(self.config(),circular_obstacles=(),sampling_time=1.)
        start=np.array([[-1.,0.],[1.,0.]])
        selected,report=plan_control_integrator(start,start+1.,np.ones((2,2,2,2))*.1,InitialFailure(),cfg,1)
        self.assertIsNone(selected)
        self.assertEqual(report['cp_passing_candidates'],0)
        self.assertIsNotNone(report['diagnostic_candidate'])

    def test_disconnected_clear_paths_cannot_be_approved_by_positive_cp(self):
        cfg=replace(self.config(),sampling_time=1.,maximum_speed=5.)
        start=np.array([[-2.,-.5],[-2.,.5]]);goal=start+np.array([4.,0.])
        u=np.array([[[0.,-1.5],[0.,1.5]],[[4.,0.],[4.,0.]],[[0.,1.5],[0.,-1.5]]])
        p=start+np.cumsum(u,axis=0)
        self.assertTrue(obstacle_check(start,p,cfg)['clear'])
        self.assertFalse(necessary_graph_check(start,p,cfg)['passes'])
        selected,report=plan_control_integrator(start,goal,np.stack((u,u)),Scorer(),cfg,1)
        self.assertIsNone(selected)
        self.assertEqual(report['collision_rejection_reasons']['insufficient_hard_graph'],4)

    def test_bounded_timing_preserves_large_circle_routes_and_goals(self):
        cfg=replace(self.config(),circular_obstacles=((0.,0.,5.),))
        start=np.array([[-10.,-.7],[-10.,.5]]);goal=start+np.array([20.,0.])
        u=detour_controls(start,goal,10,320,cfg,individual_fraction=.8,bounded_timing=True)
        self.assertLessEqual(np.linalg.norm(u,axis=-1).max(),3.000001)
        for control in u:
            p=start+.05*np.cumsum(control,axis=0)
            self.assertTrue(obstacle_check(start,p,cfg)['clear'])
            np.testing.assert_allclose(p[-1],goal,atol=1e-4)

    def test_two_sided_detection_does_not_require_equal_groups(self):
        from planning.obstacles import two_sided_summary
        start=np.array([[-5.,0.],[-5.,1.],[-5.,-1.]])
        p=np.array([[[0.,2.],[.1,2.],[0.,-2.]]])
        counts=two_sided_summary(p,start,start+np.array([10.,0.]),self.config())
        self.assertTrue(counts['two_sided'])
        self.assertEqual(counts['robots_routed_top'],2)
        self.assertEqual(counts['robots_routed_bottom'],1)

    def test_rejected_split_is_archived_without_becoming_selection(self):
        cfg=replace(self.config(),sampling_time=1.,maximum_speed=5.)
        start=np.array([[-2.,-.5],[-2.,.5]]);goal=start+np.array([4.,0.])
        u=np.array([[[0.,-1.5],[0.,1.5]],[[2.,0.],[2.,0.]],[[2.,0.],[2.,0.]],[[0.,1.5],[0.,-1.5]]])
        selected,report=plan_control_integrator(start,goal,np.stack((u,u)),Scorer(),cfg,1,record_split=True)
        self.assertIsNone(selected)
        candidate=report['two_sided_diagnostic']
        self.assertIsNotNone(candidate)
        self.assertTrue(candidate['split']['two_sided'])
        self.assertEqual(candidate['split']['robots_routed_top'],1)
        self.assertEqual(candidate['split']['robots_routed_bottom'],1)

    def test_staggered_lanes_wait_and_preserve_geometry(self):
        from planning.obstacles import waiting_summary
        cfg=replace(self.config(),robot_radius=.1,minimum_separation=.25)
        start=np.array([[-5.,-.6],[-5.,.6]]);goal=start+np.array([10.,0.])
        u=detour_controls(start,goal,10,160,cfg,individual_fraction=.4,bounded_timing=True,waiting_fraction=.8,lane_width=.4)
        self.assertLessEqual(np.linalg.norm(u,axis=-1).max(),3.000001)
        waits=[]
        for control in u:
            p=start+.05*np.cumsum(control,axis=0)
            self.assertTrue(obstacle_check(start,p,cfg)['clear'])
            np.testing.assert_allclose(p[-1],goal,atol=1e-4)
            waits.append(waiting_summary(control,p,start,goal,cfg)['qualifies'])
        self.assertTrue(any(waits))
        self.assertFalse(waits[8]);self.assertFalse(waits[9])

    def test_goal_stopping_is_not_counted_as_waiting(self):
        from planning.obstacles import waiting_summary
        cfg=replace(self.config(),sampling_time=1.)
        start=np.array([[0.,0.]]);goal=np.array([[1.,0.]])
        u=np.array([[[1.,0.]],[[0.,0.]],[[0.,0.]]]);p=start+np.cumsum(u,axis=0)
        summary=waiting_summary(u,p,start,goal,cfg)
        self.assertEqual(summary['robot_wait_seconds'],0.)
        self.assertFalse(summary['qualifies'])

    def test_eligible_waiting_example_is_archived(self):
        cfg=replace(self.config(),sampling_time=1.,maximum_speed=5.)
        start=np.array([[-2.,-.5],[-2.,.5]]);goal=start+np.array([4.,0.])
        u=np.array([[[0.,-1.5],[0.,-2.]],[[2.,0.],[2.,0.]],[[0.,0.],[0.,0.]],[[2.,0.],[2.,0.]],[[0.,1.5],[0.,2.]]])
        selected,report=plan_control_integrator(start,goal,np.stack((u,u)),Scorer(),cfg,1,record_waiting=True)
        self.assertIsNotNone(selected)
        example=report['waiting_candidate']
        self.assertTrue(example['passes_final_filters'])
        self.assertGreaterEqual(example['waiting']['obstacle_wait_seconds'],2.)
