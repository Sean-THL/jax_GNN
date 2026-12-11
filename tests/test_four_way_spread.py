from dataclasses import replace
import unittest
import numpy as np
from planning.four_way_spread import scene,proposals,metrics
from planning.robust_growth import certify_support,trajectory_certificate
from planning.svgd_cp_planner import PlannerConfig


class FourWayTests(unittest.TestCase):
    def test_compact_start_four_directions_and_mixed_validity_proposals(self):
        s,g,b,task=scene();cfg=PlannerConfig(3.,.25,3.,.05,10,dynamics='single_integrator',
            robust_core=tuple(task['core_indices']))
        self.assertEqual(set(task['group_ids']),{0,1,2,3})
        self.assertEqual(len(task['core_indices']),19)
        self.assertLess(np.linalg.norm(s[:,None]-s[None,:],axis=-1).max(),3.)
        controls,_=proposals(s,g,16,320,cfg,task)
        self.assertLessEqual(np.linalg.norm(controls,axis=-1).max(),3.)
        valid=[]
        for u in controls:
            p=s+.05*np.cumsum(u,axis=0)
            valid.append(trajectory_certificate(s,p,cfg)['passes'])
        self.assertTrue(valid[0]);self.assertFalse(valid[-1]);self.assertGreater(sum(valid),1)
        p=s+.05*np.cumsum(controls[2],axis=0);m=metrics(s,p,task)
        self.assertGreater(m['final_area_m2'],m['initial_area_m2'])
        self.assertTrue(all(v[-1]>0 for v in m['group_mean_outward_m'].values()))

    def test_growth_certificate_is_sound_against_small_graph_exhaustive_r(self):
        from planning.run_experiment import exact_robustness
        rng=np.random.default_rng(7)
        for _ in range(30):
            a=np.zeros((7,7),bool);a[:3,:3]=True;np.fill_diagonal(a,False)
            for vertex in range(3,7):
                neighbors=rng.choice(vertex,2,replace=False);a[vertex,neighbors]=True;a[neighbors,vertex]=True
            self.assertTrue(certify_support(a,[0,1,2],2)['passes'])
            edges=np.stack(np.nonzero(a))
            r=exact_robustness(dict(features=np.zeros((7,2)),edge_index=edges))
            self.assertGreaterEqual(r,2)

    def test_connected_minimum_degree_alone_does_not_pass_growth(self):
        a=np.zeros((6,6),bool)
        a[:3,:3]=True;a[3:,3:]=True;a[2,3]=a[3,2]=True;np.fill_diagonal(a,False)
        self.assertGreaterEqual(a.sum(axis=1).min(),2)
        self.assertFalse(certify_support(a,[0,1,2],2)['passes'])

    def test_continuous_certificate_requires_common_interval_edges(self):
        s=np.array([[-.4,0.],[.4,0.],[0.,.4],[-.9,0.]])
        p=s.copy();p[-1]=[.9,0.]
        cfg=PlannerConfig(1.,.2,3.,1.,2,dynamics='single_integrator',robust_core=(0,1,2))
        for state in [s,p]:
            a=np.linalg.norm(state[:,None]-state[None,:],axis=-1)<=1.
            self.assertTrue(certify_support(a,[0,1,2],2)['passes'])
        self.assertFalse(trajectory_certificate(s,p[None],cfg)['passes'])
        with self.assertRaises(ValueError):trajectory_certificate(s,p[None],replace(cfg,dynamics='double_integrator'))

    def test_planner_rejects_connected_high_degree_candidate_without_certificate(self):
        from planning.control_integrator_planner import plan_control_integrator
        class Scorer:
            def lower_bounds(self,positions,*args):return np.full(len(positions),10)
        start=np.array([[0.,0.],[.5,0.],[.25,.43],[.3,.1],[.4,.2],[.2,.2]])
        target=np.array([[0.,0.],[.5,0.],[.25,.43],[1.5,0.],[2.,0.],[1.75,.43]])
        cfg=PlannerConfig(1.1,.2,5.,1.,2,dynamics='single_integrator',robust_core=(0,1,2),
            cp_weight=0.,degree_weight=0.,collision_weight=0.,path_weight=0.,speed_weight=0.,
            terminal_velocity_weight=0.,control_weight=0.,block_communication=True,svgd_step_size=0.)
        u=np.zeros((2,3,6,2));u[0,0]=target-start
        chosen,report=plan_control_integrator(start,target,u,Scorer(),cfg,1)
        self.assertIsNotNone(chosen)
        np.testing.assert_allclose(chosen,np.broadcast_to(start,chosen.shape),atol=1e-6)
        self.assertTrue(trajectory_certificate(start,chosen,cfg)['passes'])


if __name__=='__main__':unittest.main()
