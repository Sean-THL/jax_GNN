from dataclasses import replace
import unittest
import numpy as np
import jax
import jax.numpy as jnp
from planning.leader_follower_spread import scene,proposals,metrics,leader_motion_metrics
from planning.robust_growth import adaptive_support_certificate,trajectory_certificate
from planning.svgd_cp_planner import PlannerConfig,_smooth_cost_single


class LeaderFollowerTests(unittest.TestCase):
    def test_only_four_leaders_have_goals_and_followers_are_free(self):
        s,g,b,t=scene()
        self.assertEqual(len(t['leader_indices']),4);self.assertEqual(len(t['follower_indices']),46)
        self.assertEqual(sum(t['goal_mask']),4.)
        cfg=PlannerConfig(3.,.25,3.,.05,10,dynamics='single_integrator',adaptive_robust_core=True,goal_mask=tuple(t['goal_mask']))
        u,_=proposals(s,g,12,320,cfg,t)
        self.assertLessEqual(np.linalg.norm(u,axis=-1).max(),3.)
        self.assertTrue(trajectory_certificate(s,s+.05*np.cumsum(u[0],axis=0),cfg)['passes'])
        p=s+.05*np.cumsum(u[5],axis=0)
        m=metrics(s,p,t)
        self.assertGreater(m['follower_rms_displacement_m'][-1],0.)
        motion=leader_motion_metrics(s,g,p,{},t)
        self.assertEqual(motion['arrived_robots'][0],0)
        changed=g.copy();changed[t['follower_indices']]+=1000.
        cost_cfg=replace(cfg,collision_weight=0.,degree_weight=0.,path_weight=0.,speed_weight=0.)
        self.assertAlmostEqual(float(_smooth_cost_single(jnp.asarray(p),jnp.asarray(s),jnp.asarray(g),cost_cfg)),
            float(_smooth_cost_single(jnp.asarray(p),jnp.asarray(s),jnp.asarray(changed),cost_cfg)))

    def test_adaptive_core_can_switch_identities_and_remains_sound(self):
        from planning.run_experiment import exact_robustness
        # Permuting labels changes the deterministic certifying clique.
        a=np.zeros((6,6),bool);a[:3,:3]=True;np.fill_diagonal(a,False)
        for v,pair in [(3,[0,1]),(4,[1,2]),(5,[0,2])]:a[v,pair]=True;a[pair,v]=True
        permutation=np.array([3,4,5,0,1,2]);b=a[permutation][:,permutation]
        result=adaptive_support_certificate(np.stack((a,b)),2)
        self.assertTrue(result['passes'])
        self.assertGreaterEqual(result['distinct_core_sets'],2)
        for graph in [a,b]:
            r=exact_robustness(dict(features=np.zeros((6,2)),edge_index=np.stack(np.nonzero(graph))))
            self.assertGreaterEqual(r,2)

    def test_adaptive_certificate_does_not_accept_weak_bridge(self):
        a=np.zeros((6,6),bool);a[:3,:3]=True;a[3:,3:]=True;a[2,3]=a[3,2]=True;np.fill_diagonal(a,False)
        self.assertFalse(adaptive_support_certificate(a,2)['passes'])

    def test_waypoint_entrypoint_cannot_silently_skip_adaptive_certificate(self):
        from planning.svgd_cp_planner import plan
        cfg=PlannerConfig(3.,.25,3.,.05,2,adaptive_robust_core=True)
        with self.assertRaisesRegex(ValueError,'single_integrator'):
            plan(np.zeros((6,2)),np.zeros((6,2)),np.zeros((2,3,6,2)),None,cfg,1)


if __name__=='__main__':unittest.main()
