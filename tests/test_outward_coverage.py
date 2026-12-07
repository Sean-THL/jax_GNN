from dataclasses import replace
import unittest
import numpy as np
import jax
import jax.numpy as jnp
from planning.outward_coverage import CoverageConfig,cost_components,trajectory_cost,scene,proposals
from planning.control_integrator_planner import control_objective,plan_control_integrator
from planning.svgd_cp_planner import PlannerConfig
from planning.robust_growth import trajectory_certificate


class OutwardCoverageTests(unittest.TestCase):
    def test_equal_agents_no_roles_and_permutation_invariance(self):
        settings=CoverageConfig();s,_,_,task=scene(50,42,settings)
        self.assertEqual(task['objective_weights'],[1.]*50)
        for key in ['leader_indices','follower_indices','goal_mask','group_ids','core_indices']:
            self.assertNotIn(key,task)
        cost=lambda p:cost_components(p,settings)['total']
        self.assertAlmostEqual(float(cost(s)),float(cost(s[::-1])),places=3)
        np.testing.assert_allclose(np.asarray(jax.grad(cost)(s))[::-1],jax.grad(cost)(s[::-1]),atol=1e-4)

    def test_every_agent_has_outward_attraction_and_balanced_spread_is_preferred(self):
        settings=CoverageConfig()
        p=jnp.array([[1.,.2],[-1.,-.2],[.2,1.],[-.2,-1.]])
        grad=jax.grad(lambda x:cost_components(x,settings)['mean_attraction'])(p)
        self.assertTrue(np.all(np.sum(-np.asarray(grad)*np.asarray(p),axis=-1)>0))
        targets=np.asarray(settings.targets)
        clustered=targets[0]+np.array([[.1,.1],[-.1,.1],[.1,-.1],[-.1,-.1]])
        self.assertLess(float(cost_components(targets,settings)['total']),float(cost_components(clustered,settings)['total']))

    def test_custom_task_backpropagates_through_si_controls(self):
        cfg=PlannerConfig(3.,.25,3.,.05,1,dynamics='single_integrator',goal_weight=0.,degree_weight=0.,collision_weight=0.,path_weight=0.,speed_weight=0.,terminal_velocity_weight=0.,control_weight=0.)
        start=jnp.array([[1.,.1],[-1.,-.1],[.1,1.],[-.1,-1.]])
        u=jnp.zeros((4,4,2));settings=CoverageConfig()
        task=lambda p:trajectory_cost(p,settings)
        base=control_objective(u,start,start,cfg)
        self.assertAlmostEqual(float(base),0.)
        actual=jax.grad(lambda controls:control_objective(controls,start,start,cfg,task))(u)
        expected=.05*jax.grad(lambda p:cost_components(p,settings)['total'])(start)
        np.testing.assert_allclose(actual,np.broadcast_to(expected,u.shape),atol=1e-5)
        self.assertGreater(float(jnp.linalg.norm(actual)),0.)
        with self.assertRaisesRegex(ValueError,'task_signature'):
            plan_control_integrator(start,start,u[None],None,cfg,1,checkpoint_path='unused.npz',task_cost=task)

    def test_initial_scene_and_proposals_are_reproducible_and_bounded(self):
        settings=CoverageConfig();s,_,_,_=scene(50,42,settings)
        np.testing.assert_array_equal(s,scene(50,42,settings)[0])
        distances=np.linalg.norm(s[:,None]-s[None,:],axis=-1)+np.eye(50)*100
        self.assertGreaterEqual(distances.min(),.26)
        cfg=PlannerConfig(3.,.25,3.,.05,10,dynamics='single_integrator',adaptive_robust_core=True)
        u,meta=proposals(s,12,320,cfg,settings)
        self.assertLessEqual(np.linalg.norm(u,axis=-1).max(),3.)
        self.assertFalse(any(m['role_mask'] or m['prescribed_holds'] for m in meta))
        self.assertTrue(trajectory_certificate(s,s+.05*np.cumsum(u[0],axis=0),cfg)['passes'])
        self.assertGreater(np.linalg.norm(u[-1]),0.)


if __name__=='__main__':unittest.main()
