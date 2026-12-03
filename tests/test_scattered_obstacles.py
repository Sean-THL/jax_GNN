from dataclasses import replace
import unittest
import numpy as np
from planning.scattered_obstacles import scene,flow_controls,center_route
from planning.svgd_cp_planner import PlannerConfig
from planning.obstacles import obstacle_check


class ScatteredTests(unittest.TestCase):
    def test_editable_nine_pillar_layout_has_clear_bounded_proposals(self):
        import json
        from pathlib import Path
        from planning.scattered_obstacles import configured_scene
        setup=json.loads((Path(__file__).parents[1]/'planning/examples/scattered_obstacles_editable.json').read_text())
        s,g,c,w,b,rb=configured_scene(setup['geometry'])
        self.assertEqual(len(c),9)
        self.assertTrue(any(x==0 and y==0 for x,y,r in c))
        cfg=replace(PlannerConfig(**setup['planner']),circular_obstacles=c,rectangular_obstacles=w,workspace_bounds=b)
        controls,_=flow_controls(s,g,2,320,cfg,route_bounds=rb)
        self.assertLessEqual(np.linalg.norm(controls,axis=-1).max(),cfg.maximum_speed+1e-5)
        for u in controls:
            self.assertTrue(obstacle_check(s,s+cfg.sampling_time*np.cumsum(u,axis=0),cfg)['clear'])
        bad=dict(setup['geometry'],circles=[[0,0,-1]])
        with self.assertRaises(ValueError):configured_scene(bad)

    def test_layout_reproducible_and_varied(self):
        a=scene();b=scene()
        for x,y in zip(a,b):np.testing.assert_allclose(x,y)
        start,goal,circles,bounds=a
        self.assertEqual(len(circles),7)
        self.assertGreater(np.ptp(np.asarray(circles)[:,2]),.1)
        self.assertGreater(np.ptp(np.asarray(circles)[:,0]),8.)
        self.assertGreater(np.ptp(np.asarray(circles)[:,1]),4.)
        self.assertAlmostEqual(float((goal.mean(0)-start.mean(0))[0]),20.,delta=.1)

    def test_continuous_routes_clear_and_velocity_bounded(self):
        start,goal,circles,bounds=scene()
        cfg=PlannerConfig(3.,.25,3.,.05,10,dynamics='single_integrator',robot_radius=.1,
            circular_obstacles=circles,workspace_bounds=bounds,collision_filter=False,fixed_goal=False)
        u,metadata=flow_controls(start,goal,5,320,cfg)
        self.assertTrue(all(not m['prescribed_holds'] for m in metadata))
        self.assertLessEqual(np.linalg.norm(u,axis=-1).max(),3.+1e-5)
        for control in u:
            p=start+.05*np.cumsum(control,axis=0)
            self.assertTrue(obstacle_check(start,p,cfg)['clear'])
            np.testing.assert_allclose(p[-1],goal,atol=1e-5)
        with self.assertRaises(ValueError):flow_controls(start,goal,2,10,cfg)

    def test_roadmap_does_not_cut_through_a_pillar(self):
        route=center_route([-4.,0.],[4.,0.],[(0.,0.,1.)],[-6.,-5.,6.,5.],.5)
        self.assertGreater(len(route),2)
        cfg=PlannerConfig(3.,.25,3.,1.,0,dynamics='single_integrator',robot_radius=.1,circular_obstacles=((0.,0.,1.),))
        self.assertTrue(obstacle_check(route[0,None],route[1:,None],cfg)['clear'])



class BorderedFieldTests(unittest.TestCase):
    def setup_field(self):
        from planning.scattered_obstacles import bordered_scene
        s,g,c,w,b,rb=bordered_scene()
        cfg=PlannerConfig(3.,.25,3.,.05,10,dynamics='single_integrator',robot_radius=.1,
            circular_obstacles=c,rectangular_obstacles=w,workspace_bounds=b,collision_filter=False,fixed_goal=False)
        return s,g,cfg,rb

    def test_both_outer_bypasses_are_blocked(self):
        from planning.scattered_obstacles import traversal_check
        s,g,cfg,_=self.setup_field()
        for y in (-4.5,4.5):
            detour=np.stack((np.column_stack((np.full(len(s),-9.),np.full(len(s),y))),
                np.column_stack((np.full(len(s),9.),np.full(len(s),y))),g))
            self.assertFalse(obstacle_check(s,detour,cfg)['clear'])
            self.assertFalse(traversal_check(s,detour,cfg)['all_robots_through_field'])

    def test_all_agents_cross_inner_passages(self):
        from planning.scattered_obstacles import traversal_check
        s,g,cfg,rb=self.setup_field();controls,_=flow_controls(s,g,3,320,cfg,route_bounds=rb)
        for u in controls:
            p=s+.05*np.cumsum(u,axis=0)
            self.assertTrue(obstacle_check(s,p,cfg)['clear'])
            result=traversal_check(s,p,cfg)
            self.assertTrue(result['all_robots_through_field'])
            self.assertEqual(result['robots_exited_right'],50)
            self.assertTrue(all(g['robots_crossed']==50 for g in result['gates']))
        self.assertFalse(cfg.fixed_goal);self.assertFalse(cfg.collision_filter)

    def test_returning_to_start_is_not_a_completed_traversal(self):
        from planning.scattered_obstacles import traversal_check
        s,g,cfg,rb=self.setup_field();controls,_=flow_controls(s,g,2,320,cfg,route_bounds=rb)
        p=s+.05*np.cumsum(controls[0],axis=0)
        result=traversal_check(s,np.concatenate((p,p[::-1])),cfg)
        self.assertFalse(result['all_robots_through_field'])
        self.assertEqual(result['robots_exited_right'],0)

if __name__=='__main__':unittest.main()
