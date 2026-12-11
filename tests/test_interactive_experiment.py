"""Geometry proof must not mistake an open passage or a detour for blockage."""
from dataclasses import replace
import unittest
import numpy as np
from planning.svgd_cp_planner import PlannerConfig
from planning.interactive_experiment import blockage,route_controls
from planning.obstacles import obstacle_check


def config(**changes):
    base=PlannerConfig(communication_radius=3,minimum_separation=.25,maximum_speed=3,
        sampling_time=.05,required_robustness=1,dynamics='single_integrator',robot_radius=.1,
        workspace_bounds=(-5,-4,5,4),obstacle_margin=.05)
    return replace(base,**changes)


class InteractiveExperimentTests(unittest.TestCase):
    def test_proof_distinguishes_wall_from_open_gap(self):
        start=np.array([[-3.,0.]]);goal=-start
        assert blockage(start,goal,config(rectangular_obstacles=((-0.4,-4,.4,4),)))['robot_ids']==[1]
        assert blockage(start,goal,config(rectangular_obstacles=((-0.4,-4,.4,-.4),(-.4,.4,.4,4)))) is None
        assert blockage(start,start,config(rectangular_obstacles=((-0.4,-4,.4,4),))) is None
        # A tolerance ball overlapping the starting side is not proved unreachable.
        assert blockage(start,np.array([[.1,0.]]),config(rectangular_obstacles=((-0.4,-4,.4,4),)),.5) is None

    def test_circle_detour_and_spanning_circle(self):
        start=np.array([[-3.,0.]]);goal=-start
        assert blockage(start,goal,config(circular_obstacles=((0.,0.,1.),))) is None
        assert blockage(start,goal,config(circular_obstacles=((0.,0.,4.),))) is not None
        cfg=config(circular_obstacles=((0.,0.,1.),))
        controls,metadata=route_controls(start,goal,cfg,2,160,42)
        assert not metadata['straight_fallback_robot_ids']
        for u in controls:
            path=start+cfg.sampling_time*np.cumsum(u,axis=0)
            assert obstacle_check(start,path,cfg)['clear']
            np.testing.assert_allclose(path[-1],goal,atol=2e-5)
            assert np.linalg.norm(u,axis=-1).max()<=cfg.maximum_speed+1e-6

if __name__ == "__main__":
    unittest.main()
