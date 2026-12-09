import itertools,unittest
import numpy as np
from planning.robustness_milp import robustness_bounds
from planning.run_experiment import exact_robustness


class RobustnessMILPTests(unittest.TestCase):
    def check_graph(self,a):
        record=dict(features=np.zeros((len(a),2)),edge_index=np.stack(np.nonzero(a)))
        expected=exact_robustness(record);actual=robustness_bounds(a,time_limit=5)
        self.assertTrue(actual['exact'],actual)
        self.assertEqual(actual['robustness'],expected)
        if 'witness_sets' in actual:
            sets=actual['witness_sets'];self.assertTrue(set(sets[0]).isdisjoint(sets[1]))
            degree=a.sum(1);reach=[]
            for group in sets:reach.append(max(degree[i]-a[i,group].sum() for i in group))
            self.assertEqual(max(reach),expected)

    def test_all_four_node_graphs_match_independent_exhaustive_check(self):
        pairs=list(itertools.combinations(range(4),2))
        for mask in range(1<<len(pairs)):
            a=np.zeros((4,4),int)
            for k,(i,j) in enumerate(pairs):
                if mask>>k&1:a[i,j]=a[j,i]=1
            self.check_graph(a)

    def test_random_five_to_eight_node_graphs_match_exhaustive_check(self):
        rng=np.random.default_rng(9)
        for n in range(5,9):
            for probability in [.25,.5,.75,.9]:
                for _ in range(3):
                    a=np.triu(rng.random((n,n))<probability,1);a=a|a.T;self.check_graph(a.astype(int))

    def test_cycle_forces_milp_search_and_matches_exhaustive_result(self):
        a=np.zeros((6,6),int)
        for i in range(6):a[i,(i+1)%6]=a[(i+1)%6,i]=1
        result=robustness_bounds(a)
        self.assertEqual(result['method'],'mixed_integer_optimization')
        self.assertTrue(result['exact']);self.assertEqual(result['robustness'],1)
        self.check_graph(a)

    def test_complete_25_node_graph_and_invalid_inputs(self):
        a=np.ones((25,25),int)-np.eye(25,dtype=int)
        self.assertEqual(robustness_bounds(a)['robustness'],13)
        for a in [np.eye(3),np.array([[0,1],[0,0]]),np.full((3,3),.5)]:
            with self.assertRaises(ValueError):robustness_bounds(a)


if __name__=='__main__':unittest.main()
