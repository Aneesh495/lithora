import unittest
import math
import numpy as np
from lithora.evaluate import fold_rank_stability


class FoldRankStabilityTest(unittest.TestCase):
    def test_pooled_winner_changes_when_dominant_fold_is_removed(self):
        models={'a':[(0,100,1),(1,5,4),(2,5,4),(3,5,4)],
                'b':[(0,100,2),(1,5,1),(2,5,1),(3,5,1)]}
        result=fold_rank_stability(models)
        self.assertEqual(result['all_stations']['winners'],['a'])
        self.assertEqual(result['equal_folds']['winners'],['b'])
        self.assertEqual(result['leave_one_fold_out'][0]['winners'],['b'])
        self.assertEqual(result['winner_changes'],[0])
        for entry in result['leave_one_fold_out']:
            for name,rows in models.items():
                expanded=[r for fold,n,r in rows if fold!=entry['omitted_fold'] for _ in range(n)]
                self.assertAlmostEqual(entry['pooled_rmse'][name],math.sqrt(np.mean(np.square(expanded))))

    def test_ties_missing_support_and_single_fold(self):
        row=[(0,3,2)]
        r=fold_rank_stability({'z':row,'a':row})
        self.assertEqual(r['all_stations']['winners'],['a','z'])
        self.assertEqual(r['leave_one_fold_out'],[])
        with self.assertRaises(ValueError): fold_rank_stability({'a':row,'b':[(0,4,2)]})
        with self.assertRaises(ValueError): fold_rank_stability({'a':row,'b':[(1,3,2)]})
