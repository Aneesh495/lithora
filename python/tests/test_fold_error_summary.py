"""Compare pooled and equal-fold spatial error under unequal station support."""
import math
import unittest
import numpy as np

from lithora.evaluate import fold_error_summary

class FoldErrorTests(unittest.TestCase):
    def test_rare_fold_error_survives_station_replication(self):
        for count in (1,10,10000):
            report=fold_error_summary([(2,count,0.0),(7,1,10.0)])
            self.assertAlmostEqual(report["station_pooled_rmse"],10/math.sqrt(count+1))
            self.assertAlmostEqual(report["balanced_fold_rmse"],10/math.sqrt(2))
            self.assertEqual(report["worst_fold"],{"fold":7,"stations":1,"rmse":10.0})
            self.assertEqual(report["total_stations"],count+1)

    def test_equal_risk_and_invalid_fold_metadata(self):
        report=fold_error_summary([(1,1,2),(4,100,2)])
        self.assertEqual(report["station_pooled_rmse"],2)
        self.assertEqual(report["balanced_fold_rmse"],2)
        for rows in ([],[(1,0,2)],[(1,3,float("nan"))],[(1,3,-1)],[(1,1,2),(1,2,3)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                fold_error_summary(rows)

    def test_cli_grouping_reports_real_fold_support(self):
        from lithora import cli
        from unittest.mock import patch, MagicMock
        from types import SimpleNamespace
        from contextlib import redirect_stdout
        import io,json
        from lithora.evaluate import Fold
        field=MagicMock()
        field.eligible.return_value=field
        data=np.zeros((101,2))
        field.arrays.return_value={"lat":np.arange(101),"lon":np.zeros(101),"vel_en":data,"cov_en":np.zeros((101,2,2))}
        model=MagicMock()
        def predict(lat,lon,**kw):
            pred=np.zeros((len(lat),2))
            if len(lat)==1:pred[0,0]=10
            return (pred,np.ones_like(pred)) if kw else pred
        model.predict.side_effect=predict
        folds=[Fold(np.arange(10),np.arange(100),0),Fold(np.arange(100),np.array([100]),0)]
        args=SimpleNamespace(frame="mock",min_years=1,region="all",folds=2,buffer=1,bandwidth=1)
        with patch.object(cli,"_load_field",return_value=field), patch.object(cli,"spatial_block_folds",return_value=folds), patch.object(cli,"distance_to_training",side_effect=lambda lat,*a:np.zeros(len(lat))), patch.object(cli.RigidOnly,"fit",return_value=model), patch.object(cli.NearestNeighbor,"fit",return_value=model), patch.object(cli.LocalRegression,"fit",return_value=model), patch.object(cli.GPResidual,"fit",return_value=model), redirect_stdout(io.StringIO()) as out:
            cli.cmd_spatial_evaluate(args)
        report=json.loads(out.getvalue())
        self.assertEqual(report["fold_rank_stability"]["all_stations"]["winners"], ["gp", "local", "nn", "rigid"])
        self.assertEqual(report["fold_rank_stability"]["winner_changes"], [])
        for name in ("rigid","nn","local","gp"):
            summary=report["fold_rmse_diagnostics"][name]
            self.assertAlmostEqual(summary["station_pooled_rmse"],10/math.sqrt(101))
            self.assertEqual(summary["worst_fold"],{"fold":1,"stations":1,"rmse":10.0})
            self.assertEqual(report["vector_rmse_mm_yr"][name],5.0)
