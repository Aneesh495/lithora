import json
import numpy as np
import pytest

from lithora import cli
from lithora.evaluate import Fold
from lithora.gp import GPResidual
from test_gp_block_covariance import _fixture, _unit


def test_grid_scores_match_independent_dense_log_likelihood():
    lat, lon, vel, cov, _, _ = _fixture()
    best, records = GPResidual.fit_grid(lat, lon, vel, cov,
                                       length_scales_deg=[12, 4, 12],
                                       signal_stds_mm_yr=[3, 1],
                                       noise_floor_mm_yr=.1)
    u = _unit(lat, lon)
    dist2 = np.sum((u[:,None,:]-u[None,:,:])**2,axis=2)
    ref_scores = []
    for row in records:
        model = GPResidual.fit(lat, lon, vel, cov, row["length_scale_deg"],
                               row["signal_std_mm_yr"], .1)
        kernel = row["signal_std_mm_yr"]**2*np.exp(-dist2/(2*np.radians(row["length_scale_deg"])**2))
        K = np.kron(kernel,np.eye(2))
        for i, block in enumerate(cov):
            K[2*i:2*i+2,2*i:2*i+2] += block
        K += np.eye(2*len(lat))*1e-9
        r = model.residual_en.reshape(-1)
        sign, logdet = np.linalg.slogdet(K)
        assert sign == 1
        ref = -.5*(r@np.linalg.solve(K,r)+logdet+len(r)*np.log(2*np.pi))
        assert row["log_likelihood"] == pytest.approx(ref,abs=1e-9)
        ref_scores.append(ref)
    assert len(records) == 4
    assert best.log_marginal_likelihood() == pytest.approx(max(ref_scores),abs=1e-9)
    with pytest.raises(ValueError):
        GPResidual.fit_grid(lat,lon,vel,cov,length_scales_deg=range(1,18),signal_stds_mm_yr=[1])


def test_spatial_cli_tunes_on_training_rows_only(monkeypatch, capsys):
    n = 48
    lat = 35.+ np.arange(n)%8
    lon = -100.+ np.arange(n)//8
    vel = np.column_stack((np.sin(lat),np.cos(lon)))
    cov = np.broadcast_to(np.eye(2),(n,2,2)).copy()
    class Field:
        def eligible(self, _years): return self
        def arrays(self):
            return {"lat":lat,"lon":lon,"vel_en":vel,"cov_en":cov}
    folds = [Fold(np.arange(24),np.arange(24,48),0),
             Fold(np.arange(24,48),np.arange(24),0)]
    monkeypatch.setattr(cli, "_load_field", lambda _frame: Field())
    monkeypatch.setattr(cli, "spatial_block_folds", lambda *_a, **_kw: folds)
    original = GPResidual.fit_grid
    observed = []
    def spy(cls, lats, lons, velocities, covariance, **kwargs):
        observed.append(np.column_stack((lats,lons,velocities)))
        return original(lats,lons,velocities,covariance,**kwargs)
    monkeypatch.setattr(GPResidual,"fit_grid",classmethod(spy))
    args = cli.build_parser().parse_args(["spatial-evaluate","--region","na",
                                          "--gp-length-scales=2,4","--gp-signal-stds=1,2"])
    cli.cmd_spatial_evaluate(args)
    output = json.loads(capsys.readouterr().out)
    assert len(output["gp_selection"]) == 2
    for i, fold in enumerate(folds):
        np.testing.assert_array_equal(observed[i],np.column_stack((lat,lon,vel))[fold.train_idx])
        receipt = output["gp_selection"][i]
        assert receipt["n_train"] == 24 and len(receipt["candidates"]) == 4
        assert receipt["selected"]["log_likelihood"] == max(row["log_likelihood"] for row in receipt["candidates"])
