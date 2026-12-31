"""Invalid strain scales should fail before reading measurement data."""
import pytest

from lithora import cli


@pytest.mark.parametrize("scales", ["0.5,0", "-1", "0.5,nan", "inf", "0.5,", "wide"])
def test_strain_cli_rejects_malformed_scales(monkeypatch, capsys, scales):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid scales reached the input loader")

    monkeypatch.setattr(cli, "_load_field", unexpected)
    with pytest.raises(SystemExit) as error:
        cli.main(["strain", "--lat", "40", "--lon", "-80", f"--scales={scales}"])
    assert error.value.code == 2
    assert "comma-separated positive finite scales" in capsys.readouterr().err


def test_strain_cli_preserves_supplied_scale_order_and_defaults():
    parser = cli.build_parser()
    base = ["strain", "--lat", "40", "--lon", "-80"]
    assert parser.parse_args(base).scales == [0.3, 0.5, 1.0, 1.5, 2.0]
    assert parser.parse_args(base + ["--scales=2, .7, 0.25"]).scales == [2, .7, .25]


def test_strain_cli_includes_stations_across_the_antimeridian(monkeypatch, capsys):
    import json
    from types import SimpleNamespace
    import numpy as np
    from lithora.strain import strain_rate_at

    lat, unwrapped = np.meshgrid(np.linspace(-0.2, 0.2, 9), np.linspace(179.6, 180.4, 9))
    lat, unwrapped = lat.ravel(), unwrapped.ravel()
    lon = (unwrapped + 180.0) % 360.0 - 180.0
    vel = np.zeros((lat.size, 2))
    class Field:
        def eligible(self, _years):
            return self
        def arrays(self):
            return {"lat": lat, "lon": lon, "vel_en": vel}

    monkeypatch.setattr(cli, "_load_field", lambda _frame: Field())
    cli.cmd_strain(SimpleNamespace(lat=0.0, lon=179.95, frame="test", min_years=0, scales=[0.5]))
    report = json.loads(capsys.readouterr().out)
    expected = strain_rate_at(0.0, 179.95, lat, lon, vel, 0.5)
    assert report["sweep"][0]["n_effective"] == round(expected.n_effective, 1)
