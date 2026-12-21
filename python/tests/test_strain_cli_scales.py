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
