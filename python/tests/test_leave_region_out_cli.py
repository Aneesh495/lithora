"""Run the actual hold-out CLI against a locally generated velocity file."""
import json
import os
from pathlib import Path
import subprocess
import sys


def _invoke(cache_root, train, test):
    src = Path(__file__).resolve().parents[1] / "src"
    env = {**os.environ, "PYTHONPATH": str(src)}
    return subprocess.run(
        [sys.executable, "-m", "lithora.cli", "leave-region-out",
         "--train-region", train, "--test-region", test],
        cwd=cache_root, env=env, text=True, capture_output=True, check=False,
    )


def _write_velocities(root):
    cache = root / "data" / "raw" / "gnss"
    cache.mkdir(parents=True)
    rows = []
    # Two of the public command's known, disjoint regional boxes.
    for group, lat, lon in (("NA", 37, -100), ("EU", 48, 11)):
        for i in range(12):
            values = [
                f"{group}{i:02d}", "MIDAS5", "2010", "2024", "14", "4500", "4500",
                "6000", "0.003", "0.005", "0", "0.0005", "0.0005", "0.001",
                *["0"] * 10, str(lat + (i % 4) * 0.4), str(lon + (i // 4) * 0.5), "0",
            ]
            rows.append(" ".join(values))
    (cache / "midas.IGS14.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_leave_region_out_rejects_shared_stations(tmp_path):
    _write_velocities(tmp_path)
    for train, test in (("na", "na"), ("all", "na"), ("na", "all")):
        proc = _invoke(tmp_path, train, test)
        assert proc.returncode == 2, proc.stdout + proc.stderr
        assert json.loads(proc.stdout) == {
            "error": "training and test regions share stations",
            "n_shared": 12,
        }
        assert proc.stderr == ""


def test_leave_region_out_accepts_disjoint_regions(tmp_path):
    _write_velocities(tmp_path)
    proc = _invoke(tmp_path, "na", "eu")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["n_train"] == summary["n_test"] == 12
    assert summary["median_test_distance_to_train_deg"] > 0
