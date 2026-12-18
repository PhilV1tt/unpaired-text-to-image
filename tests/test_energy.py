"""Energy meter and footprint: arithmetic, statuses, and a wrapped command with a fake GPU."""

import json
import sys
import time
from pathlib import Path

import pytest

from ops import energy_meter, footprint


def test_energy_of_a_constant_power_is_power_times_time():
    samples = [(t / 10, 100.0) for t in range(37)]  # 100 W for 3.6 s
    assert energy_meter.energy_wh(samples) == pytest.approx(0.1)
    assert energy_meter.mean_power(samples) == 100.0


def test_energy_is_trapezoidal():
    assert energy_meter.energy_wh([(0.0, 0.0), (3600.0, 2.0)]) == pytest.approx(1.0)
    assert energy_meter.energy_wh([(0.0, 5.0)]) == 0.0  # one sample: no interval


def test_summary_subtracts_idle_and_gives_statuses():
    samples = [(float(t), 50.0) for t in range(73)]  # 50 W for 72 s = 1 Wh
    line = energy_meter.summarise("run", ["echo", "hi there"], samples, 72.0, 25.0, 0)
    assert line["wh_raw"] == pytest.approx(1.0)
    assert line["wh_above_idle"] == pytest.approx(0.5)
    assert line["wh_board_estimate"] == pytest.approx(1 / 0.31, rel=1e-3)
    assert line["gco2e_raw"]["france_2024_ademe"] == pytest.approx(0.0519, rel=1e-3)
    assert line["command"] == "echo 'hi there'"
    json.dumps(line)  # one JSONL line


def test_above_idle_is_never_negative():
    line = energy_meter.summarise("idle", ["true"], [(0.0, 10.0), (1.0, 10.0)], 1.0, 50.0, 0)
    assert line["wh_above_idle"] == 0.0


def fake_gpu():
    """30 W, one sample every 10 ms, like nvidia-smi -lms but faster."""
    while True:
        time.sleep(0.01)
        yield 30.0


def test_run_wraps_a_command_with_a_fake_gpu():
    command = [sys.executable, "-c", "import time; time.sleep(0.3)"]
    line = energy_meter.run("sleep", command, idle_s=0.1, source=fake_gpu)
    assert line["returncode"] == 0 and line["seconds"] >= 0.3
    assert line["idle_w"] == pytest.approx(30.0) and line["mean_w"] == pytest.approx(30.0)
    assert line["wh_raw"] == pytest.approx(30.0 * line["seconds"] / 3600, rel=0.2)
    assert line["samples"] > 10


def test_run_reports_a_failing_command():
    line = energy_meter.run("fail", [sys.executable, "-c", "raise SystemExit(3)"], idle_s=0.05,
                            source=fake_gpu)
    assert line["returncode"] == 3


def test_footprint_reads_the_served_model(tmp_path: Path):
    rows = [{"diffusion": "d64_b2a_cos.pt", "sampler": "DDIM 50", "wh_per_request": 0.03,
             "idle_w": 15.0, "date": "x"},
            {"diffusion": "d64_b2a_cos.pt", "sampler": "DDIM 25", "wh_per_request": 0.01,
             "idle_w": 15.0, "date": "y"}]
    path = tmp_path / "g.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert footprint.read_generation(path)["wh_per_request"] == 0.03
    with pytest.raises(ValueError):
        footprint.read_generation(path, ("other.pt", "DDIM 50"))


def test_request_usage_and_training_arithmetic():
    request = footprint.per_request({"wh_per_request": 0.03}, {"V2": 0.0005, "B1": 0.0112})
    assert request["V2"]["gpu_wh"] == pytest.approx(0.0305)
    assert request["V2"]["board_wh_estimate"] == pytest.approx(0.0305 / 0.31)
    assert request["B1"]["reading_share"] > request["V2"]["reading_share"]
    train = footprint.trainings()
    low, high = train["h100_kwh"]
    assert high == pytest.approx(2 * low)  # 700 W against 350 W
    assert train["h100"]["diffusion_d128_100M"]["seconds"] == 6 * 3600 + 52 * 60
    year = footprint.usage({"central": 1600}, request, (1.0, 2.0))["central"]
    assert year["requests"] == 100
    assert year["gpu_kwh"] == pytest.approx(100 * 0.0305 / 1000)
    assert year["years_to_equal_h100"][1] == pytest.approx(2 * year["years_to_equal_h100"][0])


def test_footprint_on_the_committed_results():
    f = footprint.build()
    assert f["request"]["V2"]["gpu_wh"] < f["request"]["B1"]["gpu_wh"]
    assert f["request"]["V2"]["reading_share"] < 0.05  # the images, not the reading, dominate
    assert f["idle_year"]["gpu_kwh"] > f["usage"]["optimiste"]["board_kwh_estimate"]
    assert "Entraînements sur les DGX Spark" in footprint.markdown(f)
