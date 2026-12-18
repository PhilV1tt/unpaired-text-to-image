"""Energy of the trainings, calculated from logged durations and GPU power readings.

Nothing sampled power during the trainings, so this is a calculation, not a measurement:
energy = time a machine was training x GPU power read once by hand during a training.
- DGX Spark: ops/results/training_runs.csv lists every training log still on the two machines
  with its creation and last-write time. Runs overlap, so the time counted per machine is the
  union of the intervals. A log that was resumed counts the pause too: an upper value.
- Rented H100: the duration of each run comes from its own log (multi_llm/results/*_test.json
  for the small model).
The GPU counter leaves out the rest of the machine (GB10Bench, arXiv:2612.26400): the GPU energy
is a lower bound and the board figure an estimate. Not covered: the two diffusion trainings of
2 December (no log left), generation and evaluation runs, the Claude API calls.

Run: uv run python ops/training_energy.py
"""

import csv
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent.parent
RUNS = ROOT / "ops/results/training_runs.csv"
OUT = ROOT / "ops/results/training_energy.json"

SPARK_GPU_W = 49.62  # nvidia-smi, one reading at 96 % load, d64_b2a_cos training, 17 Dec 2026
SPARK_BOARD_W = 123.0  # board input power under load, GB10Bench (arXiv:2612.26400)
H100_GPU_W = 307.33  # nvidia-smi, one reading at 99 % load, d128_b2a_cos training, limit 310 W
D128_SECONDS = (6 * 60 + 52) * 60  # d128_b2a_cos, 180 000 steps, from its training log
SMALL_LM_RUNS = ["r1_all", "r1_long", "r2_all"]  # trained at the same time on one H100
REQUEST_WH = 0.0341  # one request of 16 images, DDIM 50, ops/results/generation_cost.jsonl
G_PER_KWH = 51.9  # gCO2e/kWh, France 2024, ADEME Base Carbone V23.6, element 43642


def union_seconds(intervals: list[tuple[float, float]]) -> float:
    """Total time covered by intervals (start, end) that may overlap."""
    total, covered_until = 0.0, float("-inf")
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, covered_until))
        covered_until = max(covered_until, end)
    return total


if __name__ == "__main__":
    intervals: dict[str, list[tuple[float, float]]] = {}
    final_hours = 0.0  # h, training of the deployed diffusion model
    with open(RUNS, newline="") as file:
        for row in csv.DictReader(file):
            start = datetime.fromisoformat(row["start"]).timestamp()
            end = datetime.fromisoformat(row["end"]).timestamp()
            intervals.setdefault(row["machine"], []).append((start, end))
            if row["log"].endswith("d64_b2a_cos.log"):
                final_hours = (end - start) / 3600

    rows = []
    for machine, spans in sorted(intervals.items()):
        hours = union_seconds(spans) / 3600  # s -> h
        gpu_kwh = hours * SPARK_GPU_W / 1000  # h x W -> kWh
        rows.append({
            "where": f"DGX Spark {machine}, France", "runs": len(spans),
            "hours": round(hours, 2), "gpu_w": SPARK_GPU_W, "gpu_kwh": round(gpu_kwh, 3),
            "board_kwh_estimate": round(hours * SPARK_BOARD_W / 1000, 3),
            "gpu_gco2e": round(gpu_kwh * G_PER_KWH, 1),
        })  # fmt: skip

    small = []  # s, training time of each small-model run
    for name in SMALL_LM_RUNS:
        meta = json.loads((ROOT / f"multi_llm/results/{name}_test.json").read_text())["meta"]
        small.append(meta["train_seconds"])
    for where, runs, seconds, status in [
        ("rented H100, EU-RO-1, d128_b2a_cos", 1, D128_SECONDS, "power read on this run"),
        ("rented H100, US-GA-2, small model", 3, max(small), "power not read, H100 value assumed"),
    ]:
        hours = seconds / 3600
        rows.append({
            "where": where, "runs": runs, "hours": round(hours, 2), "gpu_w": H100_GPU_W,
            "gpu_kwh": round(hours * H100_GPU_W / 1000, 3), "status": status,
            "gpu_gco2e": None,  # data centre outside France: no sourced factor
        })  # fmt: skip

    total = {
        "final_model_hours": round(final_hours, 2),
        "final_model_gpu_kwh": round(final_hours * SPARK_GPU_W / 1000, 3),
        "final_model_in_requests": round(final_hours * SPARK_GPU_W / REQUEST_WH),
        "final_model_gpu_gco2e": round(final_hours * SPARK_GPU_W / 1000 * G_PER_KWH, 1),
        "gpu_kwh": round(sum(r["gpu_kwh"] for r in rows), 2),
        "spark_gpu_kwh": round(sum(r["gpu_kwh"] for r in rows if "Spark" in r["where"]), 2),
        "spark_board_kwh_estimate": round(sum(r.get("board_kwh_estimate", 0) for r in rows), 2),
        "spark_gpu_gco2e": round(sum(r["gpu_gco2e"] or 0 for r in rows), 1),
        "spark_hours": round(sum(r["hours"] for r in rows if "Spark" in r["where"]), 1),
    }
    OUT.write_text(json.dumps({"rows": rows, "total": total}, indent=1) + "\n")
    for r in rows:
        print(f"{r['where']:38s} {r['runs']:2d} runs {r['hours']:7.2f} h {r['gpu_kwh']:7.3f} kWh")
    print(total)
