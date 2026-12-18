"""GPU energy of any command, to measure what the environment section leaves at ND (trainings).

Wraps a command, samples the power of every GPU with nvidia-smi every 200 ms while it runs (the
method of ops/generation_cost.py and multi_llm/evaluate_cascade.py), measures the idle power
first, and appends one line to ops/results/energy_runs.jsonl: duration, mean power, Wh raw and
above idle, gCO2e for several emission factors, and the other processes on the GPU.

The Wh are a LOWER BOUND: on a DGX Spark the GPU counters report about 31 % of the energy drawn by
the board (GB10Bench, arXiv:2612.26400), and the rest of the machine is not counted. The line
also gives a whole-board estimate (raw Wh / 0.31), which is an estimate [E], not a measure.

Run on a machine with an NVIDIA GPU, the command after "--":
    uv run python ops/energy_meter.py --label diffusion_d64_b2a -- \
        uv run python diffusion.py --steps 150000 --channels 64 --blocks 2 --attention ...
"""

import argparse
import json
import platform
import shlex
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "ops/results/energy_runs.jsonl"
PERIOD_MS = 200
IDLE_S = 15.0
# gCO2e/kWh. France 2024: ADEME Base Carbone V23.6, element 43642 (the factor of the report).
# EU 2024 and world 2024: IEA, Electricity Mid-Year Update 2025 (CC BY 4.0), for a GPU rented in
# an unknown place, such as the H100.
FACTORS = {"france_2024_ademe": 51.9, "eu_2024_iea": 175.0, "world_2024_iea": 445.0}
NVML_SHARE = 0.31  # share of the board energy the GPU counters report on a DGX Spark (GB10Bench)


def nvidia_smi() -> Iterator[float]:
    """Total power of all GPUs, in W, once per period, until the generator is closed."""
    process = subprocess.Popen(
        ["nvidia-smi", "--query-gpu=index,power.draw", "--format=csv,noheader,nounits",
         "-lms", str(PERIOD_MS)],
        stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True)
    total, seen = 0.0, set()
    try:
        for line in process.stdout:
            try:
                index, watts = (part.strip() for part in line.split(","))
                watts = float(watts)
            except ValueError:
                continue  # banner, blank line, or "[N/A]"
            if index in seen:  # a new tick starts: the previous one is complete
                yield total
                total, seen = 0.0, set()
            seen.add(index)
            total += watts
    finally:
        process.terminate()


class Sampler:
    """Reads a power source in a thread; `samples` holds (seconds since start, W)."""

    def __init__(self, source: Callable[[], Iterator[float]] = nvidia_smi):
        self.samples: list[tuple[float, float]] = []
        self._stop = threading.Event()
        self._source = source()
        self._start = time.monotonic()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        for watts in self._source:
            self.samples.append((time.monotonic() - self._start, watts))
            if self._stop.is_set():
                break
        self._source.close()

    def stop(self) -> list[tuple[float, float]]:
        self._stop.set()
        self._thread.join(timeout=5)
        return self.samples


def energy_wh(samples: list[tuple[float, float]]) -> float:
    """Trapezoidal integral of the power over time, in Wh."""
    pairs = zip(samples, samples[1:], strict=False)  # consecutive samples
    joules = sum((t1 - t0) * (w0 + w1) / 2 for (t0, w0), (t1, w1) in pairs)
    return joules / 3600


def mean_power(samples: list[tuple[float, float]]) -> float:
    return sum(w for _, w in samples) / len(samples) if samples else float("nan")


def summarise(label: str, command: list[str], samples: list[tuple[float, float]],
              seconds: float, idle_w: float, returncode: int, gpu_apps: str = "") -> dict:
    """One line of energy_runs.jsonl. Statuses: [M] measured, [C] computed, [E] estimated."""
    raw = energy_wh(samples)
    above = max(0.0, raw - idle_w * seconds / 3600)
    return {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": platform.node(),
        "label": label,
        "command": shlex.join(command),
        "returncode": returncode,
        "seconds": round(seconds, 1),  # [M]
        "samples": len(samples),
        "idle_w": round(idle_w, 2),  # [M]
        "mean_w": round(mean_power(samples), 2),  # [M]
        "wh_raw": round(raw, 4),  # [M], lower bound
        "wh_above_idle": round(above, 4),  # [C]
        "wh_board_estimate": round(raw / NVML_SHARE, 4),  # [E], DGX Spark only
        "gco2e_raw": {name: round(raw * f / 1000, 4) for name, f in FACTORS.items()},  # [C]
        "gpu_apps": gpu_apps,
    }


def gpu_apps() -> str:
    """Other processes on the GPU, so a shared GPU is visible in the line."""
    try:
        return subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader"], capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"


def run(label: str, command: list[str], idle_s: float = IDLE_S,
        source: Callable[[], Iterator[float]] = nvidia_smi) -> dict:
    """Idle power for idle_s, then the command under the sampler; returns the summary line."""
    idle = Sampler(source)
    time.sleep(idle_s)
    idle_w = mean_power(idle.stop())
    apps = gpu_apps() if source is nvidia_smi else ""
    sampler = Sampler(source)
    start = time.monotonic()
    returncode = subprocess.call(command)
    seconds = time.monotonic() - start
    return summarise(label, command, sampler.stop(), seconds, idle_w, returncode, apps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--label", required=True, help="name of the run, e.g. diffusion_d64_b2a")
    parser.add_argument("--idle", type=float, default=IDLE_S, help="seconds of idle measurement")
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- then the command to run")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give the command after --")
    line = run(args.label, command, args.idle)
    with open(args.out, "a") as f:
        f.write(json.dumps(line) + "\n")
    print(json.dumps(line, indent=1))
    sys.exit(line["returncode"])
