"""Energy and carbon footprint of the project: inference measured, trainings calculated, usage.

Reads the measured inference energy (ops/results/generation_cost.jsonl, multi_llm/results/
cascade_test.json) and the image volumes of the business case (docs/02_hypotheses_roi.csv), then
computes, with the status of every number:
    [M] measured (GPU counter, lower bound)   [C] computed from measured values
    [E] estimated (an assumption enters)      [ND] no source
1. one request: reading (cascade V2, or large model alone B1) + 16 images, GPU and whole board;
2. the trainings: GPU kWh calculated by ops/training_energy.py (logged durations x one power
   reading), on the DGX Sparks and on the rented H100;
3. one year of use for each scenario of the business case, and how many years of use equal the
   GPU energy of the trainings;
4. the sensitivity of the grams to the emission factor.
Writes ops/results/footprint.json and prints a Markdown table.

Run: uv run python ops/footprint.py
"""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GENERATION = ROOT / "ops/results/generation_cost.jsonl"
CASCADE = ROOT / "multi_llm/results/cascade_test.json"
ROI = ROOT / "docs/02_hypotheses_roi.csv"
TRAINING = ROOT / "ops/results/training_energy.json"  # written by ops/training_energy.py
OUT = ROOT / "ops/results/footprint.json"

MODEL = ("d64_b2a_cos.pt", "DDIM 50")  # the model and sampler the API serves (README)
IMAGES_PER_REQUEST = 16
FACTORS = {  # gCO2e/kWh
    "france_2024_ademe": 51.9,  # ADEME Base Carbone V23.6, element 43642, +-10 %
    "france_2025_ademe": 46.1,  # same source, sensitivity of the report
    "eu_2024_iea": 175.0,  # IEA, Electricity Mid-Year Update 2025
    "world_2024_iea": 445.0,  # IEA, Electricity Mid-Year Update 2025
}
HOURS_PER_YEAR = 8760
BOARD_IDLE_W = 59.0  # DGX Spark board at idle, GB10Bench as cited in the report [E]
NVML_SHARE = 0.31  # GPU counter / board energy on a DGX Spark (GB10Bench, arXiv:2612.26400) [E]


def read_generation(path: Path = GENERATION, model: tuple[str, str] = MODEL) -> dict:
    """The last measured line of the served model and sampler."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if (r["diffusion"], r["sampler"]) == model]
    if not rows:
        raise ValueError(f"no line for {model} in {path}")
    return rows[-1]


def read_cascade(path: Path = CASCADE) -> dict:
    summary = json.loads(path.read_text())["summary"]
    return {name: summary[name]["raw_wh_per_request"] for name in ("B0", "B1", "V2", "V2opt")}


def read_volumes(path: Path = ROI) -> dict[str, int]:
    with open(path) as f:
        return {row["scenario"]: int(row["vol"]) for row in csv.DictReader(f)}


def grams(wh: float) -> dict[str, float]:
    return {name: wh * factor / 1000 for name, factor in FACTORS.items()}


def per_request(generation: dict, reading: dict) -> dict:
    """Wh of one request of 16 images, read by V2 or by B1, GPU [M+C] and board [E]."""
    image_wh = generation["wh_per_request"]
    out = {}
    for system in ("V2", "B1"):
        gpu = reading[system] + image_wh
        out[system] = {"gpu_wh": gpu, "board_wh_estimate": gpu / NVML_SHARE,
                       "reading_share": reading[system] / gpu, "gco2e_gpu": grams(gpu)}
    return out


def trainings(path: Path = TRAINING) -> dict:
    """GPU kWh of the trainings, calculated by ops/training_energy.py [C], a lower bound."""
    rows = json.loads(path.read_text())["rows"]
    spark = sum(r["gpu_kwh"] for r in rows if "Spark" in r["where"])
    h100 = sum(r["gpu_kwh"] for r in rows if "H100" in r["where"])
    return {"spark_gpu_kwh": spark, "h100_gpu_kwh": h100, "gpu_kwh": spark + h100, "rows": rows}


def usage(volumes: dict[str, int], request: dict, training_kwh: float) -> dict:
    """One year of use per scenario (V2 reading + generation), and years of use to equal the
    trainings, GPU energy against GPU energy."""
    out = {}
    for scenario, images in volumes.items():
        requests = images / IMAGES_PER_REQUEST
        gpu_kwh = requests * request["V2"]["gpu_wh"] / 1000
        board_kwh = requests * request["V2"]["board_wh_estimate"] / 1000
        out[scenario] = {
            "images": images, "requests": requests,
            "gpu_kwh": gpu_kwh, "board_kwh_estimate": board_kwh,
            "gco2e_board": grams(board_kwh * 1000),
            # GPU against GPU: the training kWh count the GPU only, so does gpu_kwh
            "years_to_equal_trainings": training_kwh / gpu_kwh,
        }
    return out


def idle_year(generation: dict) -> dict:
    """kWh of one year with the serving machine always on and idle [C from M, always-on is E]."""
    return {"gpu_idle_w": generation["idle_w"],
            "gpu_kwh": generation["idle_w"] * HOURS_PER_YEAR / 1000,
            "board_idle_w": BOARD_IDLE_W,
            "board_kwh": BOARD_IDLE_W * HOURS_PER_YEAR / 1000}


def build() -> dict:
    generation, reading = read_generation(), read_cascade()
    request = per_request(generation, reading)
    train = trainings()
    return {
        "sources": {"generation": generation["date"], "model": list(MODEL),
                    "cascade": str(CASCADE.relative_to(ROOT)), "roi": str(ROI.relative_to(ROOT))},
        "factors_g_per_kwh": FACTORS, "nvml_share": NVML_SHARE,
        "reading_wh": reading, "image_request_wh": generation["wh_per_request"],
        "request": request, "trainings": train,
        "usage": usage(read_volumes(), request, train["gpu_kwh"]),
        "idle_year": idle_year(generation),
        "large_alone_vs_cascade": request["B1"]["gpu_wh"] / request["V2"]["gpu_wh"],
    }


def markdown(f: dict) -> str:
    r, t = f["request"], f["trainings"]
    lines = [
        "| Périmètre | Énergie | gCO2e (France 2024) | Statut |",
        "|---|---|---|---|",
        f"| Lecture V2 d'une demande | {f['reading_wh']['V2']:.5f} Wh | "
        f"{f['reading_wh']['V2'] * 51.9 / 1000:.6f} | M, C |",
        f"| 16 images, {MODEL[0]}, {MODEL[1]} | {f['image_request_wh']:.4f} Wh | "
        f"{f['image_request_wh'] * 51.9 / 1000:.5f} | M, C |",
        f"| Demande complète V2 + 16 images, GPU | {r['V2']['gpu_wh']:.4f} Wh | "
        f"{r['V2']['gco2e_gpu']['france_2024_ademe']:.5f} | C |",
        f"| Idem, carte entière (÷ {NVML_SHARE}) | {r['V2']['board_wh_estimate']:.4f} Wh | "
        f"{r['V2']['board_wh_estimate'] * 51.9 / 1000:.5f} | E |",
        f"| Demande complète B1 + 16 images, GPU | {r['B1']['gpu_wh']:.4f} Wh | "
        f"{r['B1']['gco2e_gpu']['france_2024_ademe']:.5f} | C |",
        f"| Entraînements sur les DGX Spark, GPU | {t['spark_gpu_kwh']:.2f} kWh | "
        f"{t['spark_gpu_kwh'] * 51.9:.0f} | C |",
        f"| Entraînements sur H100 loué, GPU | {t['h100_gpu_kwh']:.2f} kWh | hors de France, "
        f"voir sensibilité | C, E |",
        f"| Un an de machine allumée au repos, GPU ({f['idle_year']['gpu_idle_w']} W) | "
        f"{f['idle_year']['gpu_kwh']:.0f} kWh | {f['idle_year']['gpu_kwh'] * 51.9:.0f} | C, E |",
        f"| Idem, carte entière ({BOARD_IDLE_W:.0f} W) | {f['idle_year']['board_kwh']:.0f} kWh | "
        f"{f['idle_year']['board_kwh'] * 51.9:.0f} | E |",
    ]
    for scenario, u in f["usage"].items():
        lines.append(
            f"| Un an d'usage, scénario {scenario} ({u['images']:,} images) | ".replace(",", " ")
            .replace("d'usage  ", "d'usage, ")
            +
            f"{u['board_kwh_estimate']:.3f} kWh carte (GPU {u['gpu_kwh']:.3f}) | "
            f"{u['gco2e_board']['france_2024_ademe']:.1f} | E |")
    lines += ["", "Sensibilité des entraînements H100 au facteur d'émission (gCO2e) :", ""]
    for name, factor in FACTORS.items():
        lines.append(f"- {name} ({factor} g/kWh) : {t['h100_gpu_kwh'] * factor:.0f} g")
    central = f["usage"].get("central")
    if central:
        years = central["years_to_equal_trainings"]
        lines += ["", "Années d'usage (scénario central) pour égaler l'énergie de tous les "
                      f"entraînements, GPU contre GPU : {years:.0f} ans [C, E]."]
    ratio = f["large_alone_vs_cascade"]
    lines.append(f"Le grand modèle seul (B1) coûte {ratio:.2f} fois l'énergie GPU d'une demande "
                 "complète avec la cascade (V2) [C].")
    return "\n".join(lines)


if __name__ == "__main__":
    footprint = build()
    OUT.write_text(json.dumps(footprint, indent=1, ensure_ascii=False) + "\n")
    print(markdown(footprint))
