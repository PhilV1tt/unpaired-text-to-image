"""Energy and carbon footprint of the project: inference measured, trainings estimated, usage.

Reads the measured inference energy (ops/results/generation_cost.jsonl, multi_llm/results/
cascade_test.json) and the image volumes of the business case (docs/02_hypotheses_roi.csv), then
computes, with the status of every number:
    [M] measured (GPU counter, lower bound)   [C] computed from measured values
    [E] estimated (an assumption enters)      [ND] no source
1. one request: reading (cascade V2, or large model alone B1) + 16 images, GPU and whole board;
2. the trainings: H100 runs from their billed duration and a power range, Spark runs ND;
3. one year of use for each scenario of the business case, and how many years of use equal the
   energy of the trainings;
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
# H100 rented, variant not recorded: PCIe (TDP 350 W) or SXM (TDP 700 W). Power at TDP for the
# whole run, GPU only: an order of magnitude, not a measure [E]. Durations from the bills [C].
H100_W = (350.0, 700.0)
H100_RUNS = {
    "diffusion_d128_100M": 6 * 3600 + 52 * 60,  # 6 h 52, report table "Coûts réels"
    "small_lm_three_runs": 30 * 60,  # about 30 min for three runs, same table
}
SPARK_RUNS = {  # steps from docs/data/*.log and the README; duration not logged [ND]
    "text_jepa_0": "100 000 steps", "text_jepa_1": "100 000 steps",
    "image_jepa": "100 000 steps", "classifier": "50 000 steps", "judge": "50 000 steps",
    "diffusion_32": "300 000 steps", "diffusion_64": "200 000 steps",
    "diffusion_d64_b2a_cos": "150 000 steps",
}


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


def trainings() -> dict:
    """kWh of the H100 runs for both power bounds [E]; Spark runs listed as ND."""
    h100 = {name: {"seconds": s, "kwh_low": s * H100_W[0] / 3.6e6,
                   "kwh_high": s * H100_W[1] / 3.6e6} for name, s in H100_RUNS.items()}
    total = (sum(r["kwh_low"] for r in h100.values()), sum(r["kwh_high"] for r in h100.values()))
    return {"h100": h100, "h100_kwh": total, "spark": SPARK_RUNS}


def usage(volumes: dict[str, int], request: dict, training_kwh: tuple[float, float]) -> dict:
    """One year of use per scenario (V2 reading + generation), and years to equal the H100 kWh,
    GPU energy against GPU energy."""
    out = {}
    for scenario, images in volumes.items():
        requests = images / IMAGES_PER_REQUEST
        gpu_kwh = requests * request["V2"]["gpu_wh"] / 1000
        board_kwh = requests * request["V2"]["board_wh_estimate"] / 1000
        out[scenario] = {
            "images": images, "requests": requests,
            "gpu_kwh": gpu_kwh, "board_kwh_estimate": board_kwh,
            "gco2e_board": grams(board_kwh * 1000),
            # GPU against GPU: the H100 bounds count the GPU only, so does gpu_kwh
            "years_to_equal_h100": (training_kwh[0] / gpu_kwh, training_kwh[1] / gpu_kwh),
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
        "factors_g_per_kwh": FACTORS, "nvml_share": NVML_SHARE, "h100_w": H100_W,
        "reading_wh": reading, "image_request_wh": generation["wh_per_request"],
        "request": request, "trainings": train,
        "usage": usage(read_volumes(), request, train["h100_kwh"]),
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
        f"| Entraînements H100 ({H100_W[0]:.0f} à {H100_W[1]:.0f} W) | "
        f"{t['h100_kwh'][0]:.2f} à {t['h100_kwh'][1]:.2f} kWh | lieu inconnu, voir "
        f"sensibilité | E |",
        "| Entraînements sur les DGX Spark | non mesuré | — | ND |",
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
        low, high = (k * factor for k in t["h100_kwh"])
        lines.append(f"- {name} ({factor} g/kWh) : {low:.0f} à {high:.0f} g")
    central = f["usage"].get("central")
    if central:
        a, b = central["years_to_equal_h100"]
        lines += ["", "Années d'usage (scénario central) pour égaler l'énergie des "
                      f"entraînements H100, GPU contre GPU : {a:.0f} à {b:.0f} ans [E]."]
    ratio = f["large_alone_vs_cascade"]
    lines.append(f"Le grand modèle seul (B1) coûte {ratio:.2f} fois l'énergie GPU d'une demande "
                 "complète avec la cascade (V2) [C].")
    return "\n".join(lines)


if __name__ == "__main__":
    footprint = build()
    OUT.write_text(json.dumps(footprint, indent=1, ensure_ascii=False) + "\n")
    print(markdown(footprint))
