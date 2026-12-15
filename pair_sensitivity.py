"""Compare fusion enthalpies (Table 4) and beam widths after reconstruct.py and summarize_extension.py."""
import argparse
import csv
from pathlib import Path


ANALYSIS = Path(__file__).resolve().parent / "analysis"


def indexed(path, key):
    with path.open(encoding="utf8", newline="") as stream:
        return {row[key]: row for row in csv.DictReader(stream)}


def time_at_melt(row):
    return float(row["t99_s"])


def fusion_rows(base, extended):
    nominal = {
        "heat50": "a50_conduction_dt4ms",
        "heat80": "a80_dt4ms",
        "flow50": "a50_g0_dt4ms",
        "flow80": "a80_g0_dt4ms",
    }
    for level, enthalpy in (("low", 14.62), ("nominal", 20.92), ("high", 27.22)):
        times = {}
        for key, name in nominal.items():
            if level == "nominal":
                row = base[name]
                latent, dt = row["latent_heat_kJ_mol"], row["dt_s"]
            else:
                row = extended[f"{key}_{level}"]
                latent, dt = row["L_kJ_mol"], row["dt"]
            if abs(float(latent) - enthalpy) > 1e-8 or float(dt) != 0.004:
                raise ValueError(f"Inconsistent enthalpy or time step for {key} {level}")
            times[key] = time_at_melt(row)
            if key.startswith("heat"):
                split = key[-2:]
                finer = (extended[f"base{split}"] if level == "nominal"
                         else base[f"a{split}_L{level}"])
                if abs(time_at_melt(finer) - times[key]) >= 1e-5:
                    print(f"Check 2 ms vs 4 ms sensitivity for {key} {level}")
        x, y = times["heat50"], times["heat80"]
        u, v = times["flow50"], times["flow80"]
        yield [enthalpy, x, y, y - x, u, v, v - u, x - u, y - v]


def width_rows(extended):
    for split in ("50", "65", "80"):
        a, b = extended[f"base{split}"], extended[f"wide{split}"]
        if not (float(a["dt"]) == float(b["dt"]) == 0.002 and
                float(a["width"]) == 0.8 and float(b["width"]) == 1.0):
            raise ValueError(f"Inconsistent beam widths or time steps at split {split}")
        x, y = time_at_melt(a), time_at_melt(b)
        yield [float(split) / 100, a["peak_spread_K"], b["peak_spread_K"], x, y, x - y]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("extended", nargs="?", type=Path, default=ANALYSIS / "extended.csv")
    parser.add_argument("output", nargs="?", type=Path, default=ANALYSIS)
    parser.add_argument("--cases", type=Path, default=ANALYSIS / "cases.csv")
    args = parser.parse_args()
    base = indexed(args.cases, "case")
    extended = indexed(args.extended, "name")
    fusion = list(fusion_rows(base, extended))
    widths = list(width_rows(extended))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "latent.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fusion_kJ_per_mol", "conduction50_s", "conduction80_s",
                         "diff_conduction_s", "flow50_s", "flow80_s", "diff_flow_s",
                         "advance50_s", "advance80_s"])
        writer.writerows(fusion)
    with (args.output / "width.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["fraction", "spread_0.8_K", "spread_1.0_K", "t99_0.8_s", "t99_1.0_s",
                         "advance_s"])
        writer.writerows(widths)


if __name__ == "__main__":
    main()
