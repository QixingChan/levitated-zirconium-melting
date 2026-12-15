"""Compare M0 and M1 iteration counts by liquid-fraction interval."""

import argparse
import csv
import json
from pathlib import Path
import warnings

ROOT = Path(__file__).resolve().parent
THRESHOLDS = (.10, .50, .90, .99, .999)
PAIRS = (
    ("Q2 16x24 50:50 run 1", "s3_Q2_16x24_a50_M0_r1", "s3_Q2_16x24_a50_M1_r1"),
    ("Q2 16x24 50:50 run 2", "s4_Q2_16x24_a50_M0_r2", "s4_Q2_16x24_a50_M1_r2"),
    ("Q2 16x24 50:50 run 3", "s4_Q2_16x24_a50_M0_r3", "s4_Q2_16x24_a50_M1_r3"),
    ("Q2 32x48 50:50", "s4_Q2_32x48_a50_M0", "s4_Q2_32x48_a50_M1_isolated"),
    ("Q2 64x96 50:50", "s4_Q2_64x96_a50_M0", "s4_Q2_64x96_a50_M1"),
    ("Q2 16x24 80:20", "s3_Q2_16x24_a80_M0_r1", "s4_Q2_16x24_a80_M1"),
    ("Q2 32x48 80:20", "s4_Q2_32x48_a80_M0", "s4_Q2_32x48_a80_M1"),
    ("Q2 16x24 50:50 coupled", "s5_coupled_Q2_16x24_flow16_M0_iofix1",
     "s5_coupled_Q2_16x24_flow16_M1_iofix1"),
)


def save(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def history(folder):
    meta = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    cfg = json.loads((folder / "configuration.json").read_text(encoding="utf8"))
    assert cfg == meta["configuration"] and cfg["name"] == folder.name
    assert meta["status"] == "COMPLETED_MELTING"
    assert not meta.get("rejected_steps", 0) and not meta.get("failed_attempts", 0)
    assert cfg["linear_rtol"] == 1e-8 and cfg["stop_fraction"] == THRESHOLDS[-1]
    with (folder / "history.jsonl").open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    assert len(rows) == meta["steps"]
    assert all(row["step"] == i for i, row in enumerate(rows, 1))
    counts = [0] + [r["linear_iterations_total"] for r in rows]
    assert counts[-1] == meta["linear_iterations"] and counts == sorted(counts)
    crossing = [0] + [next(r["step"] for r in rows if r["liquid_fraction"] >= level)
                      for level in THRESHOLDS]
    assert crossing == sorted(set(crossing)) and crossing[-1] == len(rows)
    return rows, meta, cfg, counts, crossing


def paired(folder, label, f0, f1):
    records = [history(folder / name) for name in (f0, f1)]
    rows, meta, cfg, nit, idx = zip(*records)
    inputs = [{k: v for k, v in c.items() if k not in ("method", "name")} for c in cfg]
    assert [c["method"] for c in cfg] == ["M0", "M1"] and inputs[0] == inputs[1]
    assert idx[0] == idx[1], f"Different threshold-crossing steps in {label}"
    for x, y in zip(*rows):
        assert x["time"] == y["time"] and x["dt"] == y["dt"]
        assert x.get("coupling_iterations") == y.get("coupling_iterations")
    max_dF = max(abs(x["liquid_fraction"] - y["liquid_fraction"]) for x, y in zip(*rows))
    max_dT = max(abs(x["surface_temperature_range"] - y["surface_temperature_range"])
                 for x, y in zip(*rows))
    assert max_dF < 1e-10 and max_dT < 1e-7

    bins = []
    for a, b, lo, hi in zip(idx[0], idx[0][1:], (0,) + THRESHOLDS, THRESHOLDS):
        # The step crossing the upper threshold belongs to this interval.
        m0, m1 = [n[b] - n[a] for n in nit]
        bins.append(dict(case=label, from_fraction=lo, to_fraction=hi,
                         first_step=a+1, last_step=b, number_steps=b-a,
                         M0_iterations=m0, M1_iterations=m1, M1_minus_M0=m1-m0,
                         percent_fewer_M0=round(100*(m1-m0)/m1, 8)))
    for i in range(2):
        assert sum(row[f"M{i}_iterations"] for row in bins) == meta[i]["linear_iterations"]
    zero, one = nit[0][-1], nit[1][-1]
    total = dict(case=label, M0=f0, M1=f1, accepted_steps=idx[0][-1],
                 M0_iterations=zero, M1_iterations=one, M1_minus_M0=one-zero,
                 percent_fewer_M0=round(100*(one-zero)/one, 8),
                 M0_linear_solves=meta[0]["linear_solves"], M1_linear_solves=meta[1]["linear_solves"],
                 M0_flow_calls=meta[0].get("flow_calls", 0), M1_flow_calls=meta[1].get("flow_calls", 0),
                 max_abs_liquid_diff=max_dF, max_abs_spread_diff_K=max_dT)
    return bins, total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="Directory containing results/cmwa_v2")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bins, totals = [], []
    for name, f0, f1 in PAIRS:
        subset, summary = paired(args.root / "results/cmwa_v2", name, f0, f1)
        bins.extend(subset)
        totals.append(summary)
        print(name, *[round(r["percent_fewer_M0"], 2) for r in subset])
    # Compare the three replicates without discarding a differing count.
    for i in range(2 * len(THRESHOLDS)):
        for key in ("first_step", "last_step", "M0_iterations", "M1_iterations"):
            if bins[i][key] != bins[i + len(THRESHOLDS)][key]:
                warnings.warn(f"{key} differs across replicates at {bins[i]['to_fraction']}")
    save(args.output / "stage_counts.csv", bins)
    save(args.output / "total_counts.csv", totals)


if __name__ == "__main__":
    main()
