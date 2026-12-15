"""Compute melting, cooling, timing and accuracy metrics from the 65 base runs."""
import argparse
import csv
import json
from collections import defaultdict
from math import isclose, log2
from pathlib import Path
from statistics import median

from case_inputs import BASE
from code.esl_fe.compact import read_history


ROOT = Path(__file__).resolve().parent
REFERENCE = "s4_Q2_64x96_a50_M0"
METHODS = ("M0", "M1", "M2")
DEGREE_CASES = (
    "s4_Q1_16x24_a50", "s4_Q1_32x48_a50", "s4_Q1_64x96_a50",
    "s4_Q2_8x12_a50", "s3_Q2_16x24_a50_M0_r1", "s4_Q2_32x48_a50_M0",
    "s4_Q3_8x12_a50", "s4_Q3_16x24_a50",
)
ERRORS = ("temperature_RMS_K", "surface_maximum_difference_K",
          "liquid_fraction_mean_absolute_difference", "event_relative_difference")
TARGETS = {
    "moderate": (0.1, 0.5, 0.005, 0.01),
    "fine": (0.01, 0.1, 0.001, 0.001),
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def require(condition, context):
    if not condition:
        raise ValueError(context)


def crossing(rows, key, initial, target, direction=1):
    """Interpolate the first crossing in the specified direction."""
    if initial == target:
        return 0.0
    time, a = 0.0, initial
    for row in rows:
        b = row[key]
        if direction * a < direction * target <= direction * b:
            return time + (row["time"] - time) * (target - a) / (b - a)
        time, a = row["time"], b
    raise ValueError(f"No crossing of {target} for {key}")


def reduce_case(folder):
    name = folder.name
    c = load(folder / "configuration.json")
    s = load(folder / "summary.json")
    require(c == s["configuration"] == BASE[name][1] and name == c["name"],
            f"{name}: input mismatch")
    require(s["status"] in ("END_TIME_REACHED", "COMPLETED_MELTING"),
            f"{name}: {s['status']}")
    rows = read_history(folder)
    require(len(rows) == s["steps"] and len(rows) > 0, f"{name}: incomplete run")
    last = 0.0
    for step, row in enumerate(rows, 1):
        require(step == row["step"] and row["time"] > last and
                isclose(row["time"] - last, row["dt"], abs_tol=1e-11),
                f"{name}: inconsistent history at step {step}")
        last = row["time"]
    require(isclose(last, s["final"]["time"]) and
            rows[-1]["linear_iterations_total"] == s["linear_iterations"],
            f"{name}: inconsistent trajectory totals")
    balance = max(row["normalized_BDF_energy_balance"] for row in rows)
    require(isclose(balance, s["maximum_normalized_BDF_energy_balance"], abs_tol=1e-10),
            f"{name}: inconsistent energy balance")
    flux = load(folder / "incident_flux.json") if name.startswith("Q2_") else {}
    power = flux.get("absorbed_power_W", c["power"])
    require(all(isclose(r["absorbed_power"], power, abs_tol=1e-11) for r in rows),
            f"{name}: inconsistent power")
    out = dict(
        case=name, steps=len(rows), p=c["p"], nr=c["nr_elements"], nmu=c["nmu_elements"],
        dt_s=c["dt"], split=c["split"], method=c["method"], epsilon=c["emissivity"],
        latent_heat_kJ_mol=c.get("latent_heat_kJ_mol", 20.92), absorbed_W=power,
        offset_over_R=flux.get("offset_over_radius", 0.0), normalization=flux.get("normalization"),
        peak_surface_K=max(r["max_surface_temperature"] for r in rows),
        peak_spread_K=max(r["surface_temperature_range"] for r in rows),
        wall_s=s["wall_seconds"], krylov_s=s["cost_seconds"]["krylov"],
        flow_s=s["cost_seconds"]["flow"], linear_iterations=s["linear_iterations"],
        flow_calls=s.get("flow_calls"),
    )

    def surface(target, direction=1):
        return crossing(rows, "mean_surface_temperature", c["initial_temperature"],
                        target, direction)

    if c["power"] == 0:
        require(s["status"] == "END_TIME_REACHED", name)
        out["cool_2200_to_2140_s"] = surface(2140, -1) - surface(2200, -1)
        return out
    require(s["status"] == "COMPLETED_MELTING", name)
    for i in (50, 90, 99):
        out[f"t{i}_s"] = crossing(rows, "liquid_fraction", 0.0, i / 100)
    out["heat_1900_to_2050_s"] = surface(2050) - surface(1900)
    at_three = min(rows, key=lambda r: abs(r["time"] - 3))
    require(abs(at_three["time"] - 3) < 1e-9, f"{name}: missing step at 3 s")
    out.update(spread_3s_K=at_three["surface_temperature_range"],
               loss_3s_W=at_three["radiated_power"])
    if "flow_mesh_n" in c:
        gravity = c.get("effective_gravity_m_s2", 9.81)
        applied = {r["flow_diagnostics"]["gravity_m_s2"] for r in rows if r["flow_active"]}
        require(applied == {gravity}, f"{name}: gravity mismatch")
        out.update(gravity_m_s2=gravity, nf=c["flow_mesh_n"])
        for key in ("maximum_velocity", "Re", "Pe", "Ma", "Ca", "We"):
            out["peak_" + key] = max(r[key] for r in rows)
    return out


def matched_cost(data):
    """Use the isolated repeat for the 32 x 48 equal-power M1 timing."""
    groups = defaultdict(list)
    for name, row in data.items():
        if not name.startswith(("s3_", "s4_")) or name == "s4_Q2_32x48_a50_M1":
            continue
        c = BASE[name][1]
        if (c["p"] != 2 or c["quadrature"] != 6 or c["delta_T"] != 10 or
                c["emissivity"] != 0.3 or c["solid_k_extension"] != "endpoint" or
                c["dt"] != 0.002):
            continue
        key = (row["split"], row["nr"], row["nmu"], row["method"])
        groups[key].append(row)
    costs = []
    for grid in sorted({key[:3] for key in groups}):
        if not all((*grid, method) in groups for method in METHODS):
            continue
        times = {m: median(r["wall_s"] for r in groups[(*grid, m)]) for m in METHODS}
        for m in METHODS:
            rows = groups[(*grid, m)]
            costs.append(dict(
                split=grid[0], nr=grid[1], nmu=grid[2], method=m, n=len(rows),
                median_s=times[m], min_s=min(r["wall_s"] for r in rows),
                max_s=max(r["wall_s"] for r in rows),
                iterations=median(r["linear_iterations"] for r in rows),
                m1_over_m0=times["M1"] / times["M0"],
                m0_saving_vs_m2_pct=100 * (1 - times["M0"] / times["M2"]),
            ))
    require(len(costs) == 5 * len(METHODS), "Incomplete timing groups")
    return costs


def accuracy(data):
    """Integrate the discrete field differences at 3 s and compare event times."""
    from code.esl_fe.accuracy import compare

    candidates = []
    for name in DEGREE_CASES:
        times = [data[name]["wall_s"]]
        if name == "s3_Q2_16x24_a50_M0_r1":
            times.extend(data[f"s4_Q2_16x24_a50_M0_r{i}"]["wall_s"] for i in (2, 3))
        field = compare(name, REFERENCE, 3.0, 10)
        point = dict(case=name, p=data[name]["p"], wall_s=median(times))
        point.update({key: field[key] for key in ERRORS[:-1]})
        point["event_relative_difference"] = max(
            abs(data[name][key] / data[REFERENCE][key] - 1) for key in ("t50_s", "t90_s")
        )
        candidates.append(point)
    best = []
    for target, limits in TARGETS.items():
        for p in (1, 2, 3):
            passing = [r for r in candidates if r["p"] == p and
                       all(r[k] <= limit for k, limit in zip(ERRORS, limits))]
            if passing:
                choice = min(passing, key=lambda r: (r["wall_s"], r["case"]))
                best.append(dict(target=target, **choice))
            else:
                best.append(dict(target=target, case="No qualifying grid", p=p))
    return candidates, best


def orders(folder):
    """Estimate orders for any completed spatial, temporal and Stefan tests."""
    results = []
    for path, groups, keys in (
        ("spatial_errors.csv", ["1", "2", "3"], ["L2_physical", "H1_seminorm_physical"]),
        ("time_errors.csv", [None], ["temperature_error_K", "volumetric_enthalpy_error",
                                      "t50_error_seconds"]),
        ("stefan_fe_fixed_band_spatial.csv", [None],
         ["temperature_L2_vs_fine_fixed_dt_regularized"]),
    ):
        if not (folder / path).is_file():
            continue
        with (folder / path).open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        for p in groups:
            rows = [r for r in records if not p or r["p"] == p]
            for key in keys:
                for i, (a, b) in enumerate(zip(rows, rows[1:]), 1):
                    results.append(dict(input=path, p=p, quantity=key, refinement=i,
                                        order=log2(float(a[key]) / float(b[key]))))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=ROOT / "analysis")
    parser.add_argument("--verification-dir", type=Path,
                        default=ROOT / "results/cmwa_v2/verification")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    data = {name: reduce_case(ROOT / folder / name) for name, (folder, _) in BASE.items()}
    save(out / "cases.csv", data.values())
    save(out / "matched_cost.csv", matched_cost(data))
    candidates, best = accuracy(data)
    save(out / "accuracy_candidates.csv", candidates)
    save(out / "accuracy_selection.csv", best)
    rates = orders(args.verification_dir)
    if rates:
        save(out / "verification_orders.csv", rates)
    print("Compared", len(data), "cases covering", sum(r["steps"] for r in data.values()),
          "accepted steps.")


if __name__ == "__main__":
    main()
