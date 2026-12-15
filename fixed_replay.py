"""Replay M0 and M1 on the same conduction matrices and advective tangents.

Run after the five conduction cases and one coupled case listed below.
"""

import argparse
import csv
import json
import os
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

ROOT = Path(__file__).resolve().parent

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, gmres
from code.esl_fe.flow_adapter import reconstruct_fluxes
from code.esl_fe.geometry import TensorSphere
from code.esl_fe.materials import ZirconiumMaterial
from code.esl_fe.preconditioners import RadialGFD
from code.esl_fe.thermal import SIGMA, pcg


CONDUCTION = (
    "s3_Q2_16x24_a50_M0_r1",
    "s4_Q2_32x48_a50_M0",
    "s4_Q2_64x96_a50_M0",
    "s3_Q2_16x24_a80_M0_r1",
    "s4_Q2_32x48_a80_M0",
)
COUPLED = "s5_coupled_Q2_16x24_flow16_M0_iofix1"
STAGES = ("solid", "phase", "liquid")
THRESHOLDS = (.10, .50, .90, .99, .999)


def first_crossing(folder, threshold):
    with (folder / "history.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["liquid_fraction"] >= threshold:
                return row
    raise ValueError(f"{folder.name} did not reach liquid fraction {threshold}")


def setup(folder):
    cfg = json.loads((folder / "configuration.json").read_text(encoding="utf8"))
    assert cfg["method"] == "M0" and cfg["name"] == folder.name
    grid = TensorSphere(cfg["nr_elements"], cfg["nmu_elements"], cfg["p"],
                        cfg["radius"], cfg["quadrature"], cfg["radial_grading"])
    medium = ZirconiumMaterial(cfg["delta_T"], cfg["emissivity"], cfg["solid_k_extension"])
    return cfg, grid, medium


def load_case(folder, stage):
    cfg, grid, medium = setup(folder)
    path = folder / ("matrix_" + stage)
    info = json.loads((path / "metadata.json").read_text(encoding="utf8"))
    assert grid.ndof == info["ndof"] and info["dt"] == cfg["dt"]
    with np.load(path / "state.npz", allow_pickle=False) as data:
        x, rhs = data["x"], data["rhs"]
        assert np.array_equal(x, data["x_n"])
        assert data["alpha_t"].item() == info["coefficients"][0]
    assert x.shape == rhs.shape == (grid.ndof,)
    F = np.sum(grid.Wv * medium.liquid_fraction(grid.evaluate(x))) / grid.volume
    assert abs(F - info["mean_liquid_fraction"]) < 1e-12
    if stage == "solid":
        assert info["time"] == 0 and np.all(x == cfg["initial_temperature"])
        assert info["coefficients"][0] == 1 / cfg["dt"]
    else:
        level = {"phase": .5, "liquid": .99}[stage]
        step = first_crossing(folder, level)
        assert step["time"] == info["time"] and step["dt"] == cfg["dt"]
        assert abs(step["liquid_fraction"] - F) < 1e-12
        assert info["coefficients"][0] == 1.5 / cfg["dt"]
    return grid, medium, x, rhs, info


def assemble(g, m, x, alpha_t, advection=None):
    # Same first frozen-conductivity Jacobian as ThermalSolver.residual.
    T = g.evaluate(x)
    c = np.asarray(m.dH(T))
    k = np.asarray(m.conductivity(T))
    beta = 4 * m.emissivity * SIGMA * g.surface(x)**3
    local = g.weighted_gram(g.B, g.Wv*c*alpha_t)
    local += g.weighted_gram(g.Dr, g.Wr*k)
    local += g.weighted_gram(g.Dmu, g.Wmu*k)
    boundary = g.weighted_gram(g.surface_B, g.surface_weights*beta)
    A = g.assemble_matrix(local, boundary)
    if advection is not None:
        Fr, Fmu = advection
        grad = (g.Dr[None,:,:] * g.inv_jac_r[:,None,None] * Fr[:,:,None]
                + g.Dmu[None,:,:] * g.inv_jac_mu[:,None,None] * Fmu[:,:,None])
        adv = -np.einsum("eqa,eq,qb->eab", grad, g.weights*c, g.B, optimize=True)
        A = A + g.assemble_matrix(adv)
    return A, g.quad_tensor(c), g.quad_tensor(k), beta.ravel()


def radial_fraction(c, pre):
    wr = pre.wr * pre.rq**2
    wr = wr / wr.sum()
    wm = pre.wmu / pre.wmu.sum()
    c0 = c @ wm
    mean = wr @ c0
    total = wr @ ((c - mean)**2) @ wm
    if total <= 1e-24 * mean**2:
        return ""
    radial = wr @ ((c0 - mean)**2)
    assert np.isclose(total, radial + wr @ ((c - c0[:, None])**2) @ wm, rtol=1e-12)
    return radial / total


def replay(folder, stage):
    g, m, x, rhs, info = load_case(folder, stage)
    at = info["coefficients"][0]
    A, c, k, beta = assemble(g, m, x, at)
    original = sparse.load_npz(folder / ("matrix_" + stage) / "A.npz")
    error = np.linalg.norm((A - original).data) / np.linalg.norm(original.data)
    assert error < 1e-11, error
    row = dict(case=folder.name, stage=stage, time=info["time"],
               mean_liquid_fraction=info["mean_liquid_fraction"], ndof=g.ndof)
    v0 = np.random.default_rng(247).standard_normal(g.ndof)
    for method in ("M0", "M1"):
        pre = RadialGFD(g, global_coefficients=(method == "M1"), native=False)
        pre.update(c, k, beta, at)
        row["radial_capacity_variance_fraction"] = radial_fraction(c, pre)
        sol, nit, rel, _ = pcg(A, rhs, pre.apply, rtol=1e-8, maxiter=500)
        true = np.linalg.norm(rhs - A @ sol) / np.linalg.norm(rhs)
        assert true <= 1e-8 and abs(true - rel) <= 1e-13
        row[method + "_iterations"] = nit
        row[method + "_true_relative_residual"] = true
        ratios = [c / pre.c0[:, None], k / pre.k0[:, None], beta / pre.beta0]
        lo, hi = min(u.min() for u in ratios), max(u.max() for u in ratios)
        P = pre.explicit_reference()
        ev = [eigsh(A, M=P, Minv=pre.operator, k=1, which=side, v0=v0,
                    tol=1e-7, maxiter=2000, return_eigenvectors=False)[0] for side in ("SA", "LA")]
        assert lo - 1e-6 <= ev[0] <= ev[1] + 1e-10 and ev[1] <= hi + 1e-6
        row[method + "_lambda_min"], row[method + "_lambda_max"] = ev
        row[method + "_kappa_estimate"] = ev[1] / ev[0]
        row[method + "_coefficient_bound"] = hi / lo
    return row


def power_probe(folder, threshold):
    """Compare identical advective tangents for a unit increment in absorbed power."""
    cfg, g, m = setup(folder)
    assert cfg["stop_fraction"] == THRESHOLDS[-1]
    filename = ("final_fields.npz" if threshold == cfg["stop_fraction"]
                else f"field_f{threshold:.2f}.npz")
    with np.load(folder / filename, allow_pickle=False) as data:
        x, fr, fm = data["x"], data["flux_r"], data["flux_mu"]
        time = data["time"].item()
    step = first_crossing(folder, threshold)
    assert step["time"] == time and step["dt"] == cfg["dt"]
    F = np.sum(g.Wv * m.liquid_fraction(g.evaluate(x))) / g.volume
    assert abs(F - step["liquid_fraction"]) < 1e-12
    at = 1.5 / cfg["dt"]
    adv = reconstruct_fluxes(g, fr, fm)["advection"]
    A, c, k, beta = assemble(g, m, x, at, advection=adv)
    q = g.laser_flux(1.0, cfg["split"], cfg["waist_ratio"])
    rhs = g.assemble_surface_vector((g.surface_weights*q) @ g.surface_B)
    assert abs(2*np.pi*np.sum(rhs) - 1) < 1e-12
    row = dict(case=folder.name, threshold=threshold, time=time,
               mean_liquid_fraction=F, ndof=g.ndof)
    for method in ("M0", "M1"):
        pre = RadialGFD(g, global_coefficients=(method == "M1"), native=False)
        pre.update(c, k, beta, at)
        row["radial_capacity_variance_fraction"] = radial_fraction(c, pre)
        iters = []
        sol, flag = gmres(A, rhs, M=pre.operator, rtol=1e-8, atol=0.0, restart=50,
                          maxiter=10, callback=iters.append, callback_type="pr_norm")
        true = np.linalg.norm(rhs - A @ sol) / np.linalg.norm(rhs)
        assert flag == 0 and true <= 1e-8
        row[method + "_iterations"] = len(iters)
        row[method + "_true_relative_residual"] = true
    return row


def write_rows(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        for i, row in enumerate(rows):
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(row["case"], row.get("stage", row.get("threshold")),
                  row["M0_iterations"], row["M1_iterations"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT,
                        help="Directory containing results/cmwa_v2")
    args = parser.parse_args()
    src = args.root / "results/cmwa_v2"
    args.output.mkdir(exist_ok=True, parents=True)
    write_rows(args.output / "fixed_replay.csv",
               (replay(src / case, stage) for case in CONDUCTION for stage in STAGES))
    write_rows(args.output / "advective_power.csv",
               (power_probe(src / COUPLED, level) for level in THRESHOLDS))


if __name__ == "__main__":
    main()
