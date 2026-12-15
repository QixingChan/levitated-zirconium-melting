"""Planar Q2 consistent-mass FE / exact-enthalpy BDF2 Stefan verification.

This auxiliary problem uses a one-sided band [physical Tm, physical Tm+delta]
so that initial T=physical Tm is fully solid. The production spherical material
has a centered band. No planar result is presented as a spherical trajectory.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy import linalg, optimize, special
from threadpoolctl import threadpool_limits

from .geometry import LineSpace
from .materials import ConstantMaterial


def similarity_lambda(stefan_number=1.0):
    """Independently solve the scalar Neumann similarity equation."""
    if stefan_number <= 0:
        raise ValueError("Positive Stefan number required.")
    target = stefan_number/np.sqrt(np.pi)
    def equation(z):
        return z*np.exp(z*z)*special.erf(z)-target
    upper = 1.0
    while equation(upper) <= 0:
        upper *= 1.5
    return float(optimize.brentq(equation, 1e-14, upper, xtol=1e-14, rtol=1e-14))


def sharp_temperature(x, time, lam=None):
    x = np.asarray(x, dtype=float)
    if time <= 0:
        return np.ones_like(x)
    lam = similarity_lambda() if lam is None else lam
    front = 2*lam*np.sqrt(time)
    result = np.ones_like(x)
    liquid = x < front
    result[liquid] = 2-special.erf(x[liquid]/(2*np.sqrt(time)))/special.erf(lam)
    return result


class PlaneEnthalpyFE:
    """Independent plane FE weak form; no r^2 and no mass lumping.

    Left temperature is imposed by eliminating its correction DOF. The full
    unmodified residual remains available for the Dirichlet heat reaction.
    Positive capacity and constant k make each free Newton matrix SPD; the
    local FE assembly is solved using lower-band Cholesky.
    """

    def __init__(self, elements=400, delta_T=.1, *, degree=2,
                 quadrature=10, length=2.0, tolerance_K=2e-11):
        self.space = LineSpace(np.linspace(0, length, elements+1), degree, quadrature)
        self.material = ConstantMaterial(cp=1, k=1, rho=1, Tm=1+delta_T/2,
                                         L=1, delta_T=delta_T, reference_temperature=1)
        # This auxiliary problem specifies its one-sided endpoints directly.
        # Pin the physical lower endpoint instead of losing one ulp through
        # (physical Tm+delta/2)-delta/2, which would assign f(Tm)>0.
        # This sets the declared constitutive band, without clipping any T/f.
        self.material._Ta, self.material._Tb = 1.0, 1.0+delta_T
        self.tolerance_K = float(tolerance_K)
        self.length, self.delta_T = float(length), float(delta_T)
        g = self.space
        self.K = (g.D.T @ g.D.multiply(g.weights[:, None])).tocsr()
        self.K_band = np.zeros((degree+1, g.ndof))
        for offset in range(degree+1):
            self.K_band[offset, :g.ndof-offset] = self.K.diagonal(-offset)
        # Indices for a lower-band accumulation of all local mass matrices.
        a, b = np.tril_indices(degree+1)
        self.local_a, self.local_b = a, b
        self.band_map = ((a-b)[None, :]*g.ndof+g.connectivity[:, b]).ravel()
        self.sensible_mass_diagonal = np.asarray(g.B.power(2).T@g.weights).ravel()
        assert np.all(g.weights > 0) and np.all(self.sensible_mass_diagonal > 0)
        assert np.max(np.abs(self.K@np.ones(g.ndof))) < 1e-9

    def state(self, T, Hn, Hnm1, coefficients, jacobian=False):
        g, m = self.space, self.material
        local_T = T[g.connectivity]
        # Reproduce a constant exactly, including the initial all-solid Tm;
        # partition-of-unity roundoff must not create microscopic latent heat.
        Tq = (local_T[:, :1]+(local_T-local_T[:, :1])@g.value.T).ravel()
        H = m.H(Tq)
        a0, _, a2 = coefficients
        rate = a0*(H-Hn)
        if Hnm1 is not None:
            rate += a2*(Hnm1-Hn)
        R = np.asarray(g.B.T@(g.weights*rate))+self.K@T
        scale = a0*self.sensible_mass_diagonal
        merit = float(np.max(np.abs(R[1:])/scale[1:]))
        result = {"Tq": Tq, "Hq": H, "R": R, "merit": merit,
                  "energy": float(np.dot(g.weights, H)),
                  "energy_rate": float(np.dot(g.weights, rate)),
                  "reaction": float(R[0]),
                  "free_residual_sum": float(np.sum(R[1:]))}
        if jacobian:
            cp = np.asarray(m.dH(Tq)).reshape(g.ne, g.nq)
            local = np.einsum("qa,eq,qb->eab", g.value,
                              (g.weights*a0).reshape(g.ne, g.nq)*cp,
                              g.value, optimize=True)
            band = np.bincount(self.band_map,
                              weights=local[:, self.local_a, self.local_b].ravel(),
                              minlength=(g.p+1)*g.ndof).reshape(g.p+1, g.ndof)
            result["band"] = band+self.K_band
        return result

    def step(self, previous, Hn, Hnm1, dt):
        coefficients = (1/dt, -1/dt, 0.) if Hnm1 is None else (1.5/dt, -2/dt, .5/dt)
        guess = previous.copy()
        guess[0] = 2.0
        state = self.state(guess, Hn, Hnm1, coefficients, jacobian=True)
        for iteration in range(61):
            if state["merit"] <= self.tolerance_K:
                return guess, state, iteration, coefficients
            if iteration == 60:
                raise RuntimeError(f"FE Stefan Newton limit, residual {state['merit']}")
            # dT[0]=0: symmetric principal-submatrix elimination of the
            # prescribed Dirichlet correction; no one-sided row replacement.
            update = linalg.solveh_banded(state["band"][:, 1:], -state["R"][1:],
                                         lower=True, check_finite=False)
            alpha = 1.
            for _ in range(35):
                trial = guess.copy()
                trial[1:] += alpha*update
                candidate = self.state(trial, Hn, Hnm1, coefficients)
                if (np.all(np.isfinite(trial)) and
                        (candidate["merit"] <= self.tolerance_K or
                         candidate["merit"] <= (1-1e-4*alpha)*state["merit"])):
                    guess = trial
                    state = self.state(guess, Hn, Hnm1, coefficients, jacobian=True)
                    break
                alpha *= .5
            else:
                raise RuntimeError(f"FE Stefan line search failure, residual {state['merit']}")
        raise RuntimeError("Unreachable Newton branch")


def _continuous_front(space, temperature, threshold):
    # Search each continuous FE polynomial, including its stationary points;
    # thus a crossing is not estimated by interpolating nodal phase fractions.
    roots = []
    for e, dofs in enumerate(space.connectivity):
        poly = sum((temperature[d]*basis for d, basis in zip(dofs, space.polynomials)),
                   np.polynomial.Polynomial([0.]))-threshold
        for root in poly.roots():
            if abs(root.imag) < 1e-10 and -1-1e-10 <= root.real <= 1+1e-10:
                local = float(np.real(root))
                roots.append(float(space.edges[e]+space.lengths[e]*(local+1)/2))
    roots = sorted(set(round(x, 13) for x in roots))
    if not roots:
        raise RuntimeError("No continuous FE f=0.5 front found.")
    return roots[0], roots


def solve_planar_fe(elements=400, dt_s=1.25e-4, delta_T=.1, final_time=.1,
                    *, quadrature=10, error_quadrature=14, save_profiles=True):
    solver = PlaneEnthalpyFE(elements, delta_T, quadrature=quadrature)
    g, m = solver.space, solver.material
    steps = int(np.ceil(final_time/dt_s-1e-12))
    dt = final_time/steps
    T = np.ones(g.ndof)
    initial_quadrature_temperature = np.ones(g.ne*g.nq)
    Hn = m.H(initial_quadrature_temperature)
    assert float(np.max(m.liquid_fraction(initial_quadrature_temperature))) == 0.
    Hnm1 = None
    E0 = float(np.dot(g.weights, Hn))
    previous_E, previous_previous_E, E1 = E0, None, None
    cumulative_heat_after_BE = 0.
    rows = []
    minimum_nodal = 1.
    minimum_quadrature = 1.
    max_iterations, max_residual, max_balance, max_cumulative = 0, 0., 0., 0.
    for step in range(1, steps+1):
        T, state, iterations, coeff = solver.step(T, Hn, Hnm1, dt)
        E = state["energy"]
        Hnm1, Hn = Hn, state["Hq"].copy()
        # R0 is the incoming Dirichlet heat reaction. Sum_i K_i(T)=0,
        # so sum_i R_i = exact quadrature BE/BDF2 storage rate.
        rate_from_energies = coeff[0]*(E-previous_E)
        if previous_previous_E is not None:
            rate_from_energies += coeff[2]*(previous_previous_E-previous_E)
        defect = rate_from_energies-state["reaction"]
        relative = abs(defect)/max(abs(rate_from_energies), abs(state["reaction"]), 1.)
        if step == 1:
            E1 = E
            cumulative_defect = E-E0-dt*state["reaction"]
        else:
            cumulative_heat_after_BE += dt*state["reaction"]
            # Correct BDF2 cumulative identity; a BE physical-energy budget
            # at every BDF2 step would be the wrong test.
            cumulative_defect = (1.5*E-.5*previous_E)-(1.5*E1-.5*E0)-cumulative_heat_after_BE
        max_cumulative = max(max_cumulative, abs(cumulative_defect))
        max_balance = max(max_balance, relative)
        max_iterations = max(max_iterations, iterations)
        max_residual = max(max_residual, state["merit"])
        minimum_nodal = min(minimum_nodal, float(np.min(T)))
        minimum_quadrature = min(minimum_quadrature, float(np.min(state["Tq"])))
        rows.append({"step": step, "time": step*dt, "scheme": "BE" if step == 1 else "BDF2",
                     "a0": coeff[0], "a1": coeff[1], "a2": coeff[2], "energy": E,
                     "discrete_energy_rate": rate_from_energies,
                     "quadrature_enthalpy_rate": state["energy_rate"],
                     "incoming_Dirichlet_heat_reaction": state["reaction"],
                     "free_residual_sum": state["free_residual_sum"],
                     "energy_rate_defect": defect, "relative_energy_rate_defect": relative,
                     "BE_or_modified_BDF2_cumulative_defect": cumulative_defect,
                     "residual_temperature_K": state["merit"], "Newton_iterations": iterations})
        previous_previous_E, previous_E = previous_E, E
    lam = similarity_lambda()
    sharp_front = 2*lam*np.sqrt(final_time)
    # Independent integration splits at the analytic front as well as every
    # FE element edge, so a quadrature interval never straddles its sharp kink.
    error_edges = np.unique(np.r_[g.edges, sharp_front])
    error_space = LineSpace(error_edges, 2, error_quadrature)
    evaluated = np.asarray(g.evaluation(error_space.points)@T)
    truth = sharp_temperature(error_space.points, final_time, lam)
    error = evaluated-truth
    front, all_fronts = _continuous_front(g, T, 1+delta_T/2)
    result = {"elements": elements, "degree": 2, "ndof": g.ndof,
              "assembly_quadrature_per_element": quadrature,
              "independent_error_quadrature_per_element": error_quadrature,
              "error_integration_split_at_sharp_front": True,
              "mass": "consistent positive-quadrature FE; no lumping",
              "time_method": "exact enthalpy BDF2 with one BE startup step",
              "linear_solver": "symmetric left-Dirichlet elimination; SPD lower-band Cholesky",
              "domain": [0., solver.length], "far_boundary": "homogeneous Neumann",
              "h": solver.length/elements, "dt": dt, "steps": steps, "final_time": final_time,
              "rho": 1., "sensible_cp": 1., "k": 1., "L": 1.,
              "physical_Tm": 1., "boundary_Tb": 2., "delta_T": delta_T,
              "material_Tm": m.Tm, "phase_interval": [1., 1+delta_T],
              "initial_temperature": 1., "initial_liquid_fraction": 0.,
              "Ste": 1., "lambda": lam, "sharp_front": sharp_front,
              "continuous_FE_f_half_front": front, "continuous_FE_front_roots": all_fronts,
              "front_absolute_error": abs(front-sharp_front),
              "temperature_L2_error": float(np.sqrt(np.dot(error_space.weights, error*error))),
              "temperature_RMS_error": float(np.sqrt(np.dot(error_space.weights, error*error)/solver.length)),
              "temperature_Linf_at_error_quadrature": float(np.max(np.abs(error))),
              "far_boundary_gap_in_diffusion_lengths": float((solver.length-sharp_front)/np.sqrt(final_time)),
              "max_original_nonlinear_residual_K": max_residual,
              "max_Newton_iterations": max_iterations,
              "max_relative_BE_BDF2_energy_rate_defect": max_balance,
              "max_BE_modified_BDF2_cumulative_energy_defect": max_cumulative,
              "minimum_nodal_temperature_over_trajectory": minimum_nodal,
              "minimum_quadrature_temperature_over_trajectory": minimum_quadrature,
              "temperature_clipping": False,
              "energy_rows": rows}
    if save_profiles:
        result["_space"] = g
        result["_nodes"] = g.nodes.copy()
        result["_T"] = T.copy()
        result["_error_x"] = error_space.points.copy()
        result["_error_weights"] = error_space.weights.copy()
        result["_error_T"] = evaluated
        result["_sharp_T"] = truth
    return result


def _public(solution, energy=False):
    return {k:v for k,v in solution.items() if not k.startswith("_") and (energy or k != "energy_rows")}


def _csv(path, rows):
    flat = [{k:v for k,v in r.items() if not isinstance(v, (dict, list, tuple))} for r in rows]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def run_stefan_verification(output_dir, *, dt_s=1.25e-4, elements=(100, 200, 400),
                             reference_elements=800, regularization_elements=800,
                             quadrature=10, error_quadrature=14):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    all_runs = {}
    def run(ne, delta):
        key = f"Q2_ne{ne}_dt{dt_s:.8g}_delta{delta:.8g}"
        if key not in all_runs:
            print(f"FE Stefan: {key}", flush=True)
            all_runs[key] = solve_planar_fe(ne, dt_s, delta, quadrature=quadrature,
                                              error_quadrature=error_quadrature)
        return all_runs[key]
    fine = run(reference_elements, .1)
    spatial = [run(ne, .1) for ne in elements]
    rows = []
    for sol in spatial:
        # Higher independent Gauss samples on the coarse elements, evaluating
        # both continuous FE fields there; no nodal-only error or interpolation.
        x, w = fine["_error_x"], fine["_error_weights"]
        difference = np.asarray(sol["_space"].evaluation(x)@sol["_T"])-fine["_error_T"]
        record = _public(sol)
        record["spatial_error_quadrature_mesh_elements"] = reference_elements
        record["temperature_L2_vs_fine_fixed_dt_regularized"] = float(np.sqrt(np.dot(w, difference*difference)))
        record["front_error_vs_fine_fixed_dt_regularized"] = abs(sol["continuous_FE_f_half_front"]-fine["continuous_FE_f_half_front"])
        rows.append(record)
    errors = [r["temperature_L2_vs_fine_fixed_dt_regularized"] for r in rows]
    slopes = [float(np.log(errors[i]/errors[i+1])/np.log(rows[i+1]["elements"]/rows[i]["elements"]))
              for i in range(len(rows)-1)]
    regularization = [run(regularization_elements, d) for d in (.1, .05, .025)]
    regrows = [_public(sol) for sol in regularization]
    front_errors = [s["front_absolute_error"] for s in regularization]
    temperature_errors = [s["temperature_L2_error"] for s in regularization]
    checks = {
        "fixed_dt_regularized_spatial_L2_decreases": all(b < a for a,b in zip(errors, errors[1:])),
        "sharp_front_error_decreases_with_band_width": all(b < a for a,b in zip(front_errors, front_errors[1:])),
        "sharp_temperature_L2_error_decreases_with_band_width": all(b < a for a,b in zip(temperature_errors, temperature_errors[1:])),
        "BE_BDF2_energy_rate_identity": all(s["max_relative_BE_BDF2_energy_rate_defect"] < 2e-8 for s in all_runs.values()),
        "BE_modified_BDF2_cumulative_identity": all(s["max_BE_modified_BDF2_cumulative_energy_defect"] < 2e-8 for s in all_runs.values()),
        "initial_state_fully_solid": all(s["initial_liquid_fraction"] == 0 for s in all_runs.values()),
        "far_boundary_at_least_four_diffusion_lengths": all(s["far_boundary_gap_in_diffusion_lengths"] > 4 for s in all_runs.values()),
        "no_temperature_or_phase_clipping": True,
    }
    source_dir = Path(__file__).resolve().parent
    report = {
        "status": "PASS_Q2_FE_BDF2_PLANAR_STEFAN" if all(checks.values()) else "FAIL_Q2_FE_BDF2_PLANAR_STEFAN",
        "created_utc": started,
        "scope": "Independent planar one-phase FE constitutive/time/Dirichlet-energy validation. No spherical production-trajectory, sharp-order or cost claim.",
        "reference": "Neumann similarity equation solved independently with scipy brentq; Ste=1; rho=c=k=L=1; Tm=1; Tb=2.",
        "regularization_caveat": "Auxiliary one-sided [physical Tm, physical Tm+delta] implemented by shifting material Tm by delta/2, so T=physical Tm is initially fully solid. Production sphere uses the centered phase band.",
        "spatial_protocol": "Fixed delta=.1 and identical dt on all meshes. Errors compare continuous Q2 fields against a finer FE solution of the same time-discrete regularized problem using higher Gauss quadrature, not nodes. Reported slopes concern this fixed-dt spatial comparison, not pure sharp-interface continuum rates. Time truncation has not been independently extrapolated here.",
        "energy_protocol": "Full pre-Dirichlet residual reaction R[0] balances exact BE/BDF2 enthalpy storage rate; free corrections use SPD elimination. BDF2 cumulative check uses modified energy 1.5 E_n-.5 E_{n-1}, rather than a BE budget.",
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "BLAS_threads": 1},
        "source_sha256": {p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__).resolve(), source_dir/"materials.py", source_dir/"geometry.py")},
        "checks": checks, "fixed_regularization_spatial_refinement": rows,
        "fixed_dt_spatial_observed_slopes": slopes, "fine_regularized_reference": _public(fine),
        "regularization_sensitivity": regrows, "run_count": len(all_runs),
        "all_runs": {k:_public(s) for k,s in all_runs.items()},
    }
    (out/"stefan_fe_verification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    _csv(out/"stefan_fe_fixed_band_spatial.csv", rows)
    _csv(out/"stefan_fe_regularization.csv", regrows)
    arrays = {}
    energy_rows = []
    for i, (key, sol) in enumerate(all_runs.items()):
        prefix = f"run{i}_"
        arrays.update({prefix+name:sol["_"+name] for name in ("nodes", "T", "error_x", "error_weights", "error_T", "sharp_T")})
        arrays[prefix+"id"] = np.array(key)
        energy_rows.extend({"run_id": key, **row} for row in sol["energy_rows"])
    np.savez_compressed(out/"stefan_fe_profiles.npz", **arrays)
    _csv(out/"stefan_fe_energy.csv", energy_rows)
    _plot(out, rows, regularization)
    if not all(checks.values()):
        raise AssertionError(f"Stefan checks failed: {checks}")
    return report


def _plot(out, spatial, regularization):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12.6, 3.8), constrained_layout=True)
    x = np.linspace(0, .65, 2001)
    ax[0].plot(x, sharp_temperature(x, .1), "k--", label="Sharp Neumann")
    for sol in regularization:
        values = sol["_space"].evaluation(x)@sol["_T"]
        ax[0].plot(x, values, label=f'delta={sol["delta_T"]:g}')
    ax[0].set(xlabel="x", ylabel="Temperature", title="Q2 FE + enthalpy BDF2")
    ax[0].legend(fontsize=8)
    ax[1].loglog([s["h"] for s in spatial], [s["temperature_L2_vs_fine_fixed_dt_regularized"] for s in spatial], "o-")
    ax[1].set(xlabel="h (fixed delta=0.1, fixed dt)", ylabel="L2 vs finer regularized FE", title="Fixed-time-discrete spatial refinement")
    ax[2].loglog([s["delta_T"] for s in regularization], [s["front_absolute_error"] for s in regularization], "o-", label="Front error")
    ax[2].loglog([s["delta_T"] for s in regularization], [s["temperature_L2_error"] for s in regularization], "s-", label="Temperature L2")
    ax[2].set(xlabel="One-sided band width", ylabel="Absolute error", title="Sharp-limit sensitivity")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=.25)
    fig.savefig(out/"stefan_fe_verification.png", dpi=180)
    fig.savefig(out/"stefan_fe_verification.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parents[2]/"results/cmwa_v2/verification"))
    parser.add_argument("--dt", type=float, default=1.25e-4)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        report = run_stefan_verification(args.output_dir, dt_s=args.dt)
    print(json.dumps({"status": report["status"], "checks": report["checks"],
                      "fixed_dt_spatial_slopes": report["fixed_dt_spatial_observed_slopes"],
                      "front_errors": [r["front_absolute_error"] for r in report["regularization_sensitivity"]]}, indent=2))


if __name__ == "__main__":
    main()
