"""Read-only S5 diagnostics and comparisons from saved, actual FE flow states.

This module never constructs a FlowSolver, regenerates a gmsh mesh, advances a
PDE, or alters a trajectory.  DOLFINx is imported lazily to reconstruct the
stored quadratic curved mesh and its P2/P1 nodal functions.  An unavailable or
unverified reconstruction produces an explicit unavailable FE comparison;
same-grid FV midpoint differences remain separately labelled auxiliaries.

Run only after the isolated formal timing campaign has finished, e.g.::

    python -m code.esl_fe.flow_analysis

The output consists of JSON/CSV data and a brief provenance/definitions note.
No projected streamfunction is used as evidence of original FE flow accuracy.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/cmwa_v2"
from case_inputs import BASE, FLOW_REFERENCE, FLOW_ROLES
PLAN = ROOT / "case_inputs.py"
GOOD_STATUSES = {"COMPLETED_MELTING", "END_TIME_REACHED"}
SCHEMA_VERSION = "cmwa-v2-s5-flow-analysis-2"

# The analysis imports these definitions from the current working tree.  A
# saved trajectory can only be reinterpreted with the identical numerical
# definitions; changing the postprocessing module itself does not invalidate
# a trajectory because it was never a producer dependency.
COMMON_NUMERICAL_SOURCES = (
    "code/esl_fe/geometry.py", "code/esl_fe/materials.py",
    "code/esl_fe/preconditioners.py", "code/esl_fe/thermal.py",
    "code/esl_fe/campaign.py", "code/esl_fe/banded_solve.c",
    "code/esl_fe/build_banded.sh", "code/esl/materials.py",
    "code/esl/preconditioners.py",
)
COUPLED_NUMERICAL_SOURCES = (
    "code/esl_fe/coupled_campaign.py", "code/esl_fe/flow_adapter.py",
    "code/esl/flow.py",
)
COUPLED_CONFIG_FIELDS = {
    "flow_mesh_n", "mushy_C", "mushy_epsilon", "surface_activation_power",
    "coupling_temperature_tolerance_K", "coupling_flux_relative_tolerance",
    "coupling_flux_absolute_tolerance", "coupling_maxiter", "coupling_relaxation",
    "flow_picard_tolerance", "flow_original_relative_residual_tolerance",
}
PAIR_FACTOR_FIELDS = {
    "flow_mesh": {"flow_mesh_n"},
    "thermal_mesh": {"nr_elements", "nmu_elements"},
    "time_4ms_2ms": {"dt"}, "time_2ms_1ms": {"dt"},
    "mushy_resistance": {"mushy_C"},
    "surface_activation": {"surface_activation_power"},
    "preconditioner_M1": {"method"}, "preconditioner_M2": {"method"},
}
# Fixed descriptive partitions registered before S5 results; they introduce
# neither an acceptance tolerance nor a new experimental parameter.
PHASE_DIAGNOSTIC_BINS = ((0., .1), (.1, .5), (.5, .9), (.9, 1.000001))

DIMENSIONLESS_DEFINITIONS = {
    "maximum_velocity": "max(FE nodal vector norm, thermal-cell midpoint vector norm), m/s",
    "eta_reference": "arithmetic mean of eta(T_cell) on phase_cell>0; eta(Tm) if empty",
    "cp_reference": "arithmetic mean of liquid_cp(T_cell) on phase_cell>0; liquid_cp(Tm) if empty",
    "k_reference": "arithmetic mean of blended conductivity(T_cell) on phase_cell>0; conductivity(Tm) if empty",
    "alpha_reference": "k_reference/(rho0*cp_reference), m^2/s",
    "gamma_reference": "surface_tension(Tm), N/m",
    "Re": "rho0*maximum_velocity*R/eta_reference",
    "Pe": "maximum_velocity*R/alpha_reference",
    "Ma": "abs(-2.44e-4)*surface_temperature_range*R/(eta_reference*alpha_reference)",
    "Ca": "eta_reference*maximum_velocity/gamma_reference",
    "We": "rho0*maximum_velocity^2*R/gamma_reference",
    "solid_leakage": "cell midpoint velocity maximum on phase_cell<0.01 / maximum_velocity",
    "pressure_storage": "p_scaled=p_physical*R/eta(Tm); compare modulo a volume-weighted constant",
    "original_FE_divergence": "(d_s u_s+d_z u_z+u_s/s)/R for normalized cylindrical coordinates",
    "phase_diagnostics": "accepted-step mean liquid-fraction bins [0,.1), [.1,.5), [.5,.9), [.9,1.000001]; only nonempty original flow_diagnostics contribute diagnostic maxima",
    "relative_divergence_maximum_context": "first accepted step attaining the history maximum of original FE relative divergence; report its actual time, mean liquid fraction, FE RMS speed, absolute divergence and normal velocity together",
    "common_quadrature_weight": "2*pi*r^2 dr dmu, positive open tensor Gauss; same physical points in both states",
    "relative_velocity_difference": "weighted L2(u_case-u_reference)/weighted L2(u_reference); not an exact-solution error",
    "cost": "stored whole coupled wall time and cost split, including heat, momentum, coupling, and setup",
}

# This is a finite list of one-factor checks from the registered S5 design.
PAIRS = (
    ("flow_mesh", "s5_coupled_Q2_16x24_flow16_M0", "s5_coupled_Q2_16x24_flow24_M0"),
    ("thermal_mesh", "s5_coupled_Q2_16x24_flow24_M0", "s5_coupled_Q2_32x48_flow24_M0"),
    ("time_4ms_2ms", "s5_coupled_Q2_16x24_flow16_dt4ms", "s5_coupled_Q2_16x24_flow16_M0"),
    ("time_2ms_1ms", "s5_coupled_Q2_16x24_flow16_M0", "s5_coupled_Q2_16x24_flow16_dt1ms"),
    ("mushy_resistance", "s5_coupled_Q2_16x24_flow16_M0", "s5_coupled_Q2_16x24_flow16_Cm2e6"),
    ("surface_activation", "s5_coupled_Q2_16x24_flow16_M0", "s5_coupled_Q2_16x24_flow16_b2"),
    ("preconditioner_M1", "s5_coupled_Q2_16x24_flow16_M0", "s5_coupled_Q2_16x24_flow16_M1"),
    ("preconditioner_M2", "s5_coupled_Q2_16x24_flow16_M0", "s5_coupled_Q2_16x24_flow16_M2"),
)
TEMPORAL_TRIPLET = ("s5_coupled_Q2_16x24_flow16_dt4ms",
                    "s5_coupled_Q2_16x24_flow16_M0",
                    "s5_coupled_Q2_16x24_flow16_dt1ms")


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _registered_flow_design() -> dict[str, Any]:
    """Match the flow comparisons with the inputs in case_inputs.py."""
    path = PLAN
    names = list(FLOW_ROLES)
    aliases = {name.removesuffix("_iofix1"): name for name in names}
    registry = dict(reference=FLOW_REFERENCE, experiments=[
        dict(config=name, role=role) for name,role in FLOW_ROLES.items()])
    plan = {"flow_cases": names}
    base_names = {name for _, first, second in PAIRS for name in (first, second)}
    if (not isinstance(aliases, dict) or any(key not in base_names or not isinstance(value, str)
            or not value or "/" in value or "\\" in value or value in (".", "..")
            for key, value in aliases.items())):
        raise ValueError("analysis_plan.flow_case_aliases must map named original S5 identities to explicit case names")
    resolved_names = {name: aliases.get(name, name) for name in base_names}
    if len(set(resolved_names.values())) != len(resolved_names):
        raise ValueError("Flow aliases must preserve distinct registered case identities")
    unknown = sorted(set(resolved_names.values())-set(names))
    if unknown:
        raise ValueError("Explicitly resolved S5 comparison cases are absent from the selected registry: " + str(unknown))
    declared_scope = plan.get("flow_cases", names)
    if (not isinstance(declared_scope, list) or not declared_scope or
            any(not isinstance(name, str) or not name for name in declared_scope)):
        raise ValueError("analysis_plan.flow_cases must be a nonempty list of explicitly named registered cases")
    scope = [aliases.get(name, name) for name in declared_scope]
    if len(set(scope)) != len(scope) or set(scope)-set(names):
        raise ValueError("The explicitly named flow case scope duplicates or leaves the selected registry")
    if registry.get("reference") not in scope:
        raise ValueError("The explicitly registered flow reference is outside the selected flow scope")
    return dict(registry_path=path, registry=registry, aliases=aliases,
                case_scope=scope, registered_names=names,
                pairs=[(kind, resolved_names[first], resolved_names[second]) for kind, first, second in PAIRS],
                temporal_triplet=tuple(resolved_names[name] for name in TEMPORAL_TRIPLET),
                plan_sha256=_sha(PLAN) if PLAN.is_file() else None)


def _normalized_sources(summary: dict[str, Any]) -> dict[str, str]:
    saved = summary.get("source_sha256")
    if not isinstance(saved, dict) or not saved:
        raise ValueError("Saved numerical source hashes are required")
    result = {}
    for key, value in saved.items():
        relative = str(key).replace("\\", "/")
        parts = relative.split("/")
        if (relative.startswith("/") or ":" in relative or
                any(part in ("", ".", "..") for part in parts)):
            raise ValueError("Invalid relative numerical source path: " + str(key))
        if relative in result and result[relative] != value:
            raise ValueError("Conflicting numerical source hashes: " + relative)
        result[relative] = str(value).lower()
    return result


def _verify_current_sources(summary: dict[str, Any], coupled: bool) -> dict[str, Any]:
    saved = _normalized_sources(summary)
    required = COMMON_NUMERICAL_SOURCES + (COUPLED_NUMERICAL_SOURCES if coupled else ())
    missing, mismatch, checked = [], {}, {}
    for relative in required:
        path = ROOT / relative
        if relative not in saved or not path.is_file():
            missing.append(relative)
            continue
        current = _sha(path)
        checked[relative] = current
        if saved[relative] != current:
            mismatch[relative] = dict(saved=saved[relative], current=current)
    if missing or mismatch:
        raise ValueError("Current/saved numerical source mismatch: " +
                         json.dumps(dict(missing=missing, mismatch=mismatch), sort_keys=True))
    return dict(status="NUMERICAL_SOURCES_VERIFIED", checked_sha256=checked,
                scope="Imported material/geometry definitions and registered numerical producer dependencies")


def _fixed_unrejected_path(case: "Case") -> bool:
    rejected = case.summary.get("rejected_steps")
    if rejected is None:
        if case.config.get("allow_step_rejection") is not False:
            return False
    elif rejected != 0:
        return False
    dt = float(case.config["dt"])
    previous = 0.
    for row in case.history:
        actual_dt, time = float(row["dt"]), float(row["time"])
        tolerance = 1e-10*max(1., abs(time), dt)
        if abs(actual_dt-dt) > 1e-12*max(1., dt) or abs(time-previous-actual_dt) > tolerance:
            return False
        previous = time
    return bool(case.history)


def _pair_input_check(case: "Case", reference: "Case", kind: str) -> dict[str, Any]:
    """Require one registered input factor and identical numerical sources."""
    a, b = case.config, reference.config
    source_a, source_b = _normalized_sources(case.summary), _normalized_sources(reference.summary)
    required_sources = COMMON_NUMERICAL_SOURCES
    if kind != "flow_feedback":
        required_sources += COUPLED_NUMERICAL_SOURCES
    source_mismatch = {key: [source_a.get(key), source_b.get(key)]
                       for key in required_sources
                       if key not in source_a or key not in source_b or source_a[key] != source_b[key]}
    # A case name is an identifier, not an input factor.  Output controls,
    # tolerances and retry settings remain ordinary inputs for S5/S5 pairs.
    ignored = {"name"}
    allowed = PAIR_FACTOR_FIELDS.get(kind, set())
    differences, unexpected = {}, {}
    retry_exception = None
    if kind == "flow_feedback":
        if "flow_mesh_n" in a or "flow_mesh_n" not in b:
            unexpected["flow_model"] = "Expected no-flow case and coupled reference in that order"
        extra = set(b)-set(a)
        unknown_extra = extra-COUPLED_CONFIG_FIELDS
        missing_thermal = set(a)-set(b)-{"name"}
        if unknown_extra or missing_thermal:
            unexpected["configuration_fields"] = dict(
                unknown_coupled_fields=sorted(unknown_extra),
                missing_thermal_fields=sorted(missing_thermal))
        ignored |= extra & COUPLED_CONFIG_FIELDS
        retry_fields = {"allow_step_rejection", "minimum_dt_ratio"}
        differing_retry = {key for key in retry_fields if a.get(key) != b.get(key)}
        if differing_retry:
            fixed = (a.get("dt") == b.get("dt") and
                     _fixed_unrejected_path(case) and _fixed_unrejected_path(reference))
            if fixed:
                ignored |= differing_retry
                retry_exception = dict(ignored_fields=sorted(differing_retry),
                    reason="Both actual accepted paths have the same fixed dt and zero rejected steps")
    elif kind not in PAIR_FACTOR_FIELDS:
        unexpected["comparison_kind"] = "Unregistered input factor: " + kind
    for key in sorted((set(a) | set(b))-ignored):
        if key not in a or key not in b or a[key] != b[key]:
            differences[key] = [a.get(key), b.get(key)]
            if key not in allowed:
                unexpected[key] = differences[key]
    if kind != "flow_feedback" and not (set(differences) & allowed):
        unexpected["registered_factor"] = "The stated factor does not change"
    return dict(status="MATCHED_REGISTERED_INPUT_FACTOR"
                if not unexpected and not source_mismatch else "PAIR_INPUT_OR_SOURCE_MISMATCH",
                factor=kind, changed_inputs=differences,
                unexpected_input_differences=unexpected, numerical_source_mismatches=source_mismatch,
                ignored_identifier_fields=["name"], no_flow_retry_exception=retry_exception)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        if not keys:
            stream.write("status\n")
            return
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (json.dumps(value, sort_keys=True)
                                  if isinstance(value, (dict, list)) else value)
                             for key, value in row.items()})


def _finite(values: np.ndarray, description: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"Nonfinite {description}")
    return values


def _cell_geometry_fingerprint(coordinates: np.ndarray,
                               cells: np.ndarray) -> str:
    """Order-independent fingerprint of physical geometric nodes per cell.

    The underlying reconstruction also checks the maximum node distance.
    Rounding here only makes this canonical serialisation insensitive to
    sub-ulp coordinate tabulation differences and signed zero.
    """
    integer = np.rint(np.asarray(coordinates)[:, :2] * 1e12).astype(np.int64)
    records = []
    for cell in np.asarray(cells, dtype=np.int64):
        points = integer[cell]
        order = np.lexsort((points[:, 1], points[:, 0]))
        records.append(points[order].tobytes())
    return hashlib.sha256(b"".join(sorted(records))).hexdigest()


def _coordinate_permutation(old: np.ndarray, new: np.ndarray,
                            tolerance: float = 5e-12) -> tuple[np.ndarray, float]:
    from scipy.spatial import cKDTree
    old, new = _finite(old, "saved coordinates"), _finite(new, "new coordinates")
    if old.shape != new.shape or old.ndim != 2 or old.shape[1] < 2:
        raise ValueError(f"Nodal coordinate layouts differ: {old.shape} / {new.shape}")
    distance, index = cKDTree(old[:, :2]).query(new[:, :2])
    maximum = float(np.max(distance, initial=0.))
    if maximum > tolerance or len(np.unique(index)) != len(index):
        raise ValueError(f"Nodal coordinate matching failed, maximum distance {maximum:g}")
    return index, maximum


@dataclass
class SphereQuadrature:
    radius: float
    nr: int = 48
    nmu: int = 72
    order: int = 4

    def arrays(self) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        if self.radius <= 0 or min(self.nr, self.nmu, self.order) < 1:
            raise ValueError("Positive sphere radius and quadrature parameters required")
        point, weight = leggauss(self.order)
        re = np.linspace(0., self.radius, self.nr+1)
        me = np.linspace(-1., 1., self.nmu+1)
        r = ((re[:-1, None]+re[1:, None])/2+
             np.diff(re)[:, None]*point[None, :]/2).ravel()
        mu = ((me[:-1, None]+me[1:, None])/2+
              np.diff(me)[:, None]*point[None, :]/2).ravel()
        wr = (np.diff(re)[:, None]*weight[None, :]/2).ravel()
        wm = (np.diff(me)[:, None]*weight[None, :]/2).ravel()
        rr, mm = np.meshgrid(r, mu, indexing="ij")
        physical_weight = (2*np.pi*(wr*r*r)[:, None]*wm[None, :]).ravel()
        normalized_points = np.column_stack((
            (rr*np.sqrt(1-mm*mm)/self.radius).ravel(),
            (rr*mm/self.radius).ravel(), np.zeros(rr.size)))
        volume = 4*np.pi*self.radius**3/3
        metadata = dict(nr=self.nr, nmu=self.nmu, order=self.order,
                        points=len(physical_weight), radius_m=self.radius,
                        minimum_weight_m3=float(np.min(physical_weight)),
                        sum_weights_m3=float(np.sum(physical_weight)),
                        analytic_sphere_volume_m3=volume,
                        relative_volume_error=abs(float(np.sum(physical_weight))-volume)/volume,
                        physical_point_sha256=hashlib.sha256(normalized_points.tobytes()).hexdigest(),
                        physical_weight_sha256=hashlib.sha256(physical_weight.tobytes()).hexdigest())
        return normalized_points, physical_weight, metadata


class StoredFEFlow:
    """Reconstruct saved serial P2/P1 nodal functions without solving a PDE."""

    def __init__(self, case: "Case"):
        import basix.ufl
        import dolfinx
        from dolfinx import fem, geometry, mesh
        from mpi4py import MPI
        if MPI.COMM_WORLD.size != 1:
            raise ValueError("Stored serial flow requires one MPI rank")
        self.case, self.fem, self.geometry = case, fem, geometry
        self.mesh_path = case.path / "flow_mesh_data.npz"
        with np.load(self.mesh_path, allow_pickle=False) as data:
            self.saved = {key: np.array(data[key], copy=True) for key in data.files}
        saved = self.saved
        required = ("normalized_geometry_coordinates", "geometry_cell_dofs",
                    "velocity_node_coordinates", "pressure_node_coordinates",
                    "velocity_cell_dofs", "pressure_cell_dofs", "radius_m",
                    "velocity_block_size")
        missing = [key for key in required if key not in saved]
        if missing:
            raise ValueError("Saved mesh metadata missing " + ", ".join(missing))
        self.radius = float(saved["radius_m"])
        if self.radius != case.radius or int(saved["velocity_block_size"]) != 2:
            raise ValueError("Saved radius or velocity block size differs from the declared model")
        old_coordinates = _finite(saved["normalized_geometry_coordinates"], "mesh geometry")
        geometry_dofs = np.asarray(saved["geometry_cell_dofs"], dtype=np.int64)
        if geometry_dofs.ndim != 2 or geometry_dofs.shape[1] != 6:
            raise ValueError("Expected actual six-node quadratic triangle geometry")
        coordinate_element = basix.ufl.element("Lagrange", "triangle", 2, shape=(2,))
        self.coordinate_basis = coordinate_element.basix_element
        self.domain = mesh.create_mesh(MPI.COMM_SELF, geometry_dofs,
                                       coordinate_element, old_coordinates[:, :2])
        if self.domain.geometry.dim != 2 or self.domain.topology.dim != 2:
            raise ValueError("Expected a two-dimensional curved meridian mesh")
        self.V = fem.functionspace(self.domain,
            basix.ufl.element("Lagrange", "triangle", 2, shape=(2,)))
        self.P = fem.functionspace(self.domain, ("Lagrange", 1))
        self.velocity, self.pressure = fem.Function(self.V), fem.Function(self.P)
        if self.V.dofmap.index_map_bs != 2 or self.V.element.needs_dof_transformations:
            raise ValueError("Unsupported non-nodal or transformed velocity DOF layout")
        self.velocity_basis = self.V.element.basix_element
        self.velocity_node_coordinates = self.V.tabulate_dof_coordinates()
        self.vmap, vmax = _coordinate_permutation(saved["velocity_node_coordinates"],
                                                  self.velocity_node_coordinates)
        self.pmap, pmax = _coordinate_permutation(saved["pressure_node_coordinates"],
                                                  self.P.tabulate_dof_coordinates())
        self.ncells = self.domain.topology.index_map(2).size_local
        new_geometry_cells = np.asarray(self.domain.geometry.dofmap)
        old_fingerprint = _cell_geometry_fingerprint(old_coordinates, geometry_dofs)
        new_fingerprint = _cell_geometry_fingerprint(self.domain.geometry.x, new_geometry_cells)
        old_velocity_fingerprint = _cell_geometry_fingerprint(saved["velocity_node_coordinates"],
                                                             saved["velocity_cell_dofs"])
        new_velocity_fingerprint = _cell_geometry_fingerprint(self.velocity_node_coordinates,
            np.array([self.V.dofmap.cell_dofs(c) for c in range(self.ncells)]))
        old_pressure_fingerprint = _cell_geometry_fingerprint(saved["pressure_node_coordinates"],
                                                             saved["pressure_cell_dofs"])
        new_pressure_fingerprint = _cell_geometry_fingerprint(self.P.tabulate_dof_coordinates(),
            np.array([self.P.dofmap.cell_dofs(c) for c in range(self.ncells)]))
        if (old_fingerprint != new_fingerprint or
                old_velocity_fingerprint != new_velocity_fingerprint or
                old_pressure_fingerprint != new_pressure_fingerprint):
            raise ValueError("Reconstructed cell geometry/function-node fingerprints differ")
        self.tree = geometry.bb_tree(self.domain, 2, padding=1e-7)
        self.reconstruction = dict(
            status="VERIFIED_NODAL_RECONSTRUCTION", dolfinx_version=dolfinx.__version__,
            stored_mesh_sha256=_sha(self.mesh_path),
            geometry_cell_node_fingerprint=old_fingerprint,
            velocity_cell_node_fingerprint=old_velocity_fingerprint,
            pressure_cell_node_fingerprint=old_pressure_fingerprint,
            velocity_coordinate_max_distance_normalized=vmax,
            pressure_coordinate_max_distance_normalized=pmax,
            geometry_degree=2, velocity_degree=2, pressure_degree=1,
            cells=self.ncells, velocity_nodes=len(self.vmap), pressure_nodes=len(self.pmap),
            radius_m=self.radius,
            geometry_note="actual stored curved mesh; no gmsh regeneration or mesh interpolation")

    def _load_field(self, field: dict[str, np.ndarray], row: dict[str, Any]) -> str:
        if "velocity_dofs" not in field:
            if row.get("flow_active") is not False:
                raise ValueError("Active flow snapshot lacks actual velocity DOFs")
            self.velocity.x.array[:] = 0.
            self.pressure.x.array[:] = 0.
            state_kind = "DECLARED_INACTIVE_ZERO"
        else:
            values = _finite(field["velocity_dofs"], "velocity DOFs")
            if values.shape != (2*len(self.vmap),):
                raise ValueError("Velocity DOF size differs from saved nodal map")
            self.velocity.x.array[:] = values.reshape(-1, 2)[self.vmap].ravel()
            if "pressure_dofs" not in field:
                raise ValueError("Active flow snapshot lacks pressure DOFs")
            pressure = _finite(field["pressure_dofs"], "pressure DOFs")
            if pressure.shape != (len(self.pmap),):
                raise ValueError("Pressure DOF size differs from saved nodal map")
            self.pressure.x.array[:] = pressure[self.pmap]
            state_kind = "SAVED_FE_COEFFICIENT_VECTOR"
        self.velocity.x.scatter_forward()
        self.pressure.x.scatter_forward()
        return state_kind

    def evaluate(self, field: dict[str, np.ndarray], row: dict[str, Any],
                 points: np.ndarray) -> dict[str, Any]:
        state_kind = self._load_field(field, row)
        candidates = self.geometry.compute_collisions_points(self.tree, points)
        hits = self.geometry.compute_colliding_cells(self.domain, candidates, points)
        cells = np.array([hits.links(i)[0] if len(hits.links(i)) else -1
                          for i in range(len(points))], dtype=np.int32)
        # Convex-hull collision tests are only candidates for a nonaffine
        # triangle.  Verify inclusion using the actual quadratic pullback;
        # try other bounding-box candidates when its reference triangle does
        # not contain the point.  Never silently extrapolate a curved cell.
        containment_tolerance = 2e-10
        valid_indices = np.flatnonzero(cells >= 0)
        initial_order = valid_indices[np.argsort(cells[valid_indices])]
        initial_cells, initial_starts = np.unique(cells[initial_order], return_index=True)
        for cell, where in zip(initial_cells, np.split(initial_order, initial_starts[1:])):
            nodes = self.domain.geometry.x[self.domain.geometry.dofmap[cell], :2]
            reference = self.domain.geometry.cmap.pull_back(points[where, :2], nodes,
                                                            tol=2e-13, maxit=40)
            valid = ((np.min(reference, axis=1) >= -containment_tolerance) &
                     (np.sum(reference, axis=1) <= 1.+containment_tolerance))
            cells[where[~valid]] = -1
        alternative_curved_cell_count = int(np.sum(cells < 0))
        failed_alternative_pullbacks = 0
        for point_index in np.flatnonzero(cells < 0):
            for cell in candidates.links(int(point_index)):
                nodes = self.domain.geometry.x[self.domain.geometry.dofmap[cell], :2]
                try:
                    reference = self.domain.geometry.cmap.pull_back(points[point_index:point_index+1, :2],
                        nodes, tol=2e-13, maxit=40)
                except RuntimeError:
                    failed_alternative_pullbacks += 1
                    continue
                if (np.min(reference) >= -containment_tolerance and
                        float(np.sum(reference)) <= 1.+containment_tolerance):
                    cells[point_index] = cell
                    break
        if np.any(cells < 0):
            raise ValueError(f"{int(np.sum(cells < 0))} common quadrature points lie outside actual curved FE mesh; no extrapolation")
        velocity = np.asarray(self.velocity.eval(points, cells, tol=2e-13, maxit=40)).reshape(-1, 2)
        pressure = np.asarray(self.pressure.eval(points, cells, tol=2e-13, maxit=40)).ravel()
        derivatives = np.empty((len(points), 2, 2))
        maximum_map_error = maximum_value_error = maximum_linear_gradient_error = 0.
        # Independent Basix nodal-basis evaluation gives physical gradients on
        # each nonaffine curved cell.  Function.eval is the value cross-check.
        # In 2D, derivative tables 1/2 denote (1,0)/(0,1), respectively.
        coefficients = self.velocity.x.array.reshape(-1, 2)
        sorted_point_indices = np.argsort(cells)
        sorted_cells, group_starts = np.unique(cells[sorted_point_indices], return_index=True)
        groups = np.split(sorted_point_indices, group_starts[1:])
        for cell, where in zip(sorted_cells, groups):
            geometry_nodes = self.domain.geometry.x[self.domain.geometry.dofmap[cell], :2]
            reference = self.domain.geometry.cmap.pull_back(points[where, :2],
                geometry_nodes, tol=2e-13, maxit=40)
            if (np.min(reference) < -containment_tolerance or
                    np.max(np.sum(reference, axis=1)) > 1.+containment_tolerance):
                raise ValueError("Selected curved-cell pullback lies outside its reference triangle")
            mapped = self.domain.geometry.cmap.push_forward(reference, geometry_nodes)
            maximum_map_error = max(maximum_map_error,
                float(np.max(np.abs(mapped-points[where, :2]))))
            basis = self.velocity_basis.tabulate(1, reference)
            geometry_basis = self.coordinate_basis.tabulate(1, reference)
            if basis.shape[2:] != (6, 1) or geometry_basis.shape[2:] != (6, 1):
                raise ValueError("Unsupported Basix scalar P2 basis shape")
            grad_reference = np.stack((basis[1, :, :, 0], basis[2, :, :, 0]), axis=-1)
            geometry_gradient = np.stack((geometry_basis[1, :, :, 0],
                                           geometry_basis[2, :, :, 0]), axis=-1)
            jacobian = np.einsum("qai,aj->qji", geometry_gradient, geometry_nodes)
            determinant = np.linalg.det(jacobian)
            if (np.any(np.abs(determinant) <= 1e-18) or
                    np.any(determinant*determinant[0] <= 0.)):
                raise ValueError("Singular or orientation-changing reconstructed curved cell")
            inverse_jacobian = np.linalg.inv(jacobian)
            local_dofs = self.V.dofmap.cell_dofs(int(cell))
            local = coefficients[local_dofs]
            nodal_coordinates = self.velocity_node_coordinates[local_dofs, :2]
            linear_gradient = np.einsum("qci,qij->qcj",
                np.einsum("qai,ac->qci", grad_reference, nodal_coordinates), inverse_jacobian)
            maximum_linear_gradient_error = max(maximum_linear_gradient_error,
                float(np.max(np.abs(linear_gradient-np.eye(2)[None, :, :]))))
            calculated = basis[0, :, :, 0] @ local
            maximum_value_error = max(maximum_value_error,
                float(np.max(np.abs(calculated-velocity[where]))))
            derivative_reference = np.einsum("qai,ac->qci", grad_reference, local)
            derivatives[where] = np.einsum("qci,qij->qcj", derivative_reference,
                                           inverse_jacobian)/self.radius
        value_scale = max(float(np.max(np.abs(velocity), initial=0.)), 1e-10)
        if (maximum_map_error > 2e-11 or maximum_value_error > 2e-11*value_scale or
                maximum_linear_gradient_error > 2e-9):
            raise ValueError(f"Curved-map/value cross-check failed: map {maximum_map_error:g}, u {maximum_value_error:g}")
        if np.any(points[:, 0] <= 0.):
            raise ValueError("Common open quadrature must avoid the cylindrical axis")
        divergence = (derivatives[:, 0, 0]+derivatives[:, 1, 1]+
                      velocity[:, 0]/(points[:, 0]*self.radius))
        return dict(velocity=_finite(velocity, "FE velocity samples"),
                    divergence=_finite(divergence, "FE physical divergence"),
                    pressure_Pa=_finite(pressure*self.case.eta_Tm/self.radius, "FE pressure"),
                    diagnostics=dict(state_kind=state_kind,
                        coverage="all positive common Gauss points inside actual curved mesh",
                        curved_reference_containment_tolerance=containment_tolerance,
                        alternative_curved_cell_candidates_tested=alternative_curved_cell_count,
                        failed_alternative_pullbacks=failed_alternative_pullbacks,
                        map_roundtrip_max_normalized=maximum_map_error,
                        coordinate_linear_gradient_reproduction_max=maximum_linear_gradient_error,
                        direct_Basix_vs_dolfinx_value_max_m_s=maximum_value_error))


class Case:
    def __init__(self, path: Path, role: str):
        self.path, self.name, self.role = path, path.name, role
        self.summary = _json(path / "summary.json")
        self.config = self.summary["configuration"]
        if _json(path / "configuration.json") != self.config:
            raise ValueError("Saved configuration and summary configuration differ")
        provenance = _json(path / "provenance.json")
        if _normalized_sources(provenance) != _normalized_sources(self.summary):
            raise ValueError("Producer provenance and summary numerical source hashes differ")
        self.source_verification = _verify_current_sources(
            self.summary, "flow_mesh_n" in self.config)
        self.radius = float(self.config.get("radius", .001))
        from .materials import ZirconiumMaterial
        self.material = ZirconiumMaterial(self.config.get("delta_T", 10.),
            self.config.get("emissivity", .3), self.config.get("solid_k_extension", "endpoint"))
        self.eta_Tm = float(self.material.viscosity(self.material.Tm))
        from .compact import read_history
        self.history = read_history(path)
        times = [row["time"] for row in self.history]
        if not times or np.any(np.diff(times) <= 0.):
            raise ValueError("Complete, strictly increasing actual history required")
        self.fe = None
        self.fe_error = None

    def event(self, fraction: float) -> float | None:
        # Include the actual all-solid initial condition, rather than silently
        # extrapolating a threshold that was never attained.
        times = np.r_[0., [row["time"] for row in self.history]]
        fractions = np.r_[0., [row["liquid_fraction"] for row in self.history]]
        hits = np.flatnonzero(fractions >= fraction)
        if not len(hits):
            return None
        index = int(hits[0])
        if index == 0:
            return 0.
        f0, f1 = fractions[index-1:index+1]
        if f1 <= f0:
            return float(times[index])
        return float(times[index-1]+(times[index]-times[index-1])*(fraction-f0)/(f1-f0))

    def snapshot_times(self) -> dict[float, Path]:
        return {float(path.stem[7:]): path for path in sorted(self.path.glob("field_t*.npz"))}

    def field(self, time: float) -> tuple[dict[str, np.ndarray], dict[str, Any], Path]:
        files = self.snapshot_times()
        if time not in files:
            raise ValueError(f"No actually stored common-time snapshot at t={time:g}")
        path = files[time]
        with np.load(path, allow_pickle=False) as data:
            field = {key: np.array(data[key], copy=True) for key in data.files}
        actual_time = float(field["time"])
        row = min(self.history, key=lambda row: abs(row["time"]-actual_time))
        if abs(row["time"]-actual_time) > 2e-9 or abs(time-actual_time) > 5.1e-7:
            raise ValueError("Snapshot and actual accepted history time differ")
        return field, row, path

    def finite_element(self) -> StoredFEFlow:
        if self.fe_error is not None:
            raise RuntimeError(self.fe_error)
        if self.fe is None:
            try:
                self.fe = StoredFEFlow(self)
            except Exception as error:
                self.fe_error = f"{type(error).__name__}: {error}"
                raise
        return self.fe


def _weighted_velocity_metrics(a: dict[str, Any], b: dict[str, Any],
                               weights: np.ndarray, radius: float) -> dict[str, Any]:
    volume = float(np.sum(weights))
    na = float(np.sqrt(np.sum(weights*np.sum(a["velocity"]**2, axis=1))))
    nb = float(np.sqrt(np.sum(weights*np.sum(b["velocity"]**2, axis=1))))
    difference = float(np.sqrt(np.sum(weights*np.sum((a["velocity"]-b["velocity"])**2, axis=1))))
    div_a = float(np.sqrt(np.sum(weights*a["divergence"]**2)/volume))
    div_b = float(np.sqrt(np.sum(weights*b["divergence"]**2)/volume))
    dp = a["pressure_Pa"]-b["pressure_Pa"]
    pressure_shift = float(np.sum(weights*dp)/volume)
    dp = dp-pressure_shift
    return dict(velocity_difference_L2_m5_2_s=difference,
                velocity_difference_RMS_m_s=difference/np.sqrt(volume),
                relative_velocity_difference_L2_to_reference=difference/nb if nb > 1e-30 else None,
                case_velocity_RMS_m_s=na/np.sqrt(volume),
                reference_velocity_RMS_m_s=nb/np.sqrt(volume),
                case_divergence_RMS_per_s=div_a, reference_divergence_RMS_per_s=div_b,
                case_relative_divergence=radius*div_a/(na/np.sqrt(volume)) if na > 1e-30 else None,
                reference_relative_divergence=radius*div_b/(nb/np.sqrt(volume)) if nb > 1e-30 else None,
                divergence_difference_RMS_per_s=float(np.sqrt(np.sum(weights*(a["divergence"]-b["divergence"])**2)/volume)),
                pressure_difference_RMS_mod_constant_Pa=float(np.sqrt(np.sum(weights*dp*dp)/volume)),
                removed_pressure_difference_mean_Pa=pressure_shift)


def _auxiliary_midpoint(case: Case, reference: Case, a: dict[str, np.ndarray],
                        b: dict[str, np.ndarray]) -> dict[str, Any]:
    keys = ("u_r_cell", "u_theta_cell")
    if any(key not in a or key not in b for key in keys):
        return dict(status="UNAVAILABLE", reason="At least one snapshot has no saved active midpoint velocity")
    if (case.config["nr_elements"] != reference.config["nr_elements"] or
            case.config["nmu_elements"] != reference.config["nmu_elements"] or
            case.config.get("radial_grading", 1.) != reference.config.get("radial_grading", 1.)):
        return dict(status="UNAVAILABLE", reason="Different thermal midpoint grids; no interpolation used as an FE error")
    nr, nm = case.config["nr_elements"], case.config["nmu_elements"]
    re = case.radius*np.linspace(0., 1., nr+1)**case.config.get("radial_grading", 1.)
    me = np.linspace(-1., 1., nm+1)
    weight = 2*np.pi*np.diff(re**3)[:, None]/3*np.diff(me)[None, :]
    delta2 = (a[keys[0]]-b[keys[0]])**2+(a[keys[1]]-b[keys[1]])**2
    ref2 = b[keys[0]]**2+b[keys[1]]**2
    numerator = float(np.sum(weight*delta2)); denominator = float(np.sum(weight*ref2))
    return dict(status="AUXILIARY_MIDPOINT_ONLY", physical_volume_weighted=True,
                difference_RMS_m_s=float(np.sqrt(numerator/np.sum(weight))),
                relative_difference_L2=float(np.sqrt(numerator/denominator)) if denominator > 1e-60 else None,
                scope="FV midpoint samples of actual FE velocity; no within-cell FE integral or divergence claim")


def _thermal_difference(case: Case, reference: Case,
                        a: dict[str, np.ndarray], b: dict[str, np.ndarray],
                        quadrature: SphereQuadrature) -> dict[str, Any]:
    from .geometry import TensorSphere
    from .campaign import surface_extrema
    # Independent physical comparison quadrature uses the same open Gauss
    # rule; TensorSphere.sample evaluates T_h before applying nonlinear phase.
    point, weight = leggauss(quadrature.order)
    re = np.linspace(0., case.radius, quadrature.nr+1)
    me = np.linspace(-1., 1., quadrature.nmu+1)
    r = ((re[:-1, None]+re[1:, None])/2+np.diff(re)[:, None]*point/2).ravel()
    mu = ((me[:-1, None]+me[1:, None])/2+np.diff(me)[:, None]*point/2).ravel()
    wr = (np.diff(re)[:, None]*weight/2).ravel()
    wm = (np.diff(me)[:, None]*weight/2).ravel()
    physical_weight = 2*np.pi*(wr*r*r)[:, None]*wm[None, :]
    values = []
    for source, field in ((case, a), (reference, b)):
        c = source.config
        grid = TensorSphere(c["nr_elements"], c["nmu_elements"], c["p"], source.radius,
                            c["quadrature"], c.get("radial_grading", 1.))
        T = grid.sample(field["x"], r, mu)
        f = source.material.liquid_fraction(T)
        values.append((T, f, surface_extrema(grid, field["x"])))
    delta = values[0][0]-values[1][0]
    return dict(temperature_difference_RMS_K=float(np.sqrt(np.sum(physical_weight*delta*delta)/np.sum(physical_weight))),
                temperature_difference_sample_max_K=float(np.max(np.abs(delta))),
                liquid_fraction_field_difference_RMS=float(np.sqrt(np.sum(physical_weight*(values[0][1]-values[1][1])**2)/np.sum(physical_weight))),
                total_liquid_fraction_difference=float(np.sum(physical_weight*(values[0][1]-values[1][1]))/np.sum(physical_weight)),
                case_surface_min_K=values[0][2][0], case_surface_max_K=values[0][2][1],
                reference_surface_min_K=values[1][2][0], reference_surface_max_K=values[1][2][1])


def _reference_property_check(case: Case, field: dict[str, np.ndarray],
                              row: dict[str, Any]) -> dict[str, Any]:
    """Audit recorded dimensionless definitions from the exact last flow input.

    The actual momentum solve used its converged thermal Picard guess.  That
    stored flow_T_cell is deliberately used here instead of substituting the
    accepted thermal candidate, even when the two temperatures are very close.
    """
    material = case.material
    if "flow_T_cell" in field and "flow_liquid_fraction_cell" in field:
        T = _finite(field["flow_T_cell"], "exact saved flow temperature input")
        phase = _finite(field["flow_liquid_fraction_cell"], "exact saved flow phase input")
        if T.shape != phase.shape:
            raise ValueError("Saved exact flow temperature/phase layouts differ")
        active = T[phase > 0.]
        origin = "exact stored last momentum temperature/phase input"
    elif row.get("flow_active") is False:
        active = np.empty(0)
        origin = "declared inactive zero-flow branch, reference properties at Tm"
    else:
        return dict(status="UNAVAILABLE", reason="No exact last momentum thermal-input arrays stored")
    eta = float(np.mean(material.viscosity(active))) if len(active) else case.eta_Tm
    cp = float(np.mean(material.liquid_cp(active))) if len(active) else float(material.liquid_cp(material.Tm))
    k = float(np.mean(material.conductivity(active))) if len(active) else float(material.conductivity(material.Tm))
    alpha, gamma = k/(material.rho*cp), float(material.surface_tension(material.Tm))
    computed = dict(reference_viscosity_Pa_s=eta, reference_liquid_cp_J_kgK=cp,
                    reference_conductivity_W_mK=k, reference_diffusivity_m2_s=alpha,
                    reference_surface_tension_N_m=gamma, reference_active_midpoint_count=len(active))
    U = float(row.get("maximum_velocity", 0.))
    computed.update(Re=material.rho*U*case.radius/eta, Pe=U*case.radius/alpha,
                    Ma=abs(-2.44e-4)*row["surface_temperature_range"]*case.radius/(eta*alpha),
                    Ca=eta*U/gamma, We=material.rho*U*U*case.radius/gamma)
    maximum_velocity_check = None
    if "velocity_dofs" in field and "u_r_cell" in field and "u_theta_cell" in field:
        Unodal = float(np.max(np.linalg.norm(field["velocity_dofs"].reshape(-1, 2), axis=1)))
        Ucell = float(np.max(np.hypot(field["u_r_cell"], field["u_theta_cell"])))
        maximum_velocity_check = dict(recomputed_nodal_max_m_s=Unodal,
            recomputed_cell_max_m_s=Ucell, recomputed_combined_max_m_s=max(Unodal, Ucell),
            recorded_combined_max_m_s=U, absolute_difference_m_s=abs(max(Unodal, Ucell)-U))
    discrepancies = {key: abs(float(row[key])-float(value))/max(abs(float(value)), 1e-30)
                     for key, value in computed.items() if key in row}
    maximum = max(discrepancies.values(), default=0.)
    velocity_ok = maximum_velocity_check is None or maximum_velocity_check["absolute_difference_m_s"] <= 2e-12*max(U, 1e-10)
    return dict(status="MATCH" if maximum <= 2e-12 and velocity_ok else "MISMATCH",
                input_origin=origin, recomputed=computed,
                maximum_velocity_check=maximum_velocity_check,
                relative_discrepancies=discrepancies, maximum_relative_discrepancy=maximum)


def compare_pair(case: Case, reference: Case, kind: str,
                 nr: int, nmu: int, order: int, refined_order: int,
                 enable_fe: bool = True) -> list[dict[str, Any]]:
    input_check = _pair_input_check(case, reference, kind)
    if input_check["status"] != "MATCHED_REGISTERED_INPUT_FACTOR":
        return [dict(kind=kind, case=case.name, reference=reference.name,
                     status="PAIR_INPUT_OR_SOURCE_MISMATCH", input_check=input_check,
                     reason="Complete resolved inputs or numerical sources differ beyond the registered factor")]
    if case.radius != reference.radius:
        raise ValueError("Only the same physical sphere may be compared")
    times = sorted(set(case.snapshot_times()) & set(reference.snapshot_times()))
    rows = []
    quadrature = SphereQuadrature(case.radius, nr, nmu, order)
    points, weights, quadrature_metadata = quadrature.arrays()
    refined = (SphereQuadrature(case.radius, nr, nmu, refined_order)
               if refined_order > order else None)
    refined_arrays = refined.arrays() if refined is not None else None
    if not times:
        return [dict(kind=kind, case=case.name, reference=reference.name,
                     status="UNAVAILABLE", reason="No common actually stored fixed-time snapshots")]
    for time in times:
        a, row_a, path_a = case.field(time)
        b, row_b, path_b = reference.field(time)
        record = dict(kind=kind, case=case.name, reference=reference.name, time_s=time,
                      input_check=input_check,
                      case_snapshot_sha256=_sha(path_a), reference_snapshot_sha256=_sha(path_b),
                      common_quadrature=quadrature_metadata,
                      auxiliary_midpoint_comparison=_auxiliary_midpoint(case, reference, a, b),
                      case_dimensionless_reference_check=_reference_property_check(case, a, row_a),
                      reference_dimensionless_reference_check=_reference_property_check(reference, b, row_b),
                      thermal_comparison=_thermal_difference(case, reference, a, b, quadrature))
        if refined_arrays is not None:
            refined_thermal = _thermal_difference(case, reference, a, b, refined)
            thermal_keys = ("temperature_difference_RMS_K", "liquid_fraction_field_difference_RMS",
                            "total_liquid_fraction_difference")
            record["independent_quadrature_check"] = dict(
                status="THERMAL_QUADRATURE_AVAILABLE_FE_PENDING" if enable_fe else "THERMAL_QUADRATURE_AVAILABLE_FE_DISABLED",
                quadrature=refined_arrays[2], thermal_metrics=refined_thermal,
                thermal_absolute_changes={key: abs(record["thermal_comparison"][key]-refined_thermal[key])
                                          for key in thermal_keys},
                thermal_relative_changes={key: abs(record["thermal_comparison"][key]-refined_thermal[key])/
                                          max(abs(refined_thermal[key]), 1e-30) for key in thermal_keys},
                note="Higher-order integration sensitivity on the same physical partition; no mesh-convergence certificate")
        if not enable_fe:
            record.update(status="FE_COMPARISON_DISABLED", fe_comparison=None)
            rows.append(record)
            continue
        try:
            fa, fb = case.finite_element(), reference.finite_element()
            va, vb = fa.evaluate(a, row_a, points), fb.evaluate(b, row_b, points)
            metrics = _weighted_velocity_metrics(va, vb, weights, case.radius)
            record.update(status="SAVED_FE_COMPARISON", fe_comparison=metrics,
                          case_reconstruction=fa.reconstruction, reference_reconstruction=fb.reconstruction,
                          case_evaluation=va["diagnostics"], reference_evaluation=vb["diagnostics"])
            if refined_arrays is not None:
                rp, rw, rm = refined_arrays
                refined_metrics = _weighted_velocity_metrics(fa.evaluate(a, row_a, rp),
                    fb.evaluate(b, row_b, rp), rw, case.radius)
                primary = metrics["velocity_difference_RMS_m_s"]
                fine = refined_metrics["velocity_difference_RMS_m_s"]
                record["independent_quadrature_check"].update(
                    status="THERMAL_AND_FE_QUADRATURE_AVAILABLE", quadrature=rm, metrics=refined_metrics,
                    difference_RMS_absolute_change_m_s=abs(primary-fine),
                    difference_RMS_relative_change=abs(primary-fine)/max(abs(fine), 1e-30))
        except Exception as error:
            record.update(status="FE_COMPARISON_UNAVAILABLE", fe_comparison=None,
                          reason=f"{type(error).__name__}: {error}",
                          scope="No FE error inferred from midpoint samples or projected flux divergence")
            if "independent_quadrature_check" in record:
                record["independent_quadrature_check"].update(status="THERMAL_QUADRATURE_AVAILABLE_FE_UNAVAILABLE",
                    fe_reason=f"{type(error).__name__}: {error}")
        rows.append(record)
    return rows


def _flatten_history(case: Case) -> list[dict[str, Any]]:
    result = []
    direct = ("step", "time", "dt", "liquid_fraction", "mean_temperature", "center_temperature",
              "min_surface_temperature", "max_surface_temperature", "surface_temperature_range",
              "maximum_velocity", "cell_sample_maximum_velocity", "solid_maximum_velocity",
              "solid_to_maximum_velocity_ratio", "Re", "Pe", "Ma", "Ca", "We", "flow_active",
              "coupling_iterations", "coupling_temperature_change_K", "coupling_flux_relative_change",
              "normalized_BDF_energy_balance", "BDF_energy_rate_defect_W", "wall_seconds",
              "reference_viscosity_Pa_s", "reference_liquid_cp_J_kgK", "reference_conductivity_W_mK",
              "reference_diffusivity_m2_s", "reference_surface_tension_N_m", "reference_active_midpoint_count")
    flow = ("true_nonlinear_residual_norm", "true_nonlinear_relative_residual", "fe_velocity_rms_m_s",
            "fe_divergence_rms_per_s", "fe_relative_divergence", "fe_normal_velocity_rms_m_s",
            "fe_relative_normal_velocity", "raw_fv_divergence_max_per_s", "fv_divergence_max_per_s",
            "flux_projection_relative_l2_correction", "flux_projection_relative_weighted_correction",
            "picard_iterations", "picard_relative_velocity_change", "mesh_cells", "mixed_dofs")
    transfer = ("analytic_reconstructed_divergence_max_m2_s", "face_flux_reconstruction_relative_max",
                "roundoff_boundary_psi_closure_max_m3_s_without_2pi")
    gamma_Tm = float(case.material.surface_tension(case.material.Tm))
    alpha_Tm = float(case.material.conductivity(case.material.Tm)/(case.material.rho*case.material.liquid_cp(case.material.Tm)))
    for row in case.history:
        item = dict(case=case.name, role=case.role, **{key: row.get(key) for key in direct})
        item.update({"original_flow_"+key: row.get("flow_diagnostics", {}).get(key) for key in flow})
        item.update({"transfer_"+key: row.get("transfer_diagnostics", {}).get(key) for key in transfer})
        U = float(row.get("maximum_velocity", 0.))
        deltaT = float(row.get("surface_temperature_range", 0.))
        item.update(fixed_Tm_reference_Re=case.material.rho*U*case.radius/case.eta_Tm,
                    fixed_Tm_reference_Pe=U*case.radius/alpha_Tm,
                    fixed_Tm_reference_Ma=abs(-2.44e-4)*deltaT*case.radius/(case.eta_Tm*alpha_Tm),
                    fixed_Tm_reference_Ca=case.eta_Tm*U/gamma_Tm,
                    fixed_Tm_reference_We=case.material.rho*U*U*case.radius/gamma_Tm)
        if row.get("Re", 0.) > 0.:
            item["eta_recovered_from_recorded_Re_Pa_s"] = case.material.rho*U*case.radius/row["Re"]
        if row.get("Pe", 0.) > 0.:
            item["alpha_recovered_from_recorded_Pe_m2_s"] = U*case.radius/row["Pe"]
        result.append(item)
    return result


def _maximum(case: Case, key: str, subkey: str | None = None) -> float | None:
    values = [(row.get(key, {}) or {}).get(subkey) if subkey else row.get(key) for row in case.history]
    values = [float(value) for value in values if value is not None]
    return max(values) if values else None


def _phase_flow_diagnostics(case: Case) -> dict[str, Any]:
    """Describe the original FE diagnostics without changing any threshold.

    Absolute diagnostics and their relative normalizations are retained
    together: a very small FE RMS speed can amplify a relative diagnostic.
    Empty phase intervals have count zero and null diagnostic maxima.
    """
    diagnostic_keys = {
        "maximum_original_FE_relative_divergence": "fe_relative_divergence",
        "maximum_original_FE_divergence_RMS_per_s": "fe_divergence_rms_per_s",
        "maximum_original_FE_relative_normal_velocity": "fe_relative_normal_velocity",
        "maximum_original_FE_normal_velocity_RMS_m_s": "fe_normal_velocity_rms_m_s",
        "maximum_original_FE_velocity_RMS_m_s": "fe_velocity_rms_m_s",
        "maximum_flux_projection_relative_L2_correction": "flux_projection_relative_l2_correction",
        "maximum_flux_projection_relative_weighted_correction": "flux_projection_relative_weighted_correction",
    }

    def maxima(rows: list[dict[str, Any]]) -> dict[str, float | None]:
        output = {}
        for name, key in diagnostic_keys.items():
            values = [float(row["flow_diagnostics"][key]) for row in rows
                      if row["flow_diagnostics"].get(key) is not None]
            output[name] = max(values) if values else None
        return output

    flow_rows = [row for row in case.history if row.get("flow_diagnostics")]
    relative_rows = [row for row in flow_rows
                     if row["flow_diagnostics"].get("fe_relative_divergence") is not None]
    context = None
    if relative_rows:
        # Histories are strictly chronological; max retains the first tie.
        peak = max(relative_rows, key=lambda row: float(row["flow_diagnostics"]["fe_relative_divergence"]))
        diagnostic = peak["flow_diagnostics"]
        context = dict(step=peak.get("step"), time_s=peak["time"],
            liquid_fraction=peak["liquid_fraction"],
            original_FE_velocity_RMS_m_s=diagnostic.get("fe_velocity_rms_m_s"),
            original_FE_divergence_RMS_per_s=diagnostic.get("fe_divergence_rms_per_s"),
            original_FE_normal_velocity_RMS_m_s=diagnostic.get("fe_normal_velocity_rms_m_s"),
            original_FE_relative_divergence=diagnostic.get("fe_relative_divergence"),
            original_FE_relative_normal_velocity=diagnostic.get("fe_relative_normal_velocity"),
            flux_projection_relative_L2_correction=diagnostic.get("flux_projection_relative_l2_correction"),
            flux_projection_relative_weighted_correction=diagnostic.get("flux_projection_relative_weighted_correction"),
            selection="first accepted history row attaining the maximum original FE relative divergence")
    bins = []
    for index, (low, high) in enumerate(PHASE_DIAGNOSTIC_BINS):
        last = index == len(PHASE_DIAGNOSTIC_BINS)-1
        accepted = [row for row in case.history
                    if low <= row["liquid_fraction"] and
                    (row["liquid_fraction"] <= high if last else row["liquid_fraction"] < high)]
        available = [row for row in accepted if row.get("flow_diagnostics")]
        item = dict(phase_bin=f"[{low:.7g},{high:.7g}{']' if last else ')'}",
                    liquid_fraction_lower_inclusive=low, liquid_fraction_upper=high,
                    upper_endpoint_inclusive=last, accepted_steps_in_bin=len(accepted),
                    steps_with_original_flow_diagnostics=len(available),
                    first_diagnostic_time_s=available[0]["time"] if available else None,
                    last_diagnostic_time_s=available[-1]["time"] if available else None)
        item.update(maxima(available))
        bins.append(item)
    return dict(history_steps_with_original_flow_diagnostics=len(flow_rows),
                original_FE_relative_divergence_maximum_context=context,
                phase_diagnostics=bins,
                all_history_absolute_diagnostics={key: value for key, value in maxima(flow_rows).items()
                    if key in ("maximum_original_FE_divergence_RMS_per_s",
                               "maximum_original_FE_normal_velocity_RMS_m_s",
                               "maximum_original_FE_velocity_RMS_m_s")})


def case_metrics(case: Case) -> dict[str, Any]:
    summary = case.summary
    total = float(summary["wall_seconds"])
    costs = summary.get("cost_seconds", {})
    result = dict(case=case.name, role=case.role, status=summary["status"],
                  method=case.config.get("method"), p=case.config["p"],
                  nr_elements=case.config["nr_elements"], nmu_elements=case.config["nmu_elements"],
                  flow_mesh_n=case.config.get("flow_mesh_n"), dt_s=case.config["dt"],
                  mushy_C=case.config.get("mushy_C", 1e6),
                  surface_activation_power=case.config.get("surface_activation_power", 1.),
                  steps=summary["steps"], final_time_s=case.history[-1]["time"],
                  final_liquid_fraction=case.history[-1]["liquid_fraction"],
                  t50_s=case.event(.5), t90_s=case.event(.9), t99_s=case.event(.99), t999_s=case.event(.999),
                  whole_coupled_wall_seconds=total,
                  accounted_cost_sum_seconds=float(sum(costs.values())),
                  cost_accounting_difference_seconds=total-float(sum(costs.values())),
                  flow_calls=summary.get("flow_calls"), coupling_iterations_attempted=summary.get("coupling_iterations_attempted"),
                  linear_iterations=summary.get("linear_iterations"), peak_rss_MiB=summary.get("peak_rss_MiB"),
                  maximum_velocity_m_s=_maximum(case, "maximum_velocity"),
                  maximum_Pe=_maximum(case, "Pe"), maximum_Re=_maximum(case, "Re"),
                  maximum_Ma=_maximum(case, "Ma"), maximum_Ca=_maximum(case, "Ca"), maximum_We=_maximum(case, "We"),
                  maximum_solid_to_maximum_velocity_ratio=_maximum(case, "solid_to_maximum_velocity_ratio"),
                  maximum_original_NS_relative_residual=_maximum(case, "flow_diagnostics", "true_nonlinear_relative_residual"),
                  maximum_original_FE_relative_divergence=_maximum(case, "flow_diagnostics", "fe_relative_divergence"),
                  maximum_original_FE_relative_normal_velocity=_maximum(case, "flow_diagnostics", "fe_relative_normal_velocity"),
                  maximum_flux_projection_relative_L2_correction=_maximum(case, "flow_diagnostics", "flux_projection_relative_l2_correction"),
                  maximum_normalized_BDF_energy_balance=_maximum(case, "normalized_BDF_energy_balance"),
                  summary_sha256=_sha(case.path/"summary.json"),
                  history_sha256=_sha(case.path/("history.csv" if (case.path/"history.csv").exists() else "history.jsonl")))
    result.update({"cost_"+key+"_seconds": value for key, value in costs.items()})
    diagnostics = _phase_flow_diagnostics(case)
    result.update(diagnostics.pop("all_history_absolute_diagnostics"))
    result.update(diagnostics)
    return result


def _comparison_csv(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        row = {key: record.get(key) for key in ("kind", "case", "reference", "time_s", "status", "reason")}
        row.update(record.get("fe_comparison") or {})
        row.update(record.get("thermal_comparison") or {})
        check = record.get("independent_quadrature_check") or {}
        for key in ("difference_RMS_absolute_change_m_s", "difference_RMS_relative_change"):
            row["quadrature_"+key] = check.get(key)
        row["quadrature_status"] = check.get("status")
        for quantity, value in (check.get("thermal_absolute_changes") or {}).items():
            row["quadrature_"+quantity+"_absolute_change"] = value
        for quantity, value in (check.get("thermal_relative_changes") or {}).items():
            row["quadrature_"+quantity+"_relative_change"] = value
        auxiliary = record.get("auxiliary_midpoint_comparison") or {}
        row.update({"auxiliary_midpoint_"+key: auxiliary.get(key)
                    for key in ("status", "difference_RMS_m_s", "relative_difference_L2")})
        rows.append(row)
    return rows


def _empirical_temporal_changes(metrics: list[dict[str, Any]],
                                comparisons: list[dict[str, Any]],
                                names: tuple[str, str, str] = TEMPORAL_TRIPLET) -> list[dict[str, Any]]:
    """Describe the three registered time paths, without claiming asymptotia."""
    by_name = {row["case"]: row for row in metrics}
    if any(name not in by_name for name in names):
        return [dict(status="UNAVAILABLE", reason="All three registered temporal trajectories required")]
    result = []
    for observable in ("t50_s", "t90_s", "t99_s", "t999_s"):
        values = [by_name[name].get(observable) for name in names]
        if any(value is None for value in values):
            result.append(dict(observable=observable, status="UNATTAINED_EVENT", values=values))
            continue
        first, second = abs(values[0]-values[1]), abs(values[1]-values[2])
        result.append(dict(observable=observable, status="EMPIRICAL_REFINEMENT_CHANGE",
                           values=values, difference_4ms_2ms=first,
                           difference_2ms_1ms=second,
                           observed_log2_change_ratio=float(np.log2(first/second)) if min(first, second) > 0. else None,
                           scope="Event interpolation and discretization differences; no assumed asymptotic order"))
    coarse = {row["time_s"]: row for row in comparisons
              if row.get("kind") == "time_4ms_2ms" and "time_s" in row}
    fine = {row["time_s"]: row for row in comparisons
            if row.get("kind") == "time_2ms_1ms" and "time_s" in row}
    for time in sorted(set(coarse) & set(fine)):
        for group, observable in (("fe_comparison", "velocity_difference_RMS_m_s"),
                                   ("thermal_comparison", "temperature_difference_RMS_K"),
                                   ("thermal_comparison", "liquid_fraction_field_difference_RMS")):
            first = (coarse[time].get(group) or {}).get(observable)
            second = (fine[time].get(group) or {}).get(observable)
            result.append(dict(time_s=time, observable=observable,
                               status="EMPIRICAL_REFINEMENT_CHANGE" if first is not None and second is not None else "UNAVAILABLE",
                               difference_4ms_2ms=first, difference_2ms_1ms=second,
                               observed_log2_change_ratio=float(np.log2(first/second))
                               if first is not None and second is not None and min(first, second) > 0. else None,
                               scope="Pairwise numerical differences on common physical quadrature"))
    return result


def _comparison_availability(cases: dict[str, Case], pairs: list[tuple[str, str, str]],
                             records: list[dict[str, Any]], missing_pairs: list[dict[str, Any]],
                             enable_fe: bool) -> dict[str, Any]:
    """Report data coverage separately from any numerical accuracy decision."""
    by_key = {(row.get("kind"), row.get("case"), row.get("reference"), row.get("time_s")): row
              for row in records if "time_s" in row}
    expected, missing_times, fe_unavailable, thermal_unavailable = [], [], [], []
    required_fe_pairs = [(kind, first, second) for kind, first, second in pairs if kind != "flow_feedback"]
    for kind, first, second in pairs:
        if first not in cases or second not in cases:
            continue
        times = sorted(set(cases[first].config.get("sample_times", [])) &
                       set(cases[second].config.get("sample_times", [])))
        if not times:
            missing_times.append(dict(kind=kind, case=first, reference=second,
                                      reason="No shared resolved sample_times requested"))
        for time in times:
            key = (kind, first, second, float(time))
            description = dict(kind=kind, case=first, reference=second, time_s=float(time))
            expected.append(key)
            row = by_key.get(key)
            if row is None:
                missing_times.append(description)
            if row is None or not row.get("thermal_comparison"):
                thermal_unavailable.append(description)
            if kind != "flow_feedback" and (row is None or row.get("status") != "SAVED_FE_COMPARISON"):
                fe_unavailable.append(dict(**description,
                    status=row.get("status") if row else "MISSING_COMMON_TIME_RECORD",
                    reason=row.get("reason") if row else None))
    fe_missing_pairs = [row for row in missing_pairs if row["kind"] != "flow_feedback"]
    fe_missing_times = [row for row in missing_times if row["kind"] != "flow_feedback"]
    fe_success = sum(row.get("status") == "SAVED_FE_COMPARISON" for row in records
                     if row.get("kind") != "flow_feedback")
    thermal_success = sum(bool(row.get("thermal_comparison")) for row in records)
    if not enable_fe:
        fe_status = "FE_COMPARISONS_DISABLED"
    elif not fe_missing_pairs and not fe_unavailable and not fe_missing_times and fe_success:
        fe_status = "ALL_REQUESTED_FE_COMPARISON_RECORDS_AVAILABLE"
    else:
        fe_status = "FE_COMPARISON_RECORDS_PARTLY_OR_WHOLLY_UNAVAILABLE"
    thermal_status = ("ALL_REQUESTED_THERMAL_COMPARISON_RECORDS_AVAILABLE"
        if not missing_pairs and not thermal_unavailable and not missing_times and thermal_success
        else "THERMAL_COMPARISON_RECORDS_PARTLY_OR_WHOLLY_UNAVAILABLE")
    integration_records = [row for row in records if row.get("independent_quadrature_check")]
    return dict(
        scope="Availability of requested registered records only; no error tolerance, convergence order or physical accuracy is certified",
        expected_common_time_records=len(expected), missing_common_time_records=missing_times,
        fe=dict(status=fe_status, requested_pair_count=len(required_fe_pairs),
                available_record_count=fe_success, unavailable_records=fe_unavailable,
                unavailable_pairs=fe_missing_pairs, missing_common_time_records=fe_missing_times),
        thermal=dict(status=thermal_status, available_record_count=thermal_success,
                     unavailable_records=thermal_unavailable, unavailable_pairs=missing_pairs),
        independent_quadrature=dict(records=len(integration_records),
            thermal_available_count=sum(bool(row["independent_quadrature_check"].get("thermal_metrics"))
                                        for row in integration_records),
            fe_available_count=sum(row["independent_quadrature_check"].get("status") ==
                                   "THERMAL_AND_FE_QUADRATURE_AVAILABLE" for row in integration_records)))


def analyze(output: Path | None = None,
            results: Path = RESULTS, selected: list[str] | None = None,
            nr: int = 48, nmu: int = 72, order: int = 4, refined_order: int = 6,
            enable_fe: bool = True, no_flow: str | None = None) -> dict[str, Any]:
    design = _registered_flow_design()
    registry_path, registry = design["registry_path"], design["registry"]
    if selected and (len(set(selected)) != len(selected) or set(selected)-set(design["case_scope"])):
        raise ValueError("Selected flow cases must be unique names in the explicitly declared registry/plan scope")
    cases, unavailable, requested_names = {}, [], []
    for entry in registry["experiments"]:
        config = BASE[entry["config"]][1]
        name = config["name"]
        if name not in design["case_scope"]:
            continue
        if selected and name not in selected:
            continue
        requested_names.append(name)
        path = results/name
        if not (path/"summary.json").exists():
            unavailable.append(dict(case=name, status="NO_COMPLETED_SUMMARY"))
            continue
        summary = _json(path/"summary.json")
        if summary.get("status") not in GOOD_STATUSES:
            unavailable.append(dict(case=name, status=summary.get("status"),
                                    exception=summary.get("exception")))
            continue
        # Configuration.json contains defaults.  Registry files may only
        # specify a subset, but every explicitly registered value must match.
        mismatch = {key: [value, summary["configuration"].get(key)]
                    for key, value in config.items() if summary["configuration"].get(key) != value}
        if mismatch:
            unavailable.append(dict(case=name, status="REGISTRY_CONFIGURATION_MISMATCH", mismatch=mismatch))
            continue
        try:
            cases[name] = Case(path, entry["role"])
        except Exception as error:
            unavailable.append(dict(case=name, status="INVALID_SAVED_TRAJECTORY", reason=f"{type(error).__name__}: {error}"))
    pairs = list(design["pairs"])
    if no_flow:
        pairs.append(("flow_feedback", no_flow, registry["reference"]))
        try:
            no_flow_case = Case(results/no_flow, "matching_no_flow")
            reference = cases[registry["reference"]]
            input_check = _pair_input_check(no_flow_case, reference, "flow_feedback")
            if (no_flow_case.summary["status"] not in GOOD_STATUSES or
                    input_check["status"] != "MATCHED_REGISTERED_INPUT_FACTOR"):
                raise ValueError("No-flow trajectory status/configuration/source differs: "+str(input_check))
            cases[no_flow] = no_flow_case
        except Exception as error:
            unavailable.append(dict(case=no_flow, status="NO_FLOW_COMPARISON_UNAVAILABLE", reason=f"{type(error).__name__}: {error}"))
    comparisons, missing_pairs, pair_checks = [], [], []
    for kind, first, second in pairs:
        if first not in cases or second not in cases:
            missing_pairs.append(dict(kind=kind, case=first, reference=second,
                                      status="PAIR_TRAJECTORY_UNAVAILABLE",
                                      missing=[name for name in (first, second) if name not in cases]))
            continue
        input_check = _pair_input_check(cases[first], cases[second], kind)
        pair_checks.append(dict(kind=kind, case=first, reference=second, **input_check))
        if input_check["status"] != "MATCHED_REGISTERED_INPUT_FACTOR":
            missing_pairs.append(dict(kind=kind, case=first, reference=second,
                                      status="PAIR_INPUT_OR_SOURCE_MISMATCH", input_check=input_check))
            continue
        try:
            comparisons.extend(compare_pair(cases[first], cases[second], kind,
                nr, nmu, order, refined_order, enable_fe and kind != "flow_feedback"))
        except Exception as error:
            missing_pairs.append(dict(kind=kind, case=first, reference=second,
                                      status="PAIR_POSTPROCESSING_UNAVAILABLE",
                                      reason=f"{type(error).__name__}: {error}"))
    metrics = [case_metrics(case) for case in cases.values()]
    baseline_name = registry["reference"]
    baseline = next((row for row in metrics if row["case"] == baseline_name), None)
    if baseline:
        for row in metrics:
            row["whole_coupled_wall_ratio_to_M0_baseline"] = row["whole_coupled_wall_seconds"]/baseline["whole_coupled_wall_seconds"]
    availability = _comparison_availability(cases, pairs, comparisons, missing_pairs, enable_fe)
    registered_missing = [name for name in requested_names if name not in cases]
    report = dict(schema_version=SCHEMA_VERSION,
                  analysis_source_sha256=_sha(Path(__file__)), registry=str(registry_path),
                  registry_sha256=_sha(registry_path),
                  analysis_plan=str(PLAN), analysis_plan_sha256=design["plan_sha256"],
                  explicit_flow_case_aliases=design["aliases"], explicit_flow_case_scope=design["case_scope"],
                  resolved_comparison_pairs=[dict(kind=kind, case=first, reference=second)
                                             for kind, first, second in design["pairs"]],
                  resolved_temporal_triplet=list(design["temporal_triplet"]),
                  status="POSTPROCESSING_AVAILABILITY_REPORTED",
                  trajectory_availability=dict(status=("ALL_REQUESTED_REGISTERED_TRAJECTORIES_AVAILABLE"
                      if not registered_missing else "REQUESTED_REGISTERED_TRAJECTORIES_UNAVAILABLE"),
                      selection="selected_registered_cases" if selected else "full_registered_design",
                      requested_count=len(requested_names), available_count=len(requested_names)-len(registered_missing),
                      unavailable_cases=registered_missing,
                      scope="Completed trajectory availability; this status does not certify FE reconstruction or accuracy"),
                  comparison_availability=availability, pair_input_checks=pair_checks,
                  no_PDE_solves=True, no_mesh_regeneration=True,
                  definitions=DIMENSIONLESS_DEFINITIONS,
                  limitations=["Differences compare registered numerical solutions; no exact physical flow solution is asserted.",
                               "Common quadrature approximates norms on the fixed ideal sphere and must be inside both actual curved meshes.",
                               "Stored original FE residual/divergence/normal and flux-projection diagnostics remain distinct.",
                               "Original dimensionless values are retained; fixed-Tm reference values use separate fields.",
                               "FE reconstruction failure leaves the FE comparison unavailable; midpoint samples are auxiliary only."],
                  cases=metrics, unavailable_cases=unavailable,
                  comparisons=comparisons, unavailable_pairs=missing_pairs,
                  empirical_temporal_refinement=_empirical_temporal_changes(metrics, comparisons,
                                                                             design["temporal_triplet"]),
                  input_provenance=[dict(case=case.name, source_sha256=case.summary.get("source_sha256"),
                      current_source_verification=case.source_verification,
                      summary_sha256=_sha(case.path/"summary.json"), history_sha256=_sha(case.path/("history.csv" if (case.path/"history.csv").exists() else "history.jsonl")),
                      stored_mesh_sha256=_sha(case.path/"flow_mesh_data.npz")
                      if (case.path/"flow_mesh_data.npz").exists() else None) for case in cases.values()])
    output = output or results/"flow_analysis"
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output/"flow_analysis.json", report)
    _write_csv(output/"case_metrics.csv", metrics)
    _write_csv(output/"phase_diagnostics.csv", [dict(case=row["case"], role=row["role"], **phase)
        for row in metrics for phase in row["phase_diagnostics"]])
    _write_csv(output/"fixed_time_comparisons.csv", _comparison_csv(comparisons))
    _write_csv(output/"empirical_temporal_refinement.csv", report["empirical_temporal_refinement"])
    _write_csv(output/"original_flow_history.csv", [row for case in cases.values() for row in _flatten_history(case)])
    text = ["# Stored-state S5 flow analysis", "",
            "No trajectory was rerun. Curved FE geometry and actual P2/P1 coefficient vectors are read from stored files.",
            "Mesh reconstruction requires matching geometric and function-node cell fingerprints and a bijective physical-node map.",
            "Velocity values are cross-checked between DOLFINx Function.eval and direct Basix evaluation; gradients use the curved-map Jacobian.",
            "Shared positive physical Gauss points give volume-weighted velocity, pressure and original FE-divergence comparisons.",
            "These are numerical-solution differences, with an independent higher-order integration sensitivity check.",
            "Original NS residual, FE divergence, boundary normal velocity, and flux-projection correction are reported separately.",
            "Original absolute RMS divergence, normal velocity and FE speed maxima accompany the retained relative maxima.",
            "The relative-divergence peak retains its actual time, liquid fraction and absolute diagnostic context; fixed phase bins give counts and descriptive maxima in phase_diagnostics.csv.",
            "Whole coupled timings are taken unchanged from each completed trajectory, including all momentum/thermal/coupling/setup work.",
            "", "## Reference definitions", ""]
    text.extend(f"- {key}: {value}" for key, value in DIMENSIONLESS_DEFINITIONS.items())
    text.extend(["", "## Availability", "",
                 "Availability labels describe stored records, not accuracy or convergence acceptance.",
                 f"Trajectory availability: {report['trajectory_availability']['status']}.",
                 f"FE comparison availability: {availability['fe']['status']}.",
                 f"Thermal comparison availability: {availability['thermal']['status']}.",
                 f"Completed valid cases: {len(cases)}.",
                 f"Unavailable registered cases: {len(unavailable)}.",
                 f"Unavailable pairs: {len(missing_pairs)}.",
                 f"Fixed-time records: {len(comparisons)}.", ""])
    (output/"README.md").write_text("\n".join(text), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--case", action="append", dest="selected")
    parser.add_argument("--nr", type=int, default=48)
    parser.add_argument("--nmu", type=int, default=72)
    parser.add_argument("--order", type=int, default=4)
    parser.add_argument("--refined-order", type=int, default=6)
    parser.add_argument("--no-fe", action="store_true")
    parser.add_argument("--no-flow", help="Explicit completed matching no-flow case name; no new solves")
    arguments = parser.parse_args()
    report = analyze(arguments.output, arguments.results,
        arguments.selected, arguments.nr, arguments.nmu, arguments.order,
        arguments.refined_order, not arguments.no_fe, arguments.no_flow)
    print(json.dumps(dict(status=report["status"], cases=len(report["cases"]),
        trajectory_availability=report["trajectory_availability"]["status"],
        fe_comparison_availability=report["comparison_availability"]["fe"]["status"],
        fixed_time_comparisons=len(report["comparisons"]),
        unavailable_cases=len(report["unavailable_cases"])), allow_nan=False))
    sys.exit(0)
