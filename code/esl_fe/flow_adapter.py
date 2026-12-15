"""Conservative transfer of the validated P2/P1 flow to the Qp heat space.

All geometry is physical SI geometry and all integrals omit the common 2*pi
azimuthal factor. The original flow solver returns face *volume* fluxes in
m^3/s, positive toward increasing r or mu=cos(theta). A corner streamfunction
psi [m^3/s] satisfies flux_r=diff_mu(psi), flux_mu=-diff_r(psi).

Within a heat element psi is bilinear in (s=r^2, mu), rather than (r, mu).
Consequently Fr=d_mu(psi) [m^3/s] and Fmu=-d_r(psi) [m^2/s] obey
d_r(Fr)+d_mu(Fmu)=0 pointwise, and Fr=O(r^2) at the center. These are weighted
transport components: Fr=r^2*u_r and Fmu=-r*sin(theta)*u_theta. The conservative
heat residual is -integral H*(Fr*v_r+Fmu*v_mu) dr dmu, with H [J/m^3]; there is
NO additional r^2 factor. This reconstruction preserves face integrals to
roundoff, while adding no claim about the original FE velocity divergence.

Importing this module does not import DOLFINx. A real FlowSolver is constructed
lazily by FlowAdapter unless one from the same mesh is explicitly supplied.
"""

from __future__ import annotations

from time import perf_counter
import numpy as np

from .materials import ZirconiumMaterial


def _maximum_absolute(values):
    return float(np.max(np.abs(values)))


def _momentum_coefficients(coefficients):
    coefficients = np.asarray(coefficients, dtype=float)
    if (coefficients.shape != (3,) or not np.all(np.isfinite(coefficients))
            or coefficients[0] <= 0.):
        raise ValueError('Three finite momentum coefficients with positive a0 required.')
    normalized = coefficients/np.max(np.abs(coefficients))
    if abs(float(np.sum(normalized))) > 64.*np.finfo(float).eps*np.sum(np.abs(normalized)):
        raise ValueError('Momentum coefficients must sum to zero.')
    effective_dt = 1./coefficients[0]
    if not np.isfinite(effective_dt) or effective_dt <= 0.:
        raise ValueError('Momentum coefficient a0 must define a finite positive time step.')
    return coefficients, effective_dt


def _velocity_history_values(flow):
    if flow is None:
        return None
    if isinstance(flow, dict):
        flow = flow['flow'] if 'flow' in flow else flow
        try:
            values = flow['state']['velocity_dofs']
        except (KeyError, TypeError) as error:
            raise ValueError('Momentum history requires a saved velocity_dofs state.') from error
    else:
        values = flow
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError('Momentum history velocity must be a finite nonempty DOF vector.')
    return values


def momentum_history(old_flow, older_flow, coefficients):
    """Build immutable history for BE/BDF2 reuse of the original flow solver.

    For the requested derivative a0*u_new+a1*u_n+a2*u_nm1 [m/s^2], supply
    dt_eff=1/a0 [s] and the returned state as ``u_prev`` to FlowSolver.solve.
    Its mass term (u_new-u_eff)/dt_eff is then precisely the same derivative,
    with u_eff=(-a1*u_n-a2*u_nm1)/a0 [m/s]. The coefficients have units 1/s
    and must sum to zero to preserve a steady velocity. No physical time is
    advanced here and no thermal or momentum state is mutated.

    Accept original or adapter results (or explicit velocity DOF arrays). A
    missing history is exactly zero. If both are missing, return None so the
    original solver initializes its own correctly sized zero state. Otherwise
    the returned dictionary owns a new vector even for BE's identity history.

    The original solver uses this effective history as an initial Picard
    convector ONLY. It updates that convector to the new velocity at each
    iteration; the converged nonlinear convection is evaluated at u_new, while
    the mass right hand side retains u_eff throughout the solve.
    """
    (a0, a1, a2), _ = _momentum_coefficients(coefficients)
    old = _velocity_history_values(old_flow)
    older = _velocity_history_values(older_flow)
    if old is None and older is None:
        return None
    if old is None:
        old = np.zeros_like(older)
    if older is None:
        older = np.zeros_like(old)
    if old.shape != older.shape:
        raise ValueError('Momentum histories must use the same velocity DOF layout.')
    effective = (-a1/a0)*old+(-a2/a0)*older
    if not np.all(np.isfinite(effective)):
        raise ValueError('Nonfinite effective momentum history.')
    return {'state': {'velocity_dofs': effective}}


def reconstruct_fluxes(grid, flux_r, flux_mu, *, relative_tolerance=5e-9):
    """Return heat quadrature transport from closed, solenoidal face fluxes.

    The face arrays must use precisely ``grid.r_edges`` and ``grid.mu_edges``.
    ``flux_r`` has shape (Nr+1,Nmu), and ``flux_mu`` has shape (Nr,Nmu+1).
    Solenoidal/closed input is checked before reconstruction; an inconsistent
    flow field is rejected instead of silently repaired. The cumulative path
    can leave floating point residuals on a boundary. Setting the four boundary
    psi traces exactly to zero removes only that roundoff, and its effect is
    reported against both original face arrays. Neither input array is mutated.

    The returned ``advection`` is exactly the (Fr,Fmu) tuple expected by
    ThermalSolver.residual. Its arrays have the shape/order of grid.rq.
    """
    nr, nmu = grid.nr_elements, grid.nmu_elements
    qr, qm = np.asarray(flux_r, dtype=float), np.asarray(flux_mu, dtype=float)
    if qr.shape != (nr+1, nmu) or qm.shape != (nr, nmu+1):
        raise ValueError('Face flux arrays must use the thermal element edges.')
    if not (np.all(np.isfinite(qr)) and np.all(np.isfinite(qm))):
        raise ValueError('Nonfinite volume flux.')
    if not np.isfinite(relative_tolerance) or relative_tolerance <= 0:
        raise ValueError('Positive finite flux consistency tolerance required.')
    scale = max(_maximum_absolute(qr), _maximum_absolute(qm), np.finfo(float).tiny)
    tolerance = relative_tolerance*scale
    boundary = max(_maximum_absolute(qr[[0, -1], :]),
                   _maximum_absolute(qm[:, [0, -1]]))
    imbalance = np.diff(qr, axis=0)+np.diff(qm, axis=1)
    if boundary > tolerance or _maximum_absolute(imbalance) > tolerance:
        raise ValueError('Flow faces are not closed and divergence free within tolerance.')
    psi = np.zeros((nr+1, nmu+1))
    psi[:, 1:] = np.cumsum(qr, axis=1)
    path_error = _maximum_absolute(-np.diff(psi, axis=0)-qm)
    if path_error > tolerance:
        raise ValueError('Flow face fluxes have inconsistent streamfunction paths.')
    boundary_psi = max(_maximum_absolute(psi[[0, -1], :]),
                       _maximum_absolute(psi[:, [0, -1]]))
    if boundary_psi > tolerance:
        raise ValueError('Flow streamfunction has an incompatible boundary trace.')
    psi[[0, -1], :] = 0.
    psi[:, [0, -1]] = 0.
    reconstructed_r = np.diff(psi, axis=1)
    reconstructed_mu = -np.diff(psi, axis=0)
    face_error = max(_maximum_absolute(reconstructed_r-qr),
                     _maximum_absolute(reconstructed_mu-qm))
    if face_error > tolerance:
        raise ValueError('Streamfunction reconstruction changes a face flux beyond tolerance.')

    er, em = grid.element_r, grid.element_mu
    rlo, rhi = grid.r_edges[er], grid.r_edges[er+1]
    mlo, mhi = grid.mu_edges[em], grid.mu_edges[em+1]
    ds, dm = rhi*rhi-rlo*rlo, mhi-mlo
    t = (grid.rq**2-rlo[:, None]**2)/ds[:, None]
    z = (grid.muq-mlo[:, None])/dm[:, None]
    p00, p01 = psi[er, em], psi[er, em+1]
    p10, p11 = psi[er+1, em], psi[er+1, em+1]
    lower_r = (p01-p00)/dm
    upper_r = (p11-p10)/dm
    Fr = (1.-t)*lower_r[:, None]+t*upper_r[:, None]
    radial_difference = ((1.-z)*(p10-p00)[:, None]+
                         z*(p11-p01)[:, None])
    Fmu = -2.*grid.rq*radial_difference/ds[:, None]
    # Both mixed derivatives share this one coefficient, hence the analytic
    # divergence cancels identically, including every nonuniform radial cell.
    mixed = (p11-p10-p01+p00)/(ds*dm)
    dr_Fr = 2.*grid.rq*mixed[:, None]
    dmu_Fmu = -2.*grid.rq*mixed[:, None]
    volume = np.diff(grid.r_edges**3)[:, None]/3.*np.diff(grid.mu_edges)[None, :]
    diagnostics = {
        'face_flux_scale_m3_s_without_2pi': scale,
        'input_boundary_flux_max_m3_s_without_2pi': boundary,
        'input_cell_flux_imbalance_max_m3_s_without_2pi': _maximum_absolute(imbalance),
        'input_fv_divergence_max_per_s': _maximum_absolute(imbalance/volume),
        'streamfunction_path_mismatch_max_m3_s_without_2pi': path_error,
        'roundoff_boundary_psi_closure_max_m3_s_without_2pi': boundary_psi,
        'face_flux_reconstruction_max_m3_s_without_2pi': face_error,
        'face_flux_reconstruction_relative_max': face_error/scale,
        'analytic_reconstructed_divergence_max_m2_s': _maximum_absolute(dr_Fr+dmu_Fmu),
        'reconstruction': 'piecewise bilinear psi in (r^2,mu); closed boundary psi=0',
        'flux_r_units': 'm^3/s, factor 2*pi omitted',
        'flux_mu_units': 'm^3/s, factor 2*pi omitted',
        'Fr_units': 'm^3/s', 'Fmu_units': 'm^2/s',
        'heat_form': '-integral H*(Fr*v_r+Fmu*v_mu) dr dmu; no extra r^2',
    }
    return {'advection': (Fr, Fmu), 'streamfunction': psi,
            'reconstructed_flux_r': reconstructed_r,
            'reconstructed_flux_mu': reconstructed_mu, 'diagnostics': diagnostics}


class FlowAdapter:
    """Frozen-field flow solve with explicit, immutable previous-time state.

    ``solve(x,dt,u_prev)`` never advances an internal previous-time state. During
    heat/flow Picard iterations, always pass the SAME accepted old flow as
    ``u_prev``. Either the original FlowSolver result or this adapter's result
    can be passed. The original result is retained under ``result['flow']``;
    its FE divergence, nonlinear residual and FV projection diagnostics remain
    independent of the reconstruction diagnostics.
    """

    def __init__(self, grid, material=None, *, flow_solver=None, **flow_options):
        if min(grid.nr_elements, grid.nmu_elements) < 2:
            raise ValueError('Flow coupling requires at least two elements per direction.')
        if material is None:
            material = (getattr(flow_solver, 'material', None) if flow_solver is not None
                        else ZirconiumMaterial())
        if getattr(material, 'phase_regularization', None) != 'quintic_C2':
            raise ValueError('Flow coupling requires the v2 quintic phase material.')
        self.grid, self.material = grid, material
        if flow_solver is None:
            from ..esl.flow import FlowSolver
            reserved = {'nr', 'nmu', 'radius', 'material', 'radial_edges', 'mu_edges'}
            if reserved.intersection(flow_options):
                raise ValueError('Flow geometry and material are fixed by the heat space.')
            flow_options.setdefault('rho0', material.rho)
            flow_solver = FlowSolver(grid.nr_elements, grid.nmu_elements, grid.radius,
                material=material, radial_edges=grid.r_edges.copy(),
                mu_edges=grid.mu_edges.copy(), **flow_options)
        elif flow_options:
            raise ValueError('Flow options cannot accompany an existing solver.')
        if (flow_solver.material is not material or flow_solver.nr != grid.nr_elements
                or flow_solver.nmu != grid.nmu_elements or flow_solver.radius != grid.radius
                or not np.array_equal(flow_solver.rf, grid.r_edges)
                or not np.array_equal(flow_solver.muf, grid.mu_edges)):
            raise ValueError('Flow solver must use the same material and thermal element edges.')
        self.flow_solver = flow_solver
        self.r_mid = .5*(grid.r_edges[:-1]+grid.r_edges[1:])
        self.mu_mid = .5*(grid.mu_edges[:-1]+grid.mu_edges[1:])

    def solve(self, x, dt=None, u_prev=None, *, body_force=None):
        """Solve actual flow from FE midpoint/trace temperatures, without clipping."""
        tick = perf_counter()
        x = np.asarray(x, dtype=float)
        if x.shape != (self.grid.ndof,) or not np.all(np.isfinite(x)):
            raise ValueError('A finite reduced heat FE vector is required.')
        self.material.check_temperature(self.grid.full(x))
        T_cell = np.asarray(self.grid.sample(x, self.r_mid, self.mu_mid))
        Ts = np.asarray(self.grid.sample(x, [self.grid.radius], self.mu_mid)).ravel()
        self.material.check_temperature(T_cell)
        self.material.check_temperature(Ts)
        phase = np.asarray(self.material.liquid_fraction(T_cell))
        sampling_seconds = perf_counter()-tick
        previous = u_prev['flow'] if isinstance(u_prev, dict) and 'flow' in u_prev else u_prev
        flow = self.flow_solver.solve(T_cell, Ts, phase, dt=dt, u_prev=previous,
                                      body_force=body_force)
        tick = perf_counter()
        reconstruction = reconstruct_fluxes(self.grid, flow['flux_r'], flow['flux_mu'])
        reconstruction['diagnostics'].update({
            'temperature_sampling_seconds': sampling_seconds,
            'streamfunction_transfer_seconds': perf_counter()-tick,
            'temperature_sampling': 'thermal FE at FV midpoints; direct FE surface trace at R',
            'phase_regularization': self.material.phase_regularization,
        })
        return {**reconstruction, 'flow': flow,
                'T_cell': T_cell, 'T_surface': Ts, 'liquid_fraction_cell': phase}

    def solve_time_discrete(self, x, coefficients, old_flow=None, older_flow=None,
                            *, body_force=None):
        """Use the heat BE/BDF2 coefficients for the momentum derivative too.

        This requires an inertial flow solver. The effective dt is an algebraic
        mass coefficient, rather than a changed physical step. Across coupled
        Picard calls, old_flow/older_flow remain the same accepted histories.
        """
        if not getattr(self.flow_solver, 'inertia', False):
            raise ValueError('Momentum time discretization requires inertia=True.')
        (a0, a1, a2), effective_dt = _momentum_coefficients(coefficients)
        history = momentum_history(old_flow, older_flow, (a0, a1, a2))
        result = self.solve(x, dt=effective_dt, u_prev=history, body_force=body_force)
        result['momentum_time_discretization'] = {
            'coefficients_per_s': [float(a0), float(a1), float(a2)],
            'a0_per_s': float(a0), 'effective_dt_s': float(effective_dt),
            'history_weights': [float(-a1/a0), float(-a2/a0)],
            'old_history_missing_means_zero': old_flow is None,
            'older_history_missing_means_zero': older_flow is None,
            'form': 'a0*u_new+a1*u_n+a2*u_nm1 via original BE mass form',
            'convection': 'new-time Picard-converged velocity; history is initial guess only',
        }
        return result


__all__ = ['FlowAdapter', 'reconstruct_fluxes', 'momentum_history']
