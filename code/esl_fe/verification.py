"""Bounded v2 verification: production FE algebra and manufactured solutions.

Run: python -m code.esl_fe.verification --output results/cmwa_v2/verification
All material laws used here are explicitly synthetic. No physical Zr trajectory,
AMG timing claim, or sharp-interface convergence claim is generated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from numpy.polynomial.legendre import leggauss
from scipy import linalg
from scipy.sparse.linalg import spsolve

from .geometry import TensorSphere
from .materials import ConstantMaterial
from .preconditioners import RadialGFD
from .thermal import SolverOptions, ThermalSolver, pcg, time_coefficients


OPTIONS = SolverOptions(linear_rtol=1e-11, nonlinear_tolerance_K=2e-11,
                        nonlinear_maxiter=60)


def _relative(a, b):
    return float(np.linalg.norm(np.asarray(a)-np.asarray(b))/max(np.linalg.norm(b), 1e-300))


def _nodal(g, fn):
    return g.reduce_nodal(fn(g.r[:, None], g.mu[None, :]))


def _mass_stiffness(g, capacity, conductivity, beta, alpha):
    local = g.weighted_gram(g.B, g.Wv*capacity*alpha)
    local += g.weighted_gram(g.Dr, g.Wr*conductivity)
    local += g.weighted_gram(g.Dmu, g.Wmu*conductivity)
    surface = g.weighted_gram(g.surface_B, g.surface_weights*beta)
    return g.assemble_matrix(local, surface)


def algebra_checks():
    records = []
    for p in (1, 2, 3):
        g = TensorSphere(3, 4, p=p, radius=.7, radial_grading=1.2)
        field_records = []
        fields = [('constant', lambda r, m: 2+0*r+0*m,
                   lambda r, m: 0*r+0*m, lambda r, m: 0*r+0*m),
                  ('r_mu', lambda r, m: 2+r*m,
                   lambda r, m: 0*r+m, lambda r, m: r+0*m)]
        if p >= 2:
            fields.append(('r2_P2', lambda r, m: 2+r*r*(3*m*m-1)/2,
                           lambda r, m: r*(3*m*m-1), lambda r, m: 3*r*r*m))
        for name, fn, fr, fm in fields:
            x = _nodal(g, fn)
            t, tr, tm = g.evaluate(x, gradients=True)
            field_records.append(dict(field=name,
                value_absolute_max=float(np.max(np.abs(t-fn(g.rq, g.muq)))),
                radial_gradient_absolute_max=float(np.max(np.abs(tr-fr(g.rq, g.muq)))),
                angular_gradient_absolute_max=float(np.max(np.abs(tm-fm(g.rq, g.muq)))),
                center_absolute_error=float(abs(x[0]-fn(0., 0.))),
                axis_nodal_absolute_max=float(np.max(np.abs(g.full(x)[:, [0, -1]]
                    -fn(g.r[:, None], np.array([-1., 1.])[None, :]))))))
        c = 2+5*np.exp(-20*(g.rq/g.radius-.55)**2-4*(g.muq-.2)**2)
        k = 1+.3*g.rq/g.radius+.15*g.muq
        beta = .2+.1*g.surface_mu
        alpha = 3.5
        a = _mass_stiffness(g, c, k, beta, alpha)
        rng = np.random.default_rng(20261023+p)
        b = rng.normal(size=g.ndof)
        direct = spsolve(a, b)
        methods = []
        references = {}
        for name, global_mean, h2 in [('M0', False, False), ('M1', True, False), ('H2', False, True)]:
            fd = RadialGFD(g, global_coefficients=global_mean, two_direction=h2)
            fd.update(g.quad_tensor(c), g.quad_tensor(k), beta.ravel(), alpha)
            pmat = fd.explicit_reference()
            pb = spsolve(pmat, b)
            inv_error = _relative(fd.apply(b), pb)
            center_b = np.zeros(g.ndof)
            center_b[0] = 1
            center_error = _relative(fd.apply(center_b), spsolve(pmat, center_b))
            cb = g.quad_tensor(c)/fd.c0[:, None]
            kb = g.quad_tensor(k)/fd.k0[:, None]
            ratios = np.r_[cb.ravel(), kb.ravel(), beta.ravel()/fd.beta0]
            eigs = linalg.eigh(a.toarray(), pmat.toarray(), eigvals_only=True)
            x, iterations, actual, _ = pcg(a, b, fd.apply, rtol=1e-10, maxiter=500)
            outside = []
            for mat in (fd.Ar, fd.Br):
                dense = mat.toarray()
                ii, jj = np.indices(dense.shape)
                outside.append(float(np.max(np.abs(dense[np.abs(ii-jj)>p]), initial=0)))
            methods.append(dict(method=name, radial_backend=fd.radial_backend,
                native_library=fd.native_library,
                native_library_sha256=(hashlib.sha256(Path(fd.native_library).read_bytes()).hexdigest()
                                       if fd.native_library is not None else None),
                angular_mass_orthogonality=float(np.linalg.norm(fd.Q.T@fd.Mmu@fd.Q-np.eye(fd.nmu))),
                constant_mode_error=float(np.max(np.abs(fd.Q[:, 0]-1/np.sqrt(2)))),
                inverse_action_relative_error=inv_error,
                center_load_inverse_relative_error=center_error,
                reference_smallest_eigenvalue=float(linalg.eigvalsh(pmat.toarray())[0]),
                coefficient_ratio_lower=float(ratios.min()), coefficient_ratio_upper=float(ratios.max()),
                actual_eigenvalue_lower=float(eigs[0]), actual_eigenvalue_upper=float(eigs[-1]),
                spectral_bound_holds=bool(eigs[0]>=ratios.min()-1e-11 and eigs[-1]<=ratios.max()+1e-11),
                radial_half_bandwidth=p, outside_band_absolute_max=max(outside),
                pcg_iterations=iterations, pcg_true_relative_residual=actual,
                pcg_solution_relative_error=_relative(x, direct)))
            references[name] = fd.apply(b)
        rq_tensor = g.quad_tensor(g.rq)
        mu_tensor = g.quad_tensor(g.muq)
        record = dict(p=p, nr_elements=3, nmu_elements=4, dofs=g.ndof,
            physical_volume_absolute_error=float(abs(2*np.pi*g.volume-4*np.pi*g.radius**3/3)),
            center_is_zero_radius=bool(g.r[0]==0), center_unique_index=bool(np.all(g.index[0]==0)),
            tensor_roundtrip_absolute_max=float(np.max(np.abs(g.tensor_to_elements(rq_tensor)-g.rq))),
            radial_quad_layout_absolute_max=float(np.max(np.abs(rq_tensor-g.r_space.points[:, None]))),
            angular_quad_layout_absolute_max=float(np.max(np.abs(mu_tensor-g.mu_space.points[None, :]))),
            matrix_symmetry_relative_error=float(np.linalg.norm((a-a.T).data)/np.linalg.norm(a.data)),
            M0_H2_action_relative_error=_relative(references['M0'], references['H2']),
            exact_fields=field_records, methods=methods)
        assert record['physical_volume_absolute_error'] < 1e-12
        assert record['M0_H2_action_relative_error'] < 1e-10
        for field in field_records:
            assert max(field[z] for z in field if z.endswith('max') or z.endswith('error')) < 1e-11
        for method in methods:
            assert method['inverse_action_relative_error'] < 1e-10
            assert method['center_load_inverse_relative_error'] < 1e-10
            assert method['spectral_bound_holds']
            assert method['reference_smallest_eigenvalue'] > 0
            assert method['pcg_true_relative_residual'] <= 1e-10
        records.append(record)
    return records


def smooth_field(r, mu, time, radius=1.):
    """Cartesian smooth nonpolynomial field and analytic sphere derivatives."""
    a, eta, b, tau = .8, .3, .6, .8
    ez = np.exp(a*r*mu/radius)
    er = np.exp(-b*(r/radius)**2)
    decay = .4*np.exp(-time/tau)
    f = ez+eta*er
    tr = decay*(a*mu/radius*ez-2*eta*b*r/radius**2*er)
    tm = decay*a*r/radius*ez
    lap = decay*(a*a/radius**2*ez+eta*er*(-6*b/radius**2+4*b*b*r*r/radius**4))
    return 2+decay*f, tr, tm, lap


def _independent_quadrature(edges, nq):
    q, w = leggauss(nq)
    length = np.diff(edges)
    return ((edges[:-1, None]+.5*length[:, None]*(q+1)).ravel(),
            (.5*length[:, None]*w).ravel())


def smooth_errors(g, x, time):
    # Separate rule, with substantially more points than assembly.
    nq = 2*g.p+6
    r, wr = _independent_quadrature(g.r_edges, nq)
    mu, wm = _independent_quadrature(g.mu_edges, nq)
    t, tr, tm, _ = smooth_field(r[:, None], mu[None, :], time, g.radius)
    error = g.sample(x, r, mu)-t
    er = g.sample(x, r, mu, derivative='r')-tr
    em = g.sample(x, r, mu, derivative='mu')-tm
    w = wr[:, None]*wm[None, :]
    l2 = np.sqrt(2*np.pi*np.sum(w*r[:, None]**2*error**2))
    h1 = np.sqrt(2*np.pi*np.sum(w*(r[:, None]**2*er**2+(1-mu[None, :]**2)*em**2)))
    rs = np.linspace(0, g.radius, 4*g.p*g.nr_elements+1)
    ms = np.linspace(-1, 1, 4*g.p*g.nmu_elements+1)
    dense = g.sample(x, rs, ms)-smooth_field(rs[:, None], ms[None, :], time, g.radius)[0]
    surface = g.sample(x, np.array([g.radius]), ms)-smooth_field(g.radius, ms[None, :], time, g.radius)[0]
    return dict(L2_physical=float(l2), H1_seminorm_physical=float(h1),
                maximum_sampled_K=float(max(np.max(np.abs(error)), np.max(np.abs(dense)))),
                center_error_K=float(abs(x[0]-smooth_field(0., 0., time, g.radius)[0])),
                surface_maximum_sampled_K=float(np.max(np.abs(surface))),
                center_neighborhood_maximum_K=float(np.max(np.abs(dense[rs<=g.radius/8]))),
                error_quadrature_per_element_direction=nq,
                maximum_sample_grid_shape=list(dense.shape))


def spatial_mms():
    records = []
    material = ConstantMaterial(cp=3., rho=2., k=.7, L=0.)
    dt, nsteps = .1, 3
    for p in (1, 2, 3):
        previous_errors = None
        for nr, nmu in ((4, 6), (8, 12), (16, 24)):
            tick = perf_counter()
            g = TensorSphere(nr, nmu, p=p, radius=1.)
            solver = ThermalSolver(g, material, method='M3', options=OPTIONS)
            x = _nodal(g, lambda r, mu: smooth_field(r, mu, 0.)[0])
            hn, hnm1 = solver.enthalpy_quadrature(x), None
            residuals = []
            for step in range(1, nsteps+1):
                time = step*dt
                coefficients = time_coefficients(dt, first=step==1)
                current = smooth_field(g.rq, g.muq, time)
                old = smooth_field(g.rq, g.muq, time-dt)[0]
                older = smooth_field(g.rq, g.muq, time-2*dt)[0]
                # Discrete-in-time exact source isolates spatial approximation.
                derivative = coefficients[0]*(current[0]-old)+coefficients[2]*(older-old)
                source = material.rho*material._cp*derivative-material._k*current[3]
                surface_t, surface_r, _, _ = smooth_field(g.radius, g.surface_mu, time)
                q = solver.loss(surface_t)+material._k*surface_r
                x, hnew, diagnostics = solver.step(x, hn, hnm1, dt, q, source=source)
                hnm1, hn = hn, hnew
                residuals.append(diagnostics['residual_temperature_K'])
            errors = smooth_errors(g, x, nsteps*dt)
            row = dict(p=p, nr_elements=nr, nmu_elements=nmu, dofs=g.ndof,
                assembly_quadrature=g.quadrature, time_step=dt, time_steps=nsteps,
                temporal_source='Exact BE startup and BDF2 difference of continuous manufactured T',
                maximum_nonlinear_residual_K=max(residuals), elapsed_seconds=perf_counter()-tick,
                **errors)
            for metric in ('L2_physical', 'H1_seminorm_physical', 'maximum_sampled_K'):
                row['order_'+metric] = (float(np.log2(previous_errors[metric]/errors[metric]))
                                        if previous_errors is not None else None)
            previous_errors = errors
            records.append(row)
            print('Spatial Q%d %dx%d: L2 %.4g H1 %.4g max %.4g' %
                  (p, nr, nmu, row['L2_physical'], row['H1_seminorm_physical'], row['maximum_sampled_K']), flush=True)
    # The finest pair must show the nominal smooth orders to a modest margin.
    for p in (1, 2, 3):
        fine = [x for x in records if x['p']==p][-1]
        assert fine['order_L2_physical'] > p+.65
        assert fine['order_H1_seminorm_physical'] > p-.2
    return records


def _crossing(times, values, target, falling=False):
    for i in range(1, len(values)):
        crossed = values[i]<=target<=values[i-1] if falling else values[i-1]<=target<=values[i]
        if crossed:
            return float(times[i-1]+(target-values[i-1])/(values[i]-values[i-1])*(times[i]-times[i-1]))
    return None


def temporal_mms():
    material = ConstantMaterial(cp=3., rho=2., k=.7, Tm=2.4, L=2., delta_T=.6)
    tau = .2/np.log(1.5)
    exact_t = lambda t: 2+.6*np.exp(-t/tau)
    exact_dt = lambda t: -.6/tau*np.exp(-t/tau)
    rows, traces = [], []
    for dt in (.04, .02, .01):
        g = TensorSphere(2, 3, p=2, radius=1.)
        solver = ThermalSolver(g, material, method='M3', options=OPTIONS)
        x = np.full(g.ndof, exact_t(0.))
        hn, hnm1 = solver.enthalpy_quadrature(x), None
        times, temperatures, enthalpies, fractions = [0.], [exact_t(0.)], [float(material.H(exact_t(0.)))], [float(material.liquid_fraction(exact_t(0.)))],
        max_uniformity = 0.
        for step in range(1, round(.6/dt)+1):
            time = step*dt
            source = np.full_like(g.rq, material.dH(exact_t(time))*exact_dt(time))
            x, hnew, _ = solver.step(x, hn, hnm1, dt, np.zeros_like(g.surface_mu), source=source)
            hnm1, hn = hn, hnew
            temperatures.append(float(np.sum(g.moment_load*x)/g.volume))
            enthalpies.append(float(np.sum(g.Wv*hn)/g.volume))
            fractions.append(float(np.sum(g.Wv*material.liquid_fraction(g.evaluate(x)))/g.volume))
            times.append(time)
            max_uniformity = max(max_uniformity, float(np.ptp(x)))
        t50 = _crossing(times, fractions, .5, falling=True)
        row = dict(time_step=dt, steps=len(times)-1, final_time=times[-1],
            exact_temperature=float(exact_t(.6)), computed_temperature=temperatures[-1],
            temperature_error_K=abs(temperatures[-1]-exact_t(.6)),
            volumetric_enthalpy_error=abs(enthalpies[-1]-material.H(exact_t(.6))),
            t50_exact=.2, t50_computed=t50, t50_error_seconds=abs(t50-.2),
            spatial_uniformity_maximum_K=max_uniformity,
            continuous_source=True, BE_startup=True, fixed_regularization=.6,
            liquid_fraction_definition='Cooling crossing of volume liquid fraction 0.5; linear interpolation')
        for metric in ('temperature_error_K', 'volumetric_enthalpy_error', 't50_error_seconds'):
            row['order_'+metric] = float(np.log2(rows[-1][metric]/row[metric])) if rows else None
        rows.append(row)
        traces.append(dict(dt=dt, time=times, temperature=temperatures,
                           volumetric_enthalpy=enthalpies, liquid_fraction=fractions))
        print('Time dt=%.4g: T error %.4g H error %.4g t50 error %.4g' %
              (dt, row['temperature_error_K'], row['volumetric_enthalpy_error'], row['t50_error_seconds']), flush=True)
    assert rows[-1]['order_temperature_error_K'] > 1.7
    assert rows[-1]['order_volumetric_enthalpy_error'] > 1.7
    assert rows[-1]['spatial_uniformity_maximum_K'] < 1e-9
    return rows, traces


def energy_checks():
    records, traces = [], []
    for name in ('adiabatic_latent', 'boundary_power_radiation_latent'):
        g = TensorSphere(4, 6, p=2, radius=1.)
        material = ConstantMaterial(cp=2., rho=3., k=2., Tm=300., L=8.,
                                    delta_T=20., reference_temperature=280.,
                                    emissivity=.25 if name.startswith('boundary') else 0.)
        solver = ThermalSolver(g, material, method='M3', options=OPTIONS,
                               environment_temperature=295.,
                               gas_transfer=.2 if name.startswith('boundary') else 0.)
        x = _nodal(g, lambda r, mu: 300+.3*r*mu+.1*r*r)
        hn, hnm1 = solver.enthalpy_quadrature(x), None
        energy = float(2*np.pi*np.sum(g.Wv*hn))
        energies, predicted, times = [energy], [energy], [0.]
        balance_w, residual_w, identity_error = [], [], []
        powers = []
        dt = .02
        q = (g.laser_flux(power=30., split=.8, waist_ratio=.9)
             if name.startswith('boundary') else np.zeros_like(g.surface_mu))
        for step in range(1, 7):
            x, hnew, diagnostics = solver.step(x, hn, hnm1, dt, q)
            state = solver.last_state
            net = state['absorbed_power_W']-state['loss_power_W']
            anew, aold, aolder = time_coefficients(dt, first=step==1)
            enew = state['energy_J']
            derivative = anew*(enew-energies[-1])
            if step>1:
                derivative += aolder*(energies[-2]-energies[-1])
            predicted_new = ((predicted[-1]+dt*net) if step==1
                              else (4*predicted[-1]-predicted[-2]+2*dt*net)/3)
            balance_w.append(derivative-net)
            residual_w.append(diagnostics['residual_global_W'])
            identity_error.append(balance_w[-1]-residual_w[-1])
            energies.append(enew)
            predicted.append(predicted_new)
            times.append(step*dt)
            powers.append(net)
            hnm1, hn = hn, hnew
        defect = np.asarray(energies)-np.asarray(predicted)
        row = dict(case=name, p=2, dofs=g.ndof, steps=6, dt=dt,
            latent_heat=8., initial_energy_J=energies[0], final_energy_J=energies[-1],
            imposed_absorbed_power_W=float(2*np.pi*np.sum(g.surface_weights*q)),
            maximum_step_balance_defect_W=float(np.max(np.abs(balance_w))),
            maximum_residual_global_W=float(np.max(np.abs(residual_w))),
            maximum_balance_vs_residual_identity_defect_W=float(np.max(np.abs(identity_error))),
            maximum_cumulative_prediction_defect_J=float(np.max(np.abs(defect))),
            maximum_cumulative_prediction_relative_defect=float(np.max(np.abs(defect))/max(1, abs(energies[0]))),
            no_temperature_or_fraction_clipping=True)
        assert row['maximum_cumulative_prediction_relative_defect'] < 1e-10
        assert row['maximum_balance_vs_residual_identity_defect_W'] < 1e-8
        if name=='adiabatic_latent':
            assert abs(energies[-1]-energies[0])/max(1, abs(energies[0])) < 1e-10
        records.append(row)
        traces.append(dict(case=name, time=times, energy_J=energies,
                           predicted_energy_J=predicted, cumulative_defect_J=defect.tolist(), net_power_W=powers))
        print('%s: cumulative %.3g J, identity %.3g W' %
              (name, row['maximum_cumulative_prediction_defect_J'], row['maximum_balance_vs_residual_identity_defect_W']), flush=True)
    return records, traces


def quadrature_check():
    material = ConstantMaterial(cp=1., rho=1., k=2., Tm=300., L=20.,
                                delta_T=10., reference_temperature=280., emissivity=.3)
    rows = []
    for nq in (6, 8):
        g = TensorSphere(4, 6, p=2, radius=1., quadrature=nq)
        x = _nodal(g, lambda r, mu: 300+2*r*mu+.5*r*r)
        solver = ThermalSolver(g, material, method='M3', options=OPTIONS, environment_temperature=295.)
        hn = solver.enthalpy_quadrature(x)
        state = solver.residual(x, hn, None, time_coefficients(.1, first=True), g.laser_flux(30.))
        rows.append(dict(quadrature=nq, energy_J=state['energy_J'],
                         loss_power_W=state['loss_power_W'], A=state['A']))
    result = dict(case='Q2 synthetic nonlinear phase and quartic radiation; identical nodes and state',
        nr_elements=4, nmu_elements=6, quadrature_low=6, quadrature_high=8,
        energy_relative_difference=abs(rows[0]['energy_J']-rows[1]['energy_J'])/abs(rows[1]['energy_J']),
        loss_relative_difference=abs(rows[0]['loss_power_W']-rows[1]['loss_power_W'])/abs(rows[1]['loss_power_W']),
        tangent_Frobenius_relative_difference=float(np.linalg.norm((rows[0]['A']-rows[1]['A']).data)/np.linalg.norm(rows[1]['A'].data)))
    assert result['energy_relative_difference'] < 1e-8
    assert result['loss_relative_difference'] < 1e-8
    assert result['tangent_Frobenius_relative_difference'] < 1e-8
    return result


def _csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _figures(out, spatial, temporal, energy_traces):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for p in (1, 2, 3):
        rows = [r for r in spatial if r['p']==p]
        h = [1/r['nr_elements'] for r in rows]
        axes[0, 0].loglog(h, [r['L2_physical'] for r in rows], 'o-', label='Q%d' % p)
        axes[0, 1].loglog(h, [r['H1_seminorm_physical'] for r in rows], 'o-', label='Q%d' % p)
    axes[0, 0].set(xlabel='Radial element size / R', ylabel='Physical L2 error', title='Smooth Cartesian MMS: spatial error')
    axes[0, 1].set(xlabel='Radial element size / R', ylabel='Physical H1 seminorm error', title='Independent error quadrature')
    dt = [r['time_step'] for r in temporal]
    axes[1, 0].loglog(dt, [r['temperature_error_K'] for r in temporal], 'o-', label='Temperature')
    axes[1, 0].loglog(dt, [r['t50_error_seconds'] for r in temporal], 's-', label='t50 cooling event')
    axes[1, 0].set(xlabel='Time step', ylabel='Absolute error (temperature: K; event: s)', title='Uniform nonlinear enthalpy: BE + BDF2')
    for trace in energy_traces:
        label = 'Adiabatic' if trace['case']=='adiabatic_latent' else 'Input + radiation + gas loss'
        axes[1, 1].plot(trace['time'], trace['cumulative_defect_J'], 'o-', label=label)
    axes[1, 1].set(xlabel='Time', ylabel='E - BDF2 predicted E [J]', title='Synthetic latent-heat global balance')
    for ax in axes.ravel():
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=8)
    fig.savefig(out/'verification_synthesis.png', dpi=180)
    fig.savefig(out/'verification_synthesis.pdf')
    plt.close(fig)


def _summary(out, report):
    lines = ['# Bounded Qp and enthalpy BDF2 verification', '',
             'Status: **'+report['status']+'**.', '',
             'This uses the production FE geometry, assembly, nonlinear solver and reference inverse '
             'with explicitly synthetic coefficients/materials. It does not complete every E1 item '
             'and supplies no Zr melting or speedup claim. Execution used '+report['environment']['platform']+'.', '',
             'The nonpolynomial Cartesian MMS is T=2+0.4 exp(-t/0.8) '
             '[exp(0.8 z/R)+0.3 exp(-0.6 r^2/R^2)]. Its analytic Laplacian generates '
             'the volume source and exact normal derivative generates the incoming boundary flux. '
             'BE/BDF2-consistent manufactured time differences isolate spatial approximation. '
             'Independent error quadrature uses 2p+6 points per direction and element.', '',
             '| Degree | Finest grid | Physical L2 error | L2 order | Physical H1 seminorm error | H1 order |',
             '|---|---|---:|---:|---:|---:|']
    for p in (1, 2, 3):
        r = [x for x in report['spatial'] if x['p']==p][-1]
        lines.append('| Q%d | %dx%d | %.6g | %.4f | %.6g | %.4f |' %
                     (p, r['nr_elements'], r['nmu_elements'], r['L2_physical'],
                      r['order_L2_physical'], r['H1_seminorm_physical'], r['order_H1_seminorm_physical']))
    t = report['temporal'][-1]
    lines += ['', 'Uniform nonlinear-enthalpy MMS uses a continuous volume source, fixed quintic '
              'regularization and one BE startup. It is exactly representable in space. At dt=%.3g, '
              'the observed final-pair orders are %.4f for temperature, %.4f for volumetric enthalpy '
              'and %.4f for the interpolated cooling t50 event. The cooling event is a synthetic '
              'verification event, not a Zr melting observation.' %
              (t['time_step'], t['order_temperature_error_K'], t['order_volumetric_enthalpy_error'],
               t['order_t50_error_seconds']), '',
              '| Energy case | Cumulative BDF2 prediction defect [J] | Balance versus residual identity defect [W] |',
              '|---|---:|---:|']
    for r in report['energy']:
        lines.append('| %s | %.6g | %.6g |' % (r['case'], r['maximum_cumulative_prediction_defect_J'],
                     r['maximum_balance_vs_residual_identity_defect_W']))
    q = report['quadrature']
    inv = max(m['inverse_action_relative_error'] for r in report['algebra'] for m in r['methods'])
    backends = sorted(set(m['radial_backend'] for r in report['algebra'] for m in r['methods']))
    lines += ['', 'Q1/Q2/Q3 exact-field tests cover constant and r*mu; Q2/Q3 additionally cover r^2*P2. '
              'M0, M1 and H2 reference inverses agree with their explicitly assembled constrained '
              'direct inverses to maximum relative error %.3g. Shared-quadrature coefficient bounds '
              'cover all tested generalized spectra. Executed radial backends: %s.' % (inv, ', '.join(backends)), '',
              'The selected Q2 nonlinear-state quadrature check (6 to 8 Gauss points) changes '
              'enthalpy by relative %.3g, radiation loss by %.3g and the tangent Frobenius norm by %.3g. '
              'This establishes stability of that selected smooth state only.' %
              (q['energy_relative_difference'], q['loss_relative_difference'], q['tangent_Frobenius_relative_difference']), '',
              'The CSV tables include sampled maximum, center, near-center and surface errors. '
              'Sampled maxima are not certified continuous suprema. The PNG/PDF synthesis figure '
              'was generated from the saved tables.', '',
              'Not checked: '+ '; '.join(report['not_checked'])+'.', '',
              'Source SHA256 values, protocol SHA256, environment and complete traces are in verification.json.', '']
    (out/'verification_summary.md').write_text('\n'.join(lines), encoding='utf-8')


def run(output):
    started = perf_counter()
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    try:
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
        pools_status = 'Available'
    except ModuleNotFoundError:
        pools = None
        pools_status = 'Optional threadpoolctl unavailable; thread environment and Linux process count recorded'
    report = dict(scope='Bounded production Qp/BDF2 verification with synthetic materials; no full Zr trajectory',
        protocol_sha256=None,
        environment=dict(python=platform.python_version(), executable=sys.executable,
            numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
            thread_environment={key:os.environ.get(key) for key in
                ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')},
            threadpools=pools, threadpool_inspection=pools_status),
        command=sys.executable+' -m code.esl_fe.verification --output '+str(output),
        source_sha256={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                       for name in ('code/esl_fe/geometry.py', 'code/esl_fe/materials.py',
                                    'code/esl_fe/thermal.py', 'code/esl_fe/preconditioners.py',
                                    'code/esl_fe/verification.py', 'code/esl_fe/banded_solve.c',
                                    'code/esl_fe/build_banded.sh', 'code/esl/materials.py',
                                    'code/esl/preconditioners.py')})
    print('Production geometry / preconditioner checks', flush=True)
    report['algebra'] = algebra_checks()
    print('Smooth spatial MMS checks', flush=True)
    report['spatial'] = spatial_mms()
    print('Uniform nonlinear enthalpy temporal checks', flush=True)
    report['temporal'], report['temporal_traces'] = temporal_mms()
    report['energy'], report['energy_traces'] = energy_checks()
    report['quadrature'] = quadrature_check()
    report['status'] = 'PASS_BOUNDED_QP_BDF2_VERIFICATION'
    report['not_checked'] = ['planar Stefan sharp-interface benchmark', 'actual Zr spatial/time/regularization convergence',
        'full-trajectory melting events', 'AMG/Hypre comparison', 'same-accuracy Q1/Q2/Q3 total cost', 'physical validation']
    if not any(method['radial_backend']=='native_banded' for case in report['algebra'] for method in case['methods']):
        report['not_checked'].append('Linux compiled native banded kernel in this execution')
    report['elapsed_seconds'] = perf_counter()-started
    if Path('/proc/self/task').is_dir():
        report['environment']['linux_process_thread_count_after_verification'] = len(list(Path('/proc/self/task').iterdir()))
    (out/'verification.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    _csv(out/'spatial_errors.csv', report['spatial'])
    _csv(out/'time_errors.csv', report['temporal'])
    _csv(out/'energy_balance.csv', report['energy'])
    _csv(out/'quadrature_sensitivity.csv', [report['quadrature']])
    _figures(out, report['spatial'], report['temporal'], report['energy_traces'])
    _summary(out, report)
    print(report['status'], 'elapsed %.2f s' % report['elapsed_seconds'], flush=True)
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results/cmwa_v2/verification')
    run(parser.parse_args().output)
