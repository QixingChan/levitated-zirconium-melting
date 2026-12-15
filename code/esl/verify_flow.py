"""Run the Stokes--Marangoni verification and flow API checks."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT/'code'))
from esl.flow import FlowSolver


def run(mesh_sizes=(6, 10, 16), inertia_check=True, output=None):
    output = Path(output) if output is not None else ROOT/'recomputed_flow_verification'
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for n in mesh_sizes:
        solver = FlowSolver(12, 16, mesh_n=n, gravity=0., mushy_C=0.,
                            inertia=False, constant_viscosity=4.83e-3,
                            output_root=output)
        rr, mu = np.meshgrid(solver.rc/solver.radius, solver.muc, indexing='ij')
        T, Ts = 2150.+rr*mu, 2150.+solver.muc
        result = solver.solve(T, Ts, np.ones_like(T))
        row = {'mesh_n': n, **solver.dipole_errors(1.), **result['diagnostics']}
        rows.append(row)
        np.savez_compressed(output/f'e4a_stokes_n{n}.npz',
            r=solver.rc, mu=solver.muc, temperature_K=T,
            u_r=result['u_r_cell'], u_theta=result['u_theta_cell'],
            velocity_cylindrical=result['velocity_cylindrical_cell'],
            pressure_Pa=result['pressure_Pa_cell'],
            flux_r=result['flux_r'], flux_mu=result['flux_mu'])
        print(json.dumps({'E4a': row}), flush=True)
    # A uniform-temperature unforced liquid must remain at rest.
    uniform = solver.solve(np.full_like(T, 2150.), np.full_like(Ts, 2150.), np.ones_like(T))
    uniform_speed = uniform['diagnostics']['cell_sample_velocity_max_m_s']
    # An all-solid 1800 K field exercises subset-only liquid viscosity calls.
    solid_solver = FlowSolver(8, 12, mesh_n=8, gravity=9.81, mushy_C=1e6,
                             output_root=output)
    solid = solid_solver.solve(np.full((8, 12), 1800.), np.full(12, 1800.), np.zeros((8, 12)))
    # A uniform density anomaly under gravity must be balanced by pressure,
    # with no spurious circulation.
    hydrostatic = solid_solver.solve(np.full((8, 12), 2150.), np.full(12, 2150.), np.ones((8, 12)))
    hydrostatic_speed = hydrostatic['diagnostics']['fe_nodal_velocity_max_m_s']
    density_anomaly = -.2420*(2150.-solid_solver.material.Tm)
    expected_pressure = -9.81*density_anomaly*solid_solver.x[1]*solid_solver.radius
    actual_pressure = solid_solver.pressure*solid_solver.eta_ref/solid_solver.radius
    volume = solid_solver._form_integral(solid_solver.weight*solid_solver.dx)
    pressure_shift = solid_solver._form_integral((actual_pressure-expected_pressure)*solid_solver.weight*solid_solver.dx)/volume
    hydrostatic_pressure_error = np.sqrt(solid_solver._form_integral((actual_pressure-expected_pressure-pressure_shift)**2*solid_solver.weight*solid_solver.dx)/volume)
    hydrostatic_rows = [{'mesh_n': 8, 'max_nodal_speed_m_s': hydrostatic_speed,
                         'pressure_rms_error_Pa_mod_constant': float(hydrostatic_pressure_error)}]
    hydro_refined = FlowSolver(8, 12, mesh_n=16, gravity=9.81, mushy_C=1e6, output_root=output)
    hydro2 = hydro_refined.solve(np.full((8, 12), 2150.), np.full(12, 2150.), np.ones((8, 12)))
    exact2 = -9.81*density_anomaly*hydro_refined.x[1]*hydro_refined.radius
    p2 = hydro_refined.pressure*hydro_refined.eta_ref/hydro_refined.radius
    volume2 = hydro_refined._form_integral(hydro_refined.weight*hydro_refined.dx)
    shift2 = hydro_refined._form_integral((p2-exact2)*hydro_refined.weight*hydro_refined.dx)/volume2
    error2 = np.sqrt(hydro_refined._form_integral((p2-exact2-shift2)**2*hydro_refined.weight*hydro_refined.dx)/volume2)
    hydrostatic_rows.append({'mesh_n': 16, 'max_nodal_speed_m_s': hydro2['diagnostics']['fe_nodal_velocity_max_m_s'],
                            'pressure_rms_error_Pa_mod_constant': float(error2)})
    inertia = None
    ns_manufactured = []
    if inertia_check:
        transient = FlowSolver(12, 16, mesh_n=16, gravity=0., mushy_C=0., inertia=True,
                               constant_viscosity=4.83e-3, output_root=output)
        rr2, mm2 = np.meshgrid(transient.rc/transient.radius, transient.muc, indexing='ij')
        finite = transient.solve(2150.+rr2*mm2, 2150.+transient.muc,
                                 np.ones((12, 16)), dt=1e-2)
        second = transient.solve(2150.+rr2*mm2, 2150.+transient.muc,
                                 np.ones((12, 16)), dt=1e-2, u_prev=finite)
        inertia = {'first_step': finite['diagnostics'], 'second_step': second['diagnostics'],
                   'scope': 'finite-Re backward-Euler/Picard execution check; not a convergence or coupled-heat validation'}
        refined = FlowSolver(12, 16, mesh_n=24, gravity=0., mushy_C=0., inertia=True,
                              constant_viscosity=4.83e-3, output_root=output)
        fine1 = refined.solve(2150.+rr2*mm2, 2150.+refined.muc,
                               np.ones((12, 16)), dt=1e-2)
        fine2 = refined.solve(2150.+rr2*mm2, 2150.+refined.muc,
                               np.ones((12, 16)), dt=1e-2, u_prev=fine1)
        denominator = np.sqrt(np.sum(fine2['flux_r']**2)+np.sum(fine2['flux_mu']**2))
        difference = np.sqrt(np.sum((fine2['flux_r']-second['flux_r'])**2)
                             +np.sum((fine2['flux_mu']-second['flux_mu'])**2))
        inertia['mesh24_second_step'] = fine2['diagnostics']
        inertia['mesh16_to24_relative_face_flux_change_second_step'] = float(difference/denominator)
        np.savez_compressed(output/'finite_Re_two_step_mesh24.npz',
            r=refined.rc, mu=refined.muc, temperature_K=2150.+rr2*mm2,
            u_r=fine2['u_r_cell'], u_theta=fine2['u_theta_cell'],
            velocity_cylindrical=fine2['velocity_cylindrical_cell'],
            pressure_Pa=fine2['pressure_Pa_cell'], flux_r=fine2['flux_r'], flux_mu=fine2['flux_mu'])
        # Independent polynomial forcing balances the nonlinear acceleration
        # of the E4a field. The previous exact velocity makes its BE mass
        # difference zero. Body force is physical N/m^3, not a solver residual.
        for n in mesh_sizes:
            manufactured = FlowSolver(12, 16, mesh_n=n, gravity=0., mushy_C=0., inertia=True,
                                      constant_viscosity=4.83e-3, output_root=output)
            Uc = -manufactured.gamma_T/(6*4.83e-3)
            amplitude = 2*Uc
            previous_exact = manufactured.fem.Function(manufactured.V)
            previous_exact.interpolate(lambda x: np.vstack((amplitude*x[0]*x[1],
                                                amplitude*(1-2*x[0]**2-x[1]**2))))
            def nonlinear_force(x, amplitude=amplitude, density=6100., radius=1e-3):
                return density/radius*amplitude**2*np.vstack((x[0]*(1-2*x[0]**2),
                                                            -2*x[1]*(1-x[1]**2)))
            rr4, mm4 = np.meshgrid(manufactured.rc/manufactured.radius, manufactured.muc, indexing='ij')
            exact_ns = manufactured.solve(2150.+rr4*mm4, 2150.+manufactured.muc,
                np.ones((12, 16)), dt=.01, u_prev=previous_exact.x.array.copy(), body_force=nonlinear_force)
            ns_row = {'mesh_n': n, **manufactured.dipole_errors(1.), **exact_ns['diagnostics'],
                'analytic_scope': 'finite-Re manufactured backward-Euler NS step; independent polynomial inertial body force; previous exact steady field',
                'body_force_formula_N_m3': '(rho0/R)*(2*Uc)^2*[s*(1-2*s^2), -2*z*(1-z^2)]',
                'dt_s': .01}
            ns_manufactured.append(ns_row)
            print(json.dumps({'NS_manufactured': ns_row}), flush=True)
    # A real partial-melting input tests Darcy suppression and the declared
    # liquid-subset-only transport laws. This is a module check, not a trajectory.
    partial_checks = []
    for damping in [1e6, 1e7]:
        partial_solver = FlowSolver(12, 16, mesh_n=16, gravity=9.81, mushy_C=damping,
                                   inertia=True, output_root=output)
        rr3, mm3 = np.meshgrid(partial_solver.rc/partial_solver.radius, partial_solver.muc, indexing='ij')
        temperature = 2128.+20*rr3*mm3
        fraction = partial_solver.material.liquid_fraction(temperature)
        partial = partial_solver.solve(temperature, 2128.+20*partial_solver.muc,
                                       fraction, dt=1e-2)
        speeds = np.linalg.norm(partial['velocity_cylindrical_cell'], axis=2)
        solid_max = float(np.max(speeds[fraction < 1e-8]))
        liquid_max = float(np.max(speeds[fraction > 1-1e-8]))
        partial_checks.append({'mushy_C': damping, 'solid_cell_speed_max_m_s': solid_max,
                               'liquid_cell_speed_max_m_s': liquid_max,
                               'solid_to_liquid_speed_ratio': solid_max/max(liquid_max, 1e-30),
                               'diagnostics': partial['diagnostics']})
        np.savez_compressed(output/f'partial_melting_C{damping:g}.npz',
            r=partial_solver.rc, mu=partial_solver.muc, temperature_K=temperature,
            liquid_fraction=fraction, u_r=partial['u_r_cell'], u_theta=partial['u_theta_cell'],
            velocity_cylindrical=partial['velocity_cylindrical_cell'], pressure_Pa=partial['pressure_Pa_cell'],
            flux_r=partial['flux_r'], flux_mu=partial['flux_mu'])
    passed = (rows[-1]['relative_velocity_L2'] < 5e-3
              and rows[-1]['relative_pressure_L2_mod_constant'] < 2e-2
              and rows[-1]['fe_relative_normal_velocity'] < 5e-3
              and rows[-1]['relative_velocity_L2'] < rows[0]['relative_velocity_L2']
              and all(r['fv_divergence_max_per_s'] < 1e-8 for r in rows)
              and uniform_speed < 1e-12
              and solid['diagnostics']['cell_sample_velocity_max_m_s'] < 1e-12
              and hydrostatic_rows[-1]['max_nodal_speed_m_s'] < 1e-8
              and hydrostatic_rows[-1]['pressure_rms_error_Pa_mod_constant'] < 1e-5
              and hydrostatic_rows[-1]['max_nodal_speed_m_s'] < hydrostatic_rows[0]['max_nodal_speed_m_s']
              and hydrostatic_rows[-1]['pressure_rms_error_Pa_mod_constant'] < hydrostatic_rows[0]['pressure_rms_error_Pa_mod_constant']
              and all(p['solid_to_liquid_speed_ratio'] < .1 for p in partial_checks)
              and all(p['diagnostics']['true_nonlinear_relative_residual'] < 1e-6 for p in partial_checks))
    if inertia_check:
        passed = (passed and ns_manufactured[-1]['relative_velocity_L2'] < 1e-3
                  and ns_manufactured[-1]['relative_pressure_L2_mod_constant'] < 1e-2
                  and ns_manufactured[-1]['relative_velocity_L2'] < ns_manufactured[0]['relative_velocity_L2']
                  and all(r['true_nonlinear_relative_residual'] < 1e-6 for r in ns_manufactured))
    report = {'status': 'PASS_E4A_AND_INTERFACE' if passed else 'FAIL_E4A_OR_INTERFACE',
              'flow_source_sha256': hashlib.sha256((ROOT/'code/esl/flow.py').read_bytes()).hexdigest(),
              'verification_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'E4a_rows': rows, 'uniform_liquid_zero_drive_max_speed_m_s': uniform_speed,
              'all_solid_1800K_max_speed_m_s': solid['diagnostics']['cell_sample_velocity_max_m_s'],
              'all_solid_no_liquid_correlation_extrapolation': True,
              'hydrostatic_uniform_liquid_max_nodal_speed_m_s': hydrostatic_speed,
              'hydrostatic_pressure_rms_error_Pa_mod_constant': float(hydrostatic_pressure_error),
              'hydrostatic_mesh_convergence': hydrostatic_rows,
              'finite_Re_execution_check': inertia,
              'finite_Re_manufactured_solution': ns_manufactured,
              'partial_melting_module_checks': partial_checks,
              'limitations': ['No independent CFD comparison has been run.',
                'No two-way enthalpy-flow melting trajectory is verified by this file.',
                'FV flux projection is a separately reported transfer operation; projected velocity is not claimed to be the raw FE velocity.']}
    (output/'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({'status': report['status'], 'report': str(output/'verification.json')}), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--meshes', type=int, nargs='+', default=[6, 10, 16])
    parser.add_argument('--skip-inertia', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    run(args.meshes, inertia_check=not args.skip_inertia, output=args.output)
