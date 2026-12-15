"""Physical inputs for the opposed-beam zirconium calculations."""

DEFAULTS = {'p': 2,
 'nr_elements': 16,
 'nmu_elements': 24,
 'quadrature': 6,
 'radial_grading': 1.0,
 'radius': 0.001,
 'dt': 0.002,
 'end_time': 12.0,
 'stop_fraction': 0.999,
 'initial_temperature': 1800.0,
 'delta_T': 10.0,
 'emissivity': 0.3,
 'power': 6.0,
 'split': 0.5,
 'waist_ratio': 0.8,
 'solid_k_extension': 'endpoint',
 'method': 'M0',
 'linear_rtol': 1e-08,
 'nonlinear_tolerance_K': 2e-07,
 'allow_step_rejection': True,
 'minimum_dt_ratio': 0.0625,
 'save_snapshots': True,
 'sample_times': [1.0, 3.0, 4.5]}


def _case(name, folder, **changes):
    return folder, dict(DEFAULTS, name=name, **changes)


BASE = {
    'Q2_16x24_d10_incident': _case(
        'Q2_16x24_d10_incident', 'results/revision_motion',
        split=0.8, save_snapshots=False,
    ),
    'Q2_16x24_d25_incident': _case(
        'Q2_16x24_d25_incident', 'results/revision_motion',
        split=0.8, save_snapshots=False,
    ),
    'Q2_16x24_d50_absorbed': _case(
        'Q2_16x24_d50_absorbed', 'results/revision_motion',
        split=0.8, save_snapshots=False,
    ),
    'Q2_16x24_d50_incident': _case(
        'Q2_16x24_d50_incident', 'results/revision_motion',
        split=0.8, save_snapshots=False,
    ),
    'Q2_32x48_d50_absorbed': _case(
        'Q2_32x48_d50_absorbed', 'results/revision_motion',
        nr_elements=32, nmu_elements=48, split=0.8, save_snapshots=False,
    ),
    'Q2_32x48_d50_incident': _case(
        'Q2_32x48_d50_incident', 'results/revision_motion',
        nr_elements=32, nmu_elements=48, split=0.8, save_snapshots=False,
    ),
    'a50_Lhigh': _case(
        'a50_Lhigh', 'results/revision_20261208/irradiation_material_flow',
        save_snapshots=False, latent_heat_kJ_mol=27.22,
    ),
    'a50_Llow': _case(
        'a50_Llow', 'results/revision_20261208/irradiation_material_flow',
        save_snapshots=False, latent_heat_kJ_mol=14.62,
    ),
    'a50_conduction_dt4ms': _case(
        'a50_conduction_dt4ms', 'results/revision_space',
        dt=0.004, save_snapshots=False,
    ),
    'a50_g0_dt4ms': _case(
        'a50_g0_dt4ms', 'results/revision_space',
        dt=0.004, allow_step_rejection=False, save_snapshots=False, flow_mesh_n=16, mushy_C=1000000.0,
        mushy_epsilon=0.001, surface_activation_power=1.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05, effective_gravity_m_s2=0.0,
    ),
    'a65_fine': _case(
        'a65_fine', 'results/revision_20261208/irradiation_material_flow',
        nr_elements=32, nmu_elements=48, split=0.65, save_snapshots=False, latent_heat_kJ_mol=20.92,
    ),
    'a80_Lhigh': _case(
        'a80_Lhigh', 'results/revision_20261208/irradiation_material_flow',
        split=0.8, save_snapshots=False, latent_heat_kJ_mol=27.22,
    ),
    'a80_Llow': _case(
        'a80_Llow', 'results/revision_20261208/irradiation_material_flow',
        split=0.8, save_snapshots=False, latent_heat_kJ_mol=14.62,
    ),
    'a80_coupled': _case(
        'a80_coupled', 'results/revision_20261208/irradiation_material_flow',
        split=0.8, allow_step_rejection=False, save_snapshots=False, flow_mesh_n=16, mushy_C=1000000.0,
        mushy_epsilon=0.001, surface_activation_power=1.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05,
    ),
    'a80_coupled_dt4ms': _case(
        'a80_coupled_dt4ms', 'results/revision_20261208/irradiation_material_flow',
        dt=0.004, split=0.8, allow_step_rejection=False, save_snapshots=False, flow_mesh_n=16,
        mushy_C=1000000.0, mushy_epsilon=0.001, surface_activation_power=1.0,
        coupling_temperature_tolerance_K=1e-05, coupling_flux_relative_tolerance=0.0001,
        coupling_flux_absolute_tolerance=1e-16, coupling_maxiter=20, coupling_relaxation=1.0,
        flow_picard_tolerance=2e-07, flow_original_relative_residual_tolerance=1e-05,
    ),
    'a80_dt4ms': _case(
        'a80_dt4ms', 'results/revision_20261208/irradiation_material_flow',
        dt=0.004, split=0.8, save_snapshots=False,
    ),
    'a80_g0_dt4ms': _case(
        'a80_g0_dt4ms', 'results/revision_space',
        dt=0.004, split=0.8, allow_step_rejection=False, save_snapshots=False, flow_mesh_n=16,
        mushy_C=1000000.0, mushy_epsilon=0.001, surface_activation_power=1.0,
        coupling_temperature_tolerance_K=1e-05, coupling_flux_relative_tolerance=0.0001,
        coupling_flux_absolute_tolerance=1e-16, coupling_maxiter=20, coupling_relaxation=1.0,
        flow_picard_tolerance=2e-07, flow_original_relative_residual_tolerance=1e-05,
        effective_gravity_m_s2=0.0,
    ),
    'flight_cooling_Q2_16': _case(
        'flight_cooling_Q2_16', 'results/revision_space/literature_flight/cooling_cases',
        radius=0.00135, end_time=0.23, stop_fraction=1.1, initial_temperature=2200.0, power=0.0,
        save_snapshots=False, sample_times=[],
    ),
    'flight_cooling_Q2_32': _case(
        'flight_cooling_Q2_32', 'results/revision_space/literature_flight/cooling_cases',
        nr_elements=32, nmu_elements=48, radius=0.00135, dt=0.001, end_time=0.23, stop_fraction=1.1,
        initial_temperature=2200.0, power=0.0, save_snapshots=False, sample_times=[],
    ),
    's3_Q2_16x24_a50_M0_r1': _case(
        's3_Q2_16x24_a50_M0_r1', 'results/cmwa_v2',
    ),
    's3_Q2_16x24_a50_M1_r1': _case(
        's3_Q2_16x24_a50_M1_r1', 'results/cmwa_v2',
        method='M1',
    ),
    's3_Q2_16x24_a50_M2_r1': _case(
        's3_Q2_16x24_a50_M2_r1', 'results/cmwa_v2',
        method='M2',
    ),
    's3_Q2_16x24_a80_M0_r1': _case(
        's3_Q2_16x24_a80_M0_r1', 'results/cmwa_v2',
        split=0.8,
    ),
    's4_Q1_16x24_a50': _case(
        's4_Q1_16x24_a50', 'results/cmwa_v2',
        p=1, quadrature=4,
    ),
    's4_Q1_32x48_a50': _case(
        's4_Q1_32x48_a50', 'results/cmwa_v2',
        p=1, nr_elements=32, nmu_elements=48, quadrature=4,
    ),
    's4_Q1_64x96_a50': _case(
        's4_Q1_64x96_a50', 'results/cmwa_v2',
        p=1, nr_elements=64, nmu_elements=96, quadrature=4,
    ),
    's4_Q2_16x24_a50_M0_r2': _case(
        's4_Q2_16x24_a50_M0_r2', 'results/cmwa_v2',
    ),
    's4_Q2_16x24_a50_M0_r3': _case(
        's4_Q2_16x24_a50_M0_r3', 'results/cmwa_v2',
    ),
    's4_Q2_16x24_a50_M1_r2': _case(
        's4_Q2_16x24_a50_M1_r2', 'results/cmwa_v2',
        method='M1',
    ),
    's4_Q2_16x24_a50_M1_r3': _case(
        's4_Q2_16x24_a50_M1_r3', 'results/cmwa_v2',
        method='M1',
    ),
    's4_Q2_16x24_a50_M2_r2': _case(
        's4_Q2_16x24_a50_M2_r2', 'results/cmwa_v2',
        method='M2',
    ),
    's4_Q2_16x24_a50_M2_r3': _case(
        's4_Q2_16x24_a50_M2_r3', 'results/cmwa_v2',
        method='M2',
    ),
    's4_Q2_16x24_a50_eps025': _case(
        's4_Q2_16x24_a50_eps025', 'results/cmwa_v2',
        emissivity=0.25,
    ),
    's4_Q2_16x24_a50_eps035': _case(
        's4_Q2_16x24_a50_eps035', 'results/cmwa_v2',
        emissivity=0.35,
    ),
    's4_Q2_16x24_a50_ks_extrap': _case(
        's4_Q2_16x24_a50_ks_extrap', 'results/cmwa_v2',
        solid_k_extension='extrapolate',
    ),
    's4_Q2_16x24_a50_q8': _case(
        's4_Q2_16x24_a50_q8', 'results/cmwa_v2',
        quadrature=8,
    ),
    's4_Q2_16x24_a80_M1': _case(
        's4_Q2_16x24_a80_M1', 'results/cmwa_v2',
        split=0.8, method='M1',
    ),
    's4_Q2_16x24_a80_M2': _case(
        's4_Q2_16x24_a80_M2', 'results/cmwa_v2',
        split=0.8, method='M2',
    ),
    's4_Q2_32x48_a50_M0': _case(
        's4_Q2_32x48_a50_M0', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48,
    ),
    's4_Q2_32x48_a50_M1': _case(
        's4_Q2_32x48_a50_M1', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, method='M1',
    ),
    's4_Q2_32x48_a50_M1_isolated': _case(
        's4_Q2_32x48_a50_M1_isolated', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, method='M1',
    ),
    's4_Q2_32x48_a50_M2': _case(
        's4_Q2_32x48_a50_M2', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, method='M2',
    ),
    's4_Q2_32x48_a50_delta2p5': _case(
        's4_Q2_32x48_a50_delta2p5', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, delta_T=2.5,
    ),
    's4_Q2_32x48_a50_delta5': _case(
        's4_Q2_32x48_a50_delta5', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, delta_T=5.0,
    ),
    's4_Q2_32x48_a50_dt1ms': _case(
        's4_Q2_32x48_a50_dt1ms', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, dt=0.001,
    ),
    's4_Q2_32x48_a50_dt4ms': _case(
        's4_Q2_32x48_a50_dt4ms', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, dt=0.004,
    ),
    's4_Q2_32x48_a80_M0': _case(
        's4_Q2_32x48_a80_M0', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, split=0.8,
    ),
    's4_Q2_32x48_a80_M1': _case(
        's4_Q2_32x48_a80_M1', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, split=0.8, method='M1',
    ),
    's4_Q2_32x48_a80_M2': _case(
        's4_Q2_32x48_a80_M2', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, split=0.8, method='M2',
    ),
    's4_Q2_64x96_a50_M0': _case(
        's4_Q2_64x96_a50_M0', 'results/cmwa_v2',
        nr_elements=64, nmu_elements=96,
    ),
    's4_Q2_64x96_a50_M1': _case(
        's4_Q2_64x96_a50_M1', 'results/cmwa_v2',
        nr_elements=64, nmu_elements=96, method='M1',
    ),
    's4_Q2_64x96_a50_M2': _case(
        's4_Q2_64x96_a50_M2', 'results/cmwa_v2',
        nr_elements=64, nmu_elements=96, method='M2',
    ),
    's4_Q2_64x96_a50_delta2p5': _case(
        's4_Q2_64x96_a50_delta2p5', 'results/cmwa_v2',
        nr_elements=64, nmu_elements=96, delta_T=2.5,
    ),
    's4_Q2_8x12_a50': _case(
        's4_Q2_8x12_a50', 'results/cmwa_v2',
        nr_elements=8, nmu_elements=12,
    ),
    's4_Q3_16x24_a50': _case(
        's4_Q3_16x24_a50', 'results/cmwa_v2',
        p=3, quadrature=8,
    ),
    's4_Q3_8x12_a50': _case(
        's4_Q3_8x12_a50', 'results/cmwa_v2',
        p=3, nr_elements=8, nmu_elements=12, quadrature=8,
    ),
    's5_coupled_Q2_16x24_flow16_Cm2e6_iofix1': _case(
        's5_coupled_Q2_16x24_flow16_Cm2e6_iofix1', 'results/cmwa_v2',
        allow_step_rejection=False, flow_mesh_n=16, mushy_C=2000000.0, mushy_epsilon=0.001,
        surface_activation_power=1.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05,
    ),
    's5_coupled_Q2_16x24_flow16_M0_iofix1': _case(
        's5_coupled_Q2_16x24_flow16_M0_iofix1', 'results/cmwa_v2',
        allow_step_rejection=False, flow_mesh_n=16, mushy_C=1000000.0, mushy_epsilon=0.001,
        surface_activation_power=1.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05,
    ),
    's5_coupled_Q2_16x24_flow16_M1_iofix1': _case(
        's5_coupled_Q2_16x24_flow16_M1_iofix1', 'results/cmwa_v2',
        method='M1', allow_step_rejection=False, flow_mesh_n=16, mushy_C=1000000.0, mushy_epsilon=0.001,
        surface_activation_power=1.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05,
    ),
    's5_coupled_Q2_16x24_flow16_M2_iofix1': _case(
        's5_coupled_Q2_16x24_flow16_M2_iofix1', 'results/cmwa_v2',
        method='M2', allow_step_rejection=False, flow_mesh_n=16, mushy_C=1000000.0, mushy_epsilon=0.001,
        surface_activation_power=1.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05,
    ),
    's5_coupled_Q2_16x24_flow16_b2_iofix1': _case(
        's5_coupled_Q2_16x24_flow16_b2_iofix1', 'results/cmwa_v2',
        allow_step_rejection=False, flow_mesh_n=16, mushy_C=1000000.0, mushy_epsilon=0.001,
        surface_activation_power=2.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05,
    ),
    's5_coupled_Q2_16x24_flow16_dt1ms_iofix1': _case(
        's5_coupled_Q2_16x24_flow16_dt1ms_iofix1', 'results/cmwa_v2',
        dt=0.001, allow_step_rejection=False, flow_mesh_n=16, mushy_C=1000000.0, mushy_epsilon=0.001,
        surface_activation_power=1.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05,
    ),
    's5_coupled_Q2_16x24_flow16_dt4ms_iofix1': _case(
        's5_coupled_Q2_16x24_flow16_dt4ms_iofix1', 'results/cmwa_v2',
        dt=0.004, allow_step_rejection=False, flow_mesh_n=16, mushy_C=1000000.0, mushy_epsilon=0.001,
        surface_activation_power=1.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05,
    ),
    's5_coupled_Q2_16x24_flow24_M0_iofix1': _case(
        's5_coupled_Q2_16x24_flow24_M0_iofix1', 'results/cmwa_v2',
        allow_step_rejection=False, flow_mesh_n=24, mushy_C=1000000.0, mushy_epsilon=0.001,
        surface_activation_power=1.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05,
    ),
    's5_coupled_Q2_32x48_flow24_M0_iofix1': _case(
        's5_coupled_Q2_32x48_flow24_M0_iofix1', 'results/cmwa_v2',
        nr_elements=32, nmu_elements=48, allow_step_rejection=False, flow_mesh_n=24, mushy_C=1000000.0,
        mushy_epsilon=0.001, surface_activation_power=1.0, coupling_temperature_tolerance_K=1e-05,
        coupling_flux_relative_tolerance=0.0001, coupling_flux_absolute_tolerance=1e-16,
        coupling_maxiter=20, coupling_relaxation=1.0, flow_picard_tolerance=2e-07,
        flow_original_relative_residual_tolerance=1e-05,
    ),
}

# Additional cases are identified by driver and label.
DRIVERS = {
    'review_extension': (
        'base50', 'base65', 'base80', 'flow50_high', 'flow50_low', 'flow80_high', 'flow80_low',
        'heat50_high', 'heat50_low', 'heat80_high', 'heat80_low', 'sway1_2ms', 'sway1_4ms',
        'sway5_2ms', 'sway5_4ms', 'wide50', 'wide65', 'wide80',
    ),
    'review_heating': (
        'scale50', 'scale80', 'uniform50', 'uniform80',
    ),
    'review_motion_pairs': (
        'pid_1Hz', 'pid_5Hz', 'pid_pulses', 'rbf_1Hz', 'rbf_5Hz', 'rbf_pulses', 'tuned_1Hz',
        'tuned_5Hz', 'tuned_pulses',
    ),
    'review_observables': (
        'cool2mm_Q2_16', 'cool2mm_Q2_32', 'solid_a50_Q2_16', 'solid_a50_Q2_32', 'solid_a80_Q2_16',
        'solid_a80_Q2_32',
    ),
    'review_position_pulses': (
        'pid_pulses', 'rbf_pulses', 'tuned_pulses',
    ),
    'review_position_scale': (
        'pid_1Hz', 'pid_5Hz', 'rbf_1Hz', 'rbf_5Hz', 'tuned_1Hz', 'tuned_5Hz',
    ),
    'review_temperature_windows': (
        'disk_50', 'disk_80', 'full_50', 'full_80',
    ),
}

FLOW_REFERENCE = 's5_coupled_Q2_16x24_flow16_M0_iofix1'
FLOW_ROLES = {'s5_coupled_Q2_16x24_flow16_M0_iofix1': 'coupled_reference',
 's5_coupled_Q2_16x24_flow24_M0_iofix1': 'flow_spatial_check',
 's5_coupled_Q2_32x48_flow24_M0_iofix1': 'thermal_spatial_check',
 's5_coupled_Q2_16x24_flow16_dt4ms_iofix1': 'coupled_temporal_check',
 's5_coupled_Q2_16x24_flow16_dt1ms_iofix1': 'coupled_temporal_check',
 's5_coupled_Q2_16x24_flow16_Cm2e6_iofix1': 'mushy_resistance_sensitivity',
 's5_coupled_Q2_16x24_flow16_b2_iofix1': 'surface_activation_sensitivity',
 's5_coupled_Q2_16x24_flow16_M1_iofix1': 'coupled_thermal_solver_cost',
 's5_coupled_Q2_16x24_flow16_M2_iofix1': 'coupled_thermal_solver_cost'}
