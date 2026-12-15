# Laser-induced melting of a levitated zirconium droplet under opposed irradiation

## Simulation cases

| Code or case identifier | Calculation in the paper |
| --- | --- |
| `run_case.py`, `case_inputs.py` | Select and run the 115 cases. `python run_case.py --list` lists the identifiers. |
| `s3_*`, `s4_*` | Centered 50:50 and 80:20 heating, emissivity and conductivity tests, and mesh, time-step and phase-width comparisons (Figs. 3–5, 8–9, Tables 3, 8–9). |
| `a65_fine`, `a50_L*`, `a80_L*` | The 65:35 split and the 2 ms fusion-enthalpy tests (Section 4.1). |
| `Q2_*_d*` | Static beam offsets at fixed incident amplitude or fixed absorbed power (Table 5). |
| `s5_*`, `a80_coupled`, `a*_dt4ms` | Coupled flow and conduction under terrestrial gravity and ideal microgravity (Figs. 6–7, Tables 4, 6–7). |
| `flight_cooling_*` | Laser-off cooling of a 2.7 mm zirconium sphere (Section 4). |
| `review_extension.py` | Beam width and split, oscillatory offsets, and 4 ms conduction and flow cases with varied fusion enthalpy (Section 4.1, Table 4). |
| `review_heating.py`, `review_observables.py`, `review_temperature_windows.py` | Absorbed power, initial temperature, solid heating, liquid cooling and optical assumptions for the experimental comparisons (Section 4, Fig. 3). |
| `review_position_scale.py`, `review_position_pulses.py`, `review_motion_pairs.py` | Sinusoidal and pulsed displacements at 80:20 and their 50:50 counterparts (Table 5). |

## Solvers and verification

| Code | Calculation in the paper |
| --- | --- |
| `code/esl_fe/geometry.py`, `materials.py`, `thermal.py`, `campaign.py` | Spherical finite elements, zirconium enthalpy and transient conduction for all heating and cooling cases. |
| `code/esl/flow.py`, `code/esl_fe/flow_adapter.py`, `coupled_campaign.py` | Thermocapillary flow, buoyancy and heat advection in the coupled cases. |
| `code/esl/materials.py`, both `preconditioners.py` modules, `banded_solve.c`, `build_banded.sh` | Material correlations, linear solvers and the optional banded kernel for the thermal and flow calculations. |
| `revision_experiments.py`, `revision_motion.py`, `revision_microgravity.py` | Material and beam-split changes, off-center Gaussian flux and zero-gravity cases. |
| `verification.py`, `stefan_verification.py`, `verify_flow.py` | Spatial and temporal convergence, the planar Stefan problem and the Stokes–Marangoni test (Fig. 2, Section 4). |

## Analysis of the computed cases

| Code | Calculation in the paper |
| --- | --- |
| `reconstruct.py`, `compact.py`, `accuracy.py` | Read accepted time steps, interpolate melting times, compare field errors and select grids at prescribed accuracy (Tables 3, 8–9). |
| `compare_trace.py`, `check_observables.py` | Compare heating intervals with Herlach’s Fig. 1.13 and evaluate cooling and prescribed displacement cases (Fig. 3, Table 5). |
| `summarize_extension.py`, `pair_sensitivity.py`, `check_matched.py` | Compare beam widths, fusion enthalpies, optical inputs and paired displacements (Section 4.1, Tables 4–5). |
| `offset_flux_norms.py`, `audit_budgets.py` | Azimuthal flux variation, sensible heat and latent heat (Section 4.1). |
| `flow_analysis.py`, `hemisphere_transport.py`, `surface_gradient.py` | Velocity comparisons, hemispheric heat transport and surface temperature gradients (Section 4.2). |
| `stage_counts.py`, `fixed_replay.py` | M0 and M1 iteration counts by melting stage and on identical linear systems (Section 4.3). |
