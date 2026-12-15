"""Compare hemispherical enthalpy, liquid fractions and advective transport at both beam splits."""
import argparse
import csv
import json
from math import pi
from pathlib import Path

import numpy as np

SPACE = 'revision_space/'
BASE = 'cmwa_v2/'
REV = 'revision_20261208/irradiation_material_flow/'
CASES = [
    (4, .5, 'conduction', SPACE + 'a50_conduction_dt4ms'),
    (4, .5, 'g0', SPACE + 'a50_g0_dt4ms'),
    (4, .5, 'terrestrial', BASE + 's5_coupled_Q2_16x24_flow16_dt4ms_iofix1'),
    (4, .8, 'conduction', REV + 'a80_dt4ms'),
    (4, .8, 'g0', SPACE + 'a80_g0_dt4ms'),
    (4, .8, 'terrestrial', REV + 'a80_coupled_dt4ms'),
    (2, .5, 'conduction', BASE + 's3_Q2_16x24_a50_M0_r1'),
    (2, .5, 'terrestrial', BASE + 's5_coupled_Q2_16x24_flow16_M0_iofix1'),
    (2, .8, 'conduction', BASE + 's3_Q2_16x24_a80_M0_r1'),
    (2, .8, 'terrestrial', REV + 'a80_coupled'),
]
TIMES = (1., 3., 4.5)


def write_rows(path, rows):
    with path.open('w', encoding='utf-8', newline='') as dest:
        writer = csv.DictWriter(dest, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def streamfunction(field, active, shape):
    """Check the streamfunction against the face fluxes in the same snapshot."""
    if not active:
        require(not any(key in field for key in ('streamfunction', 'flux_r', 'flux_mu')),
                'Unexpected face fluxes in an inactive flow state')
        return np.zeros(shape)
    psi = field['streamfunction']
    require(psi.shape == shape and np.isfinite(psi).all(), 'Invalid streamfunction')
    require(not np.any(psi[[0, -1], :]) and not np.any(psi[:, [0, -1]]),
            'Streamfunction must vanish on all boundaries')
    np.testing.assert_allclose(np.diff(psi, axis=1), field['flux_r'], rtol=1e-12, atol=1e-20)
    np.testing.assert_allclose(-np.diff(psi, axis=0), field['flux_mu'], rtol=1e-12, atol=1e-20)
    return psi


def volume_integrals(g, material, x):
    T = g.evaluate(x)
    H, f = material.H(T), material.liquid_fraction(T)
    row = {}
    for direction, name in [(1, 'plus'), (-1, 'minus')]:
        W = g.Wv * (g.muq * direction > 0.)
        np.testing.assert_allclose(W.sum(), g.volume / 2., rtol=1e-12)
        row['F_' + name] = 2. * np.sum(W*f) / g.volume
        row['E_' + name + '_J'] = 2.*pi*np.sum(W*H)
        row['T_' + name + '_K'] = 2. * np.sum(W*T) / g.volume
    row['F_gap'] = row['F_plus'] - row['F_minus']
    row['F_mean'] = .5*(row['F_plus'] + row['F_minus'])
    row['E_total_J'] = row['E_plus_J'] + row['E_minus_J']
    # Equal-volume partition resolving the pole-to-equator contrast
    # even when reflection symmetry suppresses cross-equatorial transport.
    for mask, name in [(np.abs(g.muq) > .5, 'polar'), (np.abs(g.muq) < .5, 'belt')]:
        W = g.Wv * mask
        np.testing.assert_allclose(W.sum(), g.volume / 2., rtol=1e-12)
        row['F_' + name] = 2. * np.sum(W*f) / g.volume
        row['E_' + name + '_J'] = 2.*pi*np.sum(W*H)
    np.testing.assert_allclose(.5*(row['F_polar'] + row['F_belt']), row['F_mean'],
                               rtol=0., atol=1.e-12)
    np.testing.assert_allclose(row['E_polar_J'] + row['E_belt_J'], row['E_total_J'],
                               rtol=0., atol=1.e-12)
    return row


def equator(g, material, x, psi, q):
    """Instantaneous postprocessed enthalpy flow from +mu to -mu, W."""
    k = g.nmu_elements//2
    require(g.mu_edges[k] == 0., 'Equator must be a mesh face')
    delta = np.diff(psi[:, k])
    require(abs(delta.sum()) < 1.e-20, 'Nonzero signed volume flux')
    xi, wi = np.polynomial.legendre.leggauss(q)
    lo, hi = g.r_edges[:-1, None], g.r_edges[1:, None]
    r = (lo+hi)/2 + (hi-lo)/2*xi
    w = (hi-lo)/2*wi
    Fmu = -2*r*delta[:, None]/(hi**2-lo**2)
    T = g.sample(x, r.ravel(), np.array([0.])).reshape(r.shape)
    return -2*pi*np.sum(w*material.H(T)*Fmu)


def moment(g, material, x, psi, reconstruct_fluxes):
    """Advection residual with continuous FE test v=z/R (W with 2*pi)."""
    Fr, Fmu = reconstruct_fluxes(g, np.diff(psi, axis=1), -np.diff(psi, axis=0))['advection']
    v = np.empty(g.ndof)
    v[g.index] = g.r[:, None]*g.mu[None, :]/g.radius
    _, vr, vmu = g.evaluate(v, gradients=True)
    np.testing.assert_allclose(vr, g.muq/g.radius, rtol=0., atol=1e-9)
    np.testing.assert_allclose(vmu, g.rq/g.radius, rtol=0., atol=1e-11)
    weight = g.weights*(Fr*vr+Fmu*vmu)
    require(abs(weight.sum()) < 1e-20, 'Constant enthalpy contribution')
    return -2*pi*np.sum(weight*material.H(g.evaluate(x)))


def main(results, output):
    from code.esl_fe.geometry import TensorSphere
    from code.esl_fe.materials import ZirconiumMaterial
    from code.esl_fe.flow_adapter import reconstruct_fluxes
    g = TensorSphere(quadrature=6)
    fine = TensorSphere(quadrature=12)
    m = ZirconiumMaterial()
    np.testing.assert_allclose(m.H(1800.), 0., atol=1.e-8)
    output.mkdir(parents=True, exist_ok=True)
    details, deltas, diagnostics, baselines = [], [], [], {}
    for dt, split, mode, case in CASES:
        folder = results / case
        cfg = json.loads((folder / 'configuration.json').read_text(encoding='utf-8'))
        params = dict(dt=dt*.001, split=split, power=6., radius=.001, quadrature=6,
                      p=2, nr_elements=16, nmu_elements=24, radial_grading=1.,
                      delta_T=10., emissivity=.3, waist_ratio=.8, initial_temperature=1800.)
        for key, value in params.items():
            require(cfg[key] == value, f'{case}: {key}')
        if mode == 'g0':
            require(cfg['effective_gravity_m_s2'] == 0., case)
        q = g.laser_flux(6., split, .8)
        power = [2*pi*np.sum(g.surface_weights*q*(g.surface_mu*s > 0.)) for s in (1, -1)]
        np.testing.assert_allclose(power, [6*split, 6*(1-split)], rtol=1e-12)
        with (folder / 'history.jsonl').open(encoding='utf-8') as handle:
            history = [json.loads(line) for line in handle]
        for t in TIMES:
            tag = dict(dt_ms=dt, a=split, model=mode, t_s=t)
            [record] = [r for r in history if abs(float(r['time'])-t) < 1.e-9]
            rel = f'{case}/field_t{t:.6f}.npz'
            with np.load(results / rel, allow_pickle=False) as src:
                x = src['x']
                active = mode != 'conduction' and record['flow_active']
                psi = streamfunction(src, active, (g.nr_elements + 1, g.nmu_elements + 1))
                require(abs(float(src['time'].item())-t) < 1.e-9, rel)
            vals = volume_integrals(g, m, x)
            high = volume_integrals(fine, m, x)
            ferror = vals['F_mean']-float(record['liquid_fraction'])
            eerror = vals['E_total_J']-float(record['energy'])
            require(abs(ferror) < 1.e-10 and abs(eerror) < 1.e-9, f'History mismatch: {case} at {t}')
            details.append(dict(**tag, input_plus_W=power[0], input_minus_W=power[1], **vals,
                                source=rel))
            baseline = (dt, split, t)
            if mode == 'conduction':
                baselines[baseline] = vals
            else:
                base = baselines[baseline]
                deltas.append(dict(**tag, **{'delta_'+k: vals[k]-base[k] for k in vals}))
            adv = {f'equator_q{n}_W': equator(g, m, x, psi, n) for n in (6, 24, 48)}
            diagnostics.append(dict(**tag, **adv,
                advection_residual_z_over_R_W=moment(g,m,x,psi,reconstruct_fluxes),
                mean_fraction_history_error=ferror, total_energy_history_error_J=eerror,
                max_half_F_abs_q12_minus_q6=max(abs(vals[k]-high[k]) for k in ('F_plus','F_minus')),
                max_half_E_abs_q12_minus_q6_J=max(abs(vals[k]-high[k]) for k in ('E_plus_J','E_minus_J')),
                max_band_F_abs_q12_minus_q6=max(abs(vals[k]-high[k]) for k in ('F_polar','F_belt')),
                max_band_E_abs_q12_minus_q6_J=max(abs(vals[k]-high[k]) for k in ('E_polar_J','E_belt_J'))))
    write_rows(output / 'hemispheres.csv', details)
    write_rows(output / 'paired_changes.csv', deltas)
    write_rows(output / 'transport_checks.csv', diagnostics)
    print(f'Checked {len(details)} temperature fields and {len(deltas)} matched comparisons.')



if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=root / 'results',
                        help='parent directory of the simulation folders')
    parser.add_argument('--output', type=Path, default=root / 'analysis',
                        help='directory for the output tables')
    args = parser.parse_args()
    main(args.results, args.output)
