"""Area RMS of the surface temperature gradient for the 4 ms conduction and zero-gravity Q2 cases."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


CASES = [
    (.5, 'conduction', 'revision_space/a50_conduction_dt4ms'),
    (.5, 'g0', 'revision_space/a50_g0_dt4ms'),
    (.8, 'conduction', 'revision_20261208/irradiation_material_flow/a80_dt4ms'),
    (.8, 'g0', 'revision_space/a80_g0_dt4ms'),
]


def gauss(g, x, n):
    """Surface integral divided by 4 pi R^2, then square root, in K/mm."""
    xi, wi = np.polynomial.legendre.leggauss(n)
    lo, hi = g.mu_edges[:-1, None], g.mu_edges[1:, None]
    mu = .5*(hi+lo) + .5*(hi-lo)*xi
    weights = .5*(hi-lo)*wi
    dT = g.sample(x, [g.radius], mu.ravel(), derivative='mu').reshape(mu.shape)
    return np.sqrt(.5*np.sum(weights*(1.-mu**2)*dT**2))/(1000.*g.radius)


def analytic(g, x):
    """Integrate (1-mu^2)*(dT/dmu)^2 from the three local Q2 nodal values."""
    left, mid, right = x[g.surface_dofs].T
    c = (g.mu_edges[1:] + g.mu_edges[:-1])/2.
    h = np.diff(g.mu_edges)/2.
    # Set y=mu-c, so T(y)=mid+b*y+a*y^2. The odd terms integrate to zero.
    b = (right-left)/(2*h)
    a = ((left-mid)+(right-mid))/(2*h*h)
    d0 = (1.-c*c)*b*b
    d2 = 4*(1.-c*c)*a*a - 8*c*a*b - b*b
    d4 = -4*a*a
    return np.sqrt(np.sum(h*d0 + h**3*d2/3. + h**5*d4/5.))/(1000.*g.radius)


def main(results, output):
    from code.esl_fe.geometry import TensorSphere
    g = TensorSphere(quadrature=6)
    # The trace T = mu has a known area RMS gradient.
    probe = np.zeros(g.ndof)
    probe[g.index[-1]] = g.mu
    exact = np.sqrt(2./3.)/(1000.*g.radius)
    np.testing.assert_allclose([gauss(g, probe, 3), analytic(g, probe)], exact,
                               rtol=1e-12, atol=0.)
    rows = []
    for split, mode, case in CASES:
        folder = results / case
        cfg = json.loads((folder / 'configuration.json').read_text(encoding='utf-8'))
        checks = dict(power=6., split=split, waist_ratio=.8, dt=.004, p=2,
                      nr_elements=16, nmu_elements=24, radius=.001,
                      radial_grading=1., quadrature=6, delta_T=10., emissivity=.3)
        if mode == 'g0':
            checks['effective_gravity_m_s2'] = 0.
        for key, value in checks.items():
            if cfg[key] != value:
                raise ValueError(f'{case}: {key} differs from {value}')
        with (folder / 'history.jsonl').open(encoding='utf-8') as handle:
            history = [json.loads(line) for line in handle]
        for time in [1., 3., 4.5]:
            rel = f'{case}/field_t{time:.6f}.npz'
            with np.load(results / rel, allow_pickle=False) as field:
                x = field['x']
                np.testing.assert_allclose(field['time'], time, rtol=0., atol=1.e-9)
            [entry] = [r for r in history if abs(float(r['time'])-time)<1.e-9]
            q3, q6, q12 = [gauss(g, x, n) for n in (3, 6, 12)]
            value = analytic(g, x)
            np.testing.assert_allclose([q3, q6, q12], value, rtol=0., atol=1.e-9)
            rows.append(dict(a=split, model=mode, dt_ms=4, t_s=time,
                             rms_K_per_mm=q6, q3_K_per_mm=q3, q12_K_per_mm=q12,
                             analytic_K_per_mm=value,
                             surface_range_K=float(entry['surface_temperature_range']),
                             liquid_fraction=float(entry['liquid_fraction']), source=rel))
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'surface_gradient.csv').open('w', encoding='utf-8', newline='') as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(f'Checked {len(rows)} surface traces against exact element integrals.')



if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=root / 'results',
                        help='parent directory of the simulation folders')
    parser.add_argument('--output', type=Path, default=root / 'analysis',
                        help='directory for the output tables')
    args = parser.parse_args()
    main(args.results, args.output)
