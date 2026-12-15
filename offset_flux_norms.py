"""Quantify the azimuthal flux component omitted by axisymmetric offset calculations.
The calculation evaluates surface fluxes only. It makes no 3D temperature prediction.
"""
import argparse
from pathlib import Path
import csv
import numpy as np
from numpy.polynomial.legendre import leggauss


def evaluate(offset, renormalize, order=96):
    # R = 1, d = offset, w0/R = 0.8. Integrate one hemisphere. All ratios
    # cancel the common beam amplitudes, area factor, and split weighting.
    x, w = leggauss(order)
    mu, w = (1+x)/2, w/2
    s = np.sqrt(1.-mu**2)
    w2 = .8**2
    base = mu*np.exp(-2*s**2/w2)
    k = 4*s*offset/w2
    unscaled = mu*np.exp(-2*(s**2+offset**2)/w2)
    fac = (w @ base)/(w @ (unscaled*np.i0(k))) if renormalize else 1.
    g = fac*unscaled
    mean = g*np.i0(k)
    variance = g*g*(np.i0(2*k)-np.i0(k)**2)
    base_norm2 = w @ (base**2)
    avg = np.sqrt((w @ (mean-base)**2)/base_norm2)
    omitted = np.sqrt((w @ variance)/base_norm2)
    full = np.hypot(avg,omitted)
    # Cross-check the decomposition by direct integration, including azimuth.
    phi = 2*np.pi*(np.arange(256)+.5)/256
    direct = g[:,None]*np.exp(k[:,None]*np.cos(phi))
    norm_direct = np.sqrt(w @ np.mean((direct-base[:,None])**2,axis=1)/base_norm2)
    np.testing.assert_allclose(norm_direct,full,rtol=1e-12)
    return dict(d_over_R=offset,rescale=int(renormalize),absorbed_W=6*(w @ mean)/(w @ base),
                relative_L2_mean_change=avg,relative_L2_omitted=omitted,relative_L2_total_change=full)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent / 'analysis',
                        help='directory for offset_flux_norms.csv')
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for d,rescale in [(.1,False),(.25,False),(.50,False),(.50,True)]:
        row = evaluate(d,rescale)
        control = evaluate(d,rescale,48)
        np.testing.assert_allclose(list(row.values()),list(control.values()),rtol=1e-12)
        rows.append(row)
    with (output / 'offset_flux_norms.csv').open('w', encoding='utf8', newline='') as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
