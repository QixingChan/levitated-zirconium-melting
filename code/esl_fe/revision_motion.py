"""Conduction sensitivity to a prescribed transverse offset of the beam axes."""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import i0e

from . import campaign


ROOT = campaign.ROOT
OUTPUT = ROOT / 'results/revision_motion'
BASELINES = {
    16: 's3_Q2_16x24_a80_M0_r1',
    32: 's4_Q2_32x48_a80_M0',
}
CASES = {
    'd10_incident': (0.10, False),
    'd25_incident': (0.25, False),
    'd50_incident': (0.50, False),
    'd50_absorbed': (0.50, True),
}


def beam_profile(mu, offset, waist_ratio):
    """Azimuthal mean of the shifted Gaussian, before the incidence factor."""
    s = np.sqrt(np.maximum(0.0, 1.0 - mu**2))
    return np.exp(-2.0 * ((s - offset) / waist_ratio)**2) * i0e(
        4.0 * s * offset / waist_ratio**2
    )


def surface_flux(grid, power, split, waist_ratio, offset, fixed_absorbed):
    mu = grid.surface_mu
    weights = grid.surface_weights
    centered = beam_profile(mu, 0.0, waist_ratio)
    shifted = beam_profile(mu, offset, waist_ratio)
    reference = shifted if fixed_absorbed else centered
    positive = np.maximum(mu, 0.0)
    negative = np.maximum(-mu, 0.0)
    normalization_plus = np.sum(weights * reference * positive)
    normalization_minus = np.sum(weights * reference * negative)
    return power / (2.0 * np.pi) * shifted * (
        split * positive / normalization_plus
        + (1.0 - split) * negative / normalization_minus
    )


def check_profile(default_grid, offset, fixed_absorbed, configuration):
    mu = default_grid.surface_mu
    phi = (np.arange(256) + 0.5) * (2.0 * np.pi / 256.0)
    s = np.sqrt(np.maximum(0.0, 1.0 - mu**2))
    width = configuration.waist_ratio
    integrand = np.exp(
        -2.0 * (s[..., None]**2 + offset**2
                - 2.0 * s[..., None] * offset * np.cos(phi)) / width**2
    )
    np.testing.assert_allclose(beam_profile(mu, offset, width),
                               np.mean(integrand, axis=-1), rtol=1e-13, atol=1e-15)
    power, split = configuration.power, configuration.split
    baseline = default_grid.laser_flux(power, split, width)
    np.testing.assert_allclose(surface_flux(default_grid, power, split, width, 0.0, False),
                               baseline, rtol=1e-13, atol=1e-10)
    q = surface_flux(default_grid, power, split, width, offset, fixed_absorbed)
    weights = 2.0 * np.pi * default_grid.surface_weights
    total = np.sum(weights * q)
    north = np.sum(weights * q * (mu > 0.0))
    south = np.sum(weights * q * (mu < 0.0))
    np.testing.assert_allclose(north / total, split, rtol=1e-13)
    if fixed_absorbed:
        np.testing.assert_allclose(total, power, rtol=1e-13)
    return {
        'offset_over_radius': offset,
        'normalization': 'fixed_absorbed' if fixed_absorbed else 'fixed_beam_amplitudes',
        'absorbed_power_W': float(total),
        'north_absorbed_power_W': float(north),
        'south_absorbed_power_W': float(south),
        'area_weighted_relative_flux_l2': float(
            np.sqrt(np.sum(weights * (q - baseline)**2) / np.sum(weights * baseline**2))
        ),
    }


def load_configuration(nr):
    baseline = BASELINES[nr]
    from case_inputs import BASE
    return campaign.Experiment(**BASE[baseline][1])


def run_case(nr, case):
    offset, fixed_absorbed = CASES[case]
    configuration = load_configuration(nr)
    configuration.name = f'Q2_{nr}x{configuration.nmu_elements}_{case}'
    configuration.save_snapshots = False

    class OffsetSphere(campaign.TensorSphere):
        @lru_cache(maxsize=1)
        def laser_flux(self, power=6.0, split=0.5, waist_ratio=0.8):
            return surface_flux(self, power, split, waist_ratio, offset, fixed_absorbed)

    default_grid = campaign.TensorSphere(
        configuration.nr_elements, configuration.nmu_elements, configuration.p,
        configuration.radius, configuration.quadrature, configuration.radial_grading,
    )
    flux_metrics = check_profile(default_grid, offset, fixed_absorbed, configuration)
    source = Path(__file__)
    hashes = campaign.source_hashes()
    hashes[source.relative_to(ROOT).as_posix()] = hashlib.sha256(source.read_bytes()).hexdigest()
    with patch.object(campaign, 'TensorSphere', OffsetSphere), \
            patch.object(campaign, 'RESULTS', OUTPUT), \
            patch.object(campaign, 'source_hashes', return_value=hashes):
        summary = campaign.run_experiment(configuration)
    campaign.write_json(OUTPUT / configuration.name / 'incident_flux.json', flux_metrics)
    return summary['status'] == 'COMPLETED_MELTING'


def crossing(history, target):
    previous_time, previous_fraction = 0.0, 0.0
    for row in history:
        time, fraction = row['time'], row['liquid_fraction']
        if fraction >= target:
            weight = (target - previous_fraction) / (fraction - previous_fraction)
            return previous_time + weight * (time - previous_time)
        previous_time, previous_fraction = time, fraction
    return None


def digest_run(folder, metrics, nr, case):
    summary = json.loads((folder / 'summary.json').read_text(encoding='utf8'))
    with (folder / 'history.jsonl').open(encoding='utf8') as stream:
        rows = [json.loads(line) for line in stream]
    for row in rows:
        np.testing.assert_allclose(row['absorbed_power'], metrics['absorbed_power_W'], rtol=1e-13)
    return dict(nr=nr, nmu=summary['configuration']['nmu_elements'], case=case,
                status=summary['status'], **metrics, t50_s=crossing(rows, 0.5),
                t99_s=crossing(rows, 0.99),
                max_surface_temperature_K=max(row['max_surface_temperature'] for row in rows),
                max_surface_spread_K=max(row['surface_temperature_range'] for row in rows),
                peak_normalized_energy_defect=max(row['normalized_BDF_energy_balance'] for row in rows),
                last_fraction=rows[-1]['liquid_fraction'], rejected_steps=summary['rejected_steps'])


def summarize():
    results = []
    for nr, baseline in BASELINES.items():
        configuration = load_configuration(nr)
        grid = campaign.TensorSphere(nr, configuration.nmu_elements, configuration.p,
                                       configuration.radius, configuration.quadrature)
        flux = check_profile(grid, 0.0, False, configuration)
        results.append(digest_run(campaign.RESULTS / baseline, flux, nr, 'centered'))
        for case in CASES:
            folder = OUTPUT / f'Q2_{nr}x{configuration.nmu_elements}_{case}'
            if (folder / 'incident_flux.json').exists() and (folder / 'summary.json').exists():
                flux = json.loads((folder / 'incident_flux.json').read_text(encoding='utf8'))
                results.append(digest_run(folder, flux, nr, case))
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with (OUTPUT / 'summary.csv').open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nr', choices=BASELINES, type=int, default=16)
    parser.add_argument('--case', choices=CASES)
    parser.add_argument('--summarize', action='store_true')
    args = parser.parse_args()
    if args.summarize:
        summarize()
    elif args.case is None:
        parser.error('supply --case or --summarize')
    else:
        raise SystemExit(0 if run_case(args.nr, args.case) else 2)
