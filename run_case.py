"""Run one zirconium case, or run the full set in separate processes.

Linux with Python 3.12, NumPy and SciPy. The M2 solver uses petsc4py with
Hypre. Coupled cases also use DOLFINx, Basix, UFL, mpi4py and Gmsh.
For single-process timings set OMP_NUM_THREADS, MKL_NUM_THREADS and
OPENBLAS_NUM_THREADS to 1. Run from the repository root.

    python run_case.py --list
    python run_case.py s4_Q2_32x48_a50_M0
    python run_case.py review_motion_pairs/tuned_pulses
    python run_case.py --all
"""
import argparse
from copy import deepcopy
import importlib
import json
from pathlib import Path
import subprocess
import sys

from case_inputs import BASE, DRIVERS

ROOT = Path(__file__).resolve().parent
FOLDERS = {
    'review_extension': 'revision_20261212',
    'review_heating': 'revision_20261212',
    'review_observables': 'review_observables',
    'review_position_scale': 'review_observables',
    'review_position_pulses': 'review_observables',
    'review_motion_pairs': 'review_motion_pairs',
    'review_temperature_windows': 'review_temperature_windows',
}
CASES = {name: ROOT / folder / name for name, (folder, _) in BASE.items()}
for driver, names in DRIVERS.items():
    for label in names:
        CASES[f'{driver}/{label}'] = ROOT / 'results' / FOLDERS[driver] / label


def solve(key):
    from code.esl_fe import campaign
    target = CASES[key]
    if target.exists():
        raise FileExistsError(f'Case directory already exists: {target}')
    if key in BASE:
        _, cfg = deepcopy(BASE[key])
        if key.startswith('Q2_'):
            from code.esl_fe import revision_motion
            revision_motion.run_case(cfg['nr_elements'], key.split('_', 2)[2])
        elif 'effective_gravity_m_s2' in cfg:
            from code.esl_fe import revision_microgravity
            revision_microgravity.run(key)
        elif 'flow_mesh_n' in cfg:
            from code.esl_fe import coupled_campaign as flow
            flow.RESULTS = target.parent
            flow.run_coupled(flow.CoupledExperiment(**cfg))
        elif 'latent_heat_kJ_mol' in cfg:
            from code.esl_fe import revision_experiments
            revision_experiments.run(key)
        else:
            campaign.RESULTS = target.parent
            campaign.run_experiment(campaign.Experiment(**cfg))
    else:
        module, name = key.split('/')
        importlib.import_module('code.esl_fe.' + module).run(name)
    summary = json.loads((target / 'summary.json').read_text(encoding='utf8'))
    if key in BASE and summary['configuration'] != BASE[key][1]:
        raise ValueError(f'Case input mismatch: {key}')
    timed = key.startswith(('flight_cooling_', 'review_observables/', 'review_temperature_windows/'))
    expected = 'END_TIME_REACHED' if timed else 'COMPLETED_MELTING'
    if summary['status'] != expected:
        raise RuntimeError(f"{key}: {summary['status']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('case', nargs='?', help='case identifier from --list')
    choice.add_argument('--list', action='store_true', help='print available cases')
    choice.add_argument('--all', action='store_true', help='run all cases, starting with an empty results tree')
    args = parser.parse_args()
    if args.list:
        print(*CASES, sep='\n')
    elif args.all:
        for target in CASES.values():
            if target.exists():
                parser.error(f'Case directory already exists: {target}')
        for key in CASES:
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), key], check=True)
    elif args.case in CASES:
        solve(args.case)
    else:
        parser.error('Unknown case. Use --list for the case identifiers.')


if __name__ == '__main__':
    main()
