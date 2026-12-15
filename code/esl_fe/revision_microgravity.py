"""Evaluate ideal microgravity with the same controlled, fixed-center model."""

import argparse
from dataclasses import dataclass
from functools import partial
import hashlib
from case_inputs import BASE
from pathlib import Path
from unittest.mock import patch

from . import coupled_campaign
from .revision_experiments import COUPLED


OUTPUT = coupled_campaign.ROOT / "results" / "revision_space"
CASES = {"a50_g0_dt4ms": 0.50, "a80_g0_dt4ms": 0.80}


@dataclass
class MicrogravityExperiment(coupled_campaign.CoupledExperiment):
    """Use zero effective gravity for the buoyancy body force."""

    effective_gravity_m_s2: float = 0.0


def run(case):
    config = BASE[COUPLED][1].copy()
    config.update(name=case, split=CASES[case], dt=0.004, save_snapshots=False)
    experiment = MicrogravityExperiment(**config)
    original_hashes = coupled_campaign.source_hashes

    def source_hashes():
        paths = (Path(__file__).resolve(),
                 Path(__file__).resolve().with_name("revision_experiments.py"))
        return {
            **original_hashes(),
            **{path.relative_to(coupled_campaign.ROOT).as_posix():
               hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        }

    # The existing adapter passes gravity through to the existing flow solver.
    # The prescribed geometry, tangential traction and continuum operators are unchanged.
    adapter = partial(coupled_campaign.FlowAdapter, gravity=experiment.effective_gravity_m_s2)
    with (patch.object(coupled_campaign, "FlowAdapter", adapter),
          patch.object(coupled_campaign, "RESULTS", OUTPUT),
          patch.object(coupled_campaign, "source_hashes", source_hashes)):
        return coupled_campaign.run_coupled(experiment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    summary = run(parser.parse_args().case)
    raise SystemExit(0 if summary["status"] == "COMPLETED_MELTING" else 1)
