"""Vary the beam split and zirconium enthalpy of fusion."""

import argparse
from dataclasses import dataclass
import hashlib
from case_inputs import BASE
from pathlib import Path

from . import campaign


OUTPUT = campaign.ROOT / "results" / "revision_20261208" / "irradiation_material_flow"
THERMAL = "s3_Q2_16x24_a50_M0_r1"
FINE_THERMAL = "s4_Q2_32x48_a80_M0"
COUPLED = "s5_coupled_Q2_16x24_flow16_M0_iofix1"

THERMAL_CASES = {
    "a65_fine": (FINE_THERMAL, 0.65, 20.92),
    "a50_Llow": (THERMAL, 0.50, 14.62),
    "a50_Lhigh": (THERMAL, 0.50, 27.22),
    "a80_Llow": (THERMAL, 0.80, 14.62),
    "a80_Lhigh": (THERMAL, 0.80, 27.22),
}


@dataclass
class MaterialExperiment(campaign.Experiment):
    latent_heat_kJ_mol: float = 20.92


def configuration(original, name, split):
    config = BASE[original][1].copy()
    config.update(name=name, split=split, save_snapshots=False)
    return config


def run(name):
    original_source_hashes = campaign.source_hashes
    filename = Path(__file__).resolve()

    def revision_source_hashes():
        return {
            **original_source_hashes(),
            filename.relative_to(campaign.ROOT).as_posix(): hashlib.sha256(filename.read_bytes()).hexdigest(),
        }

    campaign.source_hashes = revision_source_hashes
    campaign.RESULTS = OUTPUT
    if name == "a80_coupled":
        from . import coupled_campaign

        coupled_campaign.RESULTS = OUTPUT
        return coupled_campaign.run_coupled(
            coupled_campaign.CoupledExperiment(**configuration(COUPLED, name, 0.80))
        )

    original, split, latent_heat = THERMAL_CASES[name]
    original_material = campaign.ZirconiumMaterial

    class PerturbedZirconium(original_material):
        # Both enthalpy and its derivative use this material class attribute.
        L = 1000.0 * latent_heat / original_material.M

    campaign.ZirconiumMaterial = PerturbedZirconium
    return campaign.run_experiment(
        MaterialExperiment(**configuration(original, name, split), latent_heat_kJ_mol=latent_heat)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=(*THERMAL_CASES, "a80_coupled"))
    summary = run(parser.parse_args().case)
    raise SystemExit(0 if summary["status"] == "COMPLETED_MELTING" else 1)
