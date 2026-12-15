"""Pair uniform-temperature starts and a lower absorbed-power scenario at fixed 4 ms."""
from dataclasses import replace
from pathlib import Path
import argparse, hashlib
from unittest.mock import patch
from . import campaign as heat

CASES={f"{group}{split}":(split/100,initial,watts)
       for group,initial,watts in [("uniform",1900.,6.),("scale",1800.,5.7)]
       for split in (50,80)}

def run(name):
    split,initial,watts=CASES[name]
    cfg=heat.Experiment(name=name,split=split,initial_temperature=initial,power=watts,
                        dt=.004,save_snapshots=False,allow_step_rejection=False)
    file=Path(__file__).resolve()
    hashes=heat.source_hashes()
    hashes[file.relative_to(heat.ROOT).as_posix()]=hashlib.sha256(file.read_bytes()).hexdigest()
    with patch.multiple(heat,RESULTS=heat.ROOT/'results/revision_20261212',source_hashes=lambda:hashes.copy()):
        return heat.run_experiment(cfg)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=CASES)
    result=run(parser.parse_args().name)
    raise SystemExit(0 if result["status"]=="COMPLETED_MELTING" else 1)
