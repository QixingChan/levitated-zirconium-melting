"""Matched 50:50 counterparts of the nine prescribed 80:20 displacements.
Use the same driver to evaluate the offsets at exactly the same time levels.
"""
from . import campaign as c
from . import review_position_scale as sine, review_position_pulses as pulse
from pathlib import Path
import hashlib, argparse
from unittest.mock import patch
from functools import partial

CASES={k:m for m in (sine,pulse) for k in m.CASES}
def run(name):
    module=CASES[name]
    driver=Path(__file__).resolve()
    digest=hashlib.sha256(driver.read_bytes()).hexdigest()
    solver=c.run_experiment
    def paired(cfg):
        assert cfg.split==.5 and cfg.name==name
        hashes=c.source_hashes()
        hashes[driver.relative_to(c.ROOT).as_posix()]=digest
        with patch.multiple(c,RESULTS=c.ROOT/'results/review_motion_pairs',source_hashes=lambda:dict(hashes)):
            return solver(cfg)
    with patch.object(module,'MotionRun',partial(module.MotionRun,split=.5)),patch.object(c,'run_experiment',paired):
        module.run(name)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=CASES)
    run(parser.parse_args().name)
