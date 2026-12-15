"""Finite-element comparisons with published Zr thermal records.
Run as python -B -m code.esl_fe.review_observables CASE from the package root.
"""
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch
from . import campaign

CASES={}
for n in (16,32):
    common=dict(nr_elements=n,nmu_elements=n*3//2,dt=.002 if n==16 else .001,
                radius=.001,stop_fraction=1.1,save_snapshots=False,sample_times=[],
                allow_step_rejection=False)
    CASES[f'cool2mm_Q2_{n}']=dict(common,initial_temperature=2200.,power=0.,end_time=.16)
    for a in (50,80):
        # Cezairliyan & Righini, Table 3. Frozen at the midpoint of 1900--2050 K.
        CASES[f'solid_a{a}_Q2_{n}']=dict(common,initial_temperature=1800.,power=6.,
               split=a/100,emissivity=.2031+6.362e-5*1975,end_time=.92)

def run(name):
    path=Path(__file__).resolve()
    hashes=campaign.source_hashes()
    hashes[path.relative_to(campaign.ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    run=campaign.Experiment(name=name,**CASES[name])
    dest=campaign.ROOT/'results/review_observables'
    with patch.multiple(campaign,RESULTS=dest,source_hashes=lambda:dict(hashes)):
        info=campaign.run_experiment(run)
    assert info['status']=='END_TIME_REACHED' and info['configuration']==vars(run)
if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('case',choices=CASES)
    run(arg.parse_args().case)
