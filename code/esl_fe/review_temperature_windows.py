"""Published optical inputs applied to the opposed-beam model, without a fit.
Wang et al. (2025), p. 1523 and Fig. 9. The recorded laser output is rounded
to 25.6 W. The full-interception and centered Gaussian scenarios bracket
two specified optical assumptions, not the uncertainty of the experiment.
"""
from . import campaign as c
import hashlib, math, argparse
from pathlib import Path
from unittest.mock import patch
from dataclasses import dataclass

@dataclass
class Trial(c.Experiment):
    incident_output_W: float=25.6
    assumed_absorptivity: float=.25
    interception: float=1.
    emissivity: float=.32
    dt: float=.002
    allow_step_rejection: bool=False
    save_snapshots: bool=False
    stop_fraction: float=1.01  # use fixed observation windows for temperature crossings
    end_time: float=5.5

WINDOW={'full_50':4.64,'full_80':4.30,'disk_50':5.50,'disk_80':5.20}
CASES={}
for scenario,f in [('full',1.), ('disk',1.-math.exp(-2/.8**2))]:
    for a in [50,80]:
        key=f'{scenario}_{a}'
        CASES[key]=Trial(name=key,end_time=WINDOW[key],power=25.6*.25*f,interception=f,split=a/100)
def run(name):
    code=Path(__file__).resolve()
    sources=c.source_hashes()
    sources[code.relative_to(c.ROOT).as_posix()]=hashlib.sha256(code.read_bytes()).hexdigest()
    with patch.multiple(c,RESULTS=c.ROOT/'results/review_temperature_windows',source_hashes=lambda:dict(sources)):
        state=c.run_experiment(CASES[name])
    assert state['status']=='END_TIME_REACHED',state['status']
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name',choices=CASES)
    run(parser.parse_args().name)
