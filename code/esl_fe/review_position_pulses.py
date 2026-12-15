"""Counterfactual transverse motion at the mean absolute error scales of Lu et al., Table 3.
Constructed pulses matching signed extrema and mean absolute error.
"""
from dataclasses import dataclass
import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch
import numpy as np
from . import campaign
from .revision_motion import surface_flux,check_profile

STATS={'pid':(.1879,.690),'tuned':(.0685,.296),'rbf':(.0416,.185)}
NEG={'pid':.430,'tuned':.143,'rbf':.140}
CASES={f'{kind}_pulses':(kind,1) for kind in STATS}

@dataclass
class MotionRun(campaign.Experiment):
    save_snapshots:bool=False
    allow_step_rejection:bool=False
    split:float=.8
    dt:float=.002
    frequency_Hz:float=1.
    mean_abs_transverse_mm:float=.0416
    positive_peak_mm:float=0.
    negative_peak_mm:float=0.

def run(name):
    kind,nu=CASES[name]
    mean,peak=STATS[kind]
    cfg=MotionRun(name=name,frequency_Hz=nu,mean_abs_transverse_mm=mean)
    cfg.positive_peak_mm=peak
    cfg.negative_peak_mm=-NEG[kind]
    a,b=mean/peak,mean/NEG[kind]
    assert 0 < a+b < 1
    class Beam(campaign.TensorSphere):
        calls=0
        def laser_flux(self,power,split,waist_ratio):
            self.calls+=1
            t=self.calls*cfg.dt
            u=(nu*t)%1.
            x=0.
            if u<a:
                x=peak*np.sin(np.pi*u/a)**2
            elif u<a+b:
                x=-NEG[kind]*np.sin(np.pi*(u-a)/b)**2
            d=abs(x)*.001/cfg.radius
            return surface_flux(self,power,split,waist_ratio,d,False)
    grid=campaign.TensorSphere(cfg.nr_elements,cfg.nmu_elements,cfg.p,cfg.radius,cfg.quadrature,cfg.radial_grading)
    check_profile(grid,peak*.001/cfg.radius,False,cfg)
    hashes=campaign.source_hashes()
    path=Path(__file__).resolve()
    for f in [path,path.with_name('revision_motion.py')]:
        hashes[f.relative_to(campaign.ROOT).as_posix()]=hashlib.sha256(f.read_bytes()).hexdigest()
    dest=campaign.ROOT/'results/review_observables'
    with patch.multiple(campaign,RESULTS=dest,TensorSphere=Beam,source_hashes=lambda:dict(hashes)):
        info=campaign.run_experiment(cfg)
    assert info['status']=='COMPLETED_MELTING' and info['configuration']==vars(cfg)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',choices=CASES)
    run(parser.parse_args().case)
