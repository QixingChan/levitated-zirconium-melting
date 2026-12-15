"""Matched fusion-enthalpy, beam-width and prescribed displacement calculations.
Run in separate processes, one case per invocation, from the numerical package root.
"""
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from unittest.mock import patch
import argparse
import hashlib
import numpy as np
from . import campaign as heat
from .revision_motion import surface_flux, check_profile

OUT = heat.ROOT / "results/revision_20261212"
CASES = {}
for a in (50,80):
    for label,h in (("low",14.62),("high",27.22)):
        for mode in ("flow","heat"):
            CASES[f"{mode}{a}_{label}"] = dict(split=a/100,latent_kJ_per_mol=h,coupled=mode=="flow")
for a in (50,65,80):
    CASES[f"wide{a}"] = dict(split=a/100,waist_ratio=1.0,dt=0.002)
    CASES[f"base{a}"] = dict(split=a/100,waist_ratio=0.8,dt=0.002)
for f in (1,5):
    for dt in (2,4):
        CASES[f"sway{f}_{dt}ms"] = dict(split=.8,amplitude_over_R=.10,frequency_Hz=f,dt=dt*.001)

@dataclass
class Run(heat.Experiment):
    dt: float = 0.004
    save_snapshots: bool = False
    allow_step_rejection: bool = False
    latent_kJ_per_mol: float = 20.92
    amplitude_over_R: float = 0.
    frequency_Hz: float = 0.

def run(name):
    options=CASES[name].copy()
    flow=options.pop("coupled",False)
    if flow:
        from . import coupled_campaign as engine
        @dataclass
        class FlowRun(engine.CoupledExperiment):
            dt: float = 0.004
            save_snapshots: bool = False
            latent_kJ_per_mol: float = 20.92
            effective_gravity_m_s2: float = 0.
        cfg=FlowRun(name=name,**options)
    else:
        engine=heat
        cfg=Run(name=name,**options)
    class Material(heat.ZirconiumMaterial):
        L=1000.*cfg.latent_kJ_per_mol/heat.ZirconiumMaterial.M
    file=Path(__file__).resolve()
    hashes=engine.source_hashes()
    for path in (file,file.with_name('revision_motion.py')):
        hashes[path.relative_to(heat.ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    params=dict(RESULTS=OUT,ZirconiumMaterial=Material,source_hashes=lambda:hashes.copy())
    if flow:
        params["FlowAdapter"]=partial(engine.FlowAdapter,gravity=cfg.effective_gravity_m_s2)
    elif cfg.frequency_Hz:
        assert not cfg.allow_step_rejection and abs(round(cfg.end_time/cfg.dt)*cfg.dt-cfg.end_time)<1e-12
        # The fixed-step driver evaluates the incident flux once per step, at the new time.
        # The final fractional step is never used by these runs.
        class MovingBeam(heat.TensorSphere):
            count=0
            def laser_flux(self,power,split,waist_ratio):
                self.count+=1
                tau=self.count*cfg.dt
                offset=cfg.amplitude_over_R*abs(np.sin(2*np.pi*cfg.frequency_Hz*tau))
                return surface_flux(self,power,split,waist_ratio,offset,False)
        g=heat.TensorSphere(cfg.nr_elements,cfg.nmu_elements,cfg.p,cfg.radius,cfg.quadrature,cfg.radial_grading)
        for off in (0.,.05,.10):
            check_profile(g,off,False,cfg)
        params["TensorSphere"]=MovingBeam
    with patch.multiple(engine,**params):
        return engine.run_coupled(cfg) if flow else engine.run_experiment(cfg)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name",choices=CASES)
    result=run(parser.parse_args().name)
    raise SystemExit(0 if result["status"]=="COMPLETED_MELTING" else 1)
