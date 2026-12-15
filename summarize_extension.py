"""Summarize the heating, fusion enthalpy, beam width and sinusoidal displacement cases."""
from pathlib import Path
import json
import csv
import argparse

import numpy as np


def read_rows(d):
    with (d / 'history.jsonl').open(encoding='utf8') as stream:
        return [json.loads(line) for line in stream]


def get(d):
    c=json.loads((d/'configuration.json').read_text())
    s=json.loads((d/'summary.json').read_text())
    assert s['status']=='COMPLETED_MELTING' and s['configuration']==c and s.get('rejected_steps',0)==0
    rows=read_rows(d)
    arr=lambda key: np.array([float(r[key]) for r in rows])
    t=arr('time')
    assert len(t)==s['steps']
    np.testing.assert_allclose(t,np.arange(1,len(t)+1)*c['dt'],atol=1e-11)
    T=arr('mean_surface_temperature')
    F=arr('liquid_fraction')
    assert F[-1]>=0.999 and F[:-1].max()<0.999
    h=c.get('latent_kJ_per_mol',20.92)
    np.testing.assert_allclose(arr('latent_energy'),4*np.pi*c['radius']**3/3*6100*h*1000/.091224*F,rtol=1e-12,atol=1e-13)
    if 'effective_gravity_m_s2' in c:
        gv=[float(r.get('flow_diagnostics',{}).get('gravity_m_s2',r.get('gravity_m_s2','nan'))) for r in rows if float(r['maximum_velocity'])>0]
        assert len(gv)>0 and not any(gv)
    p=arr('absorbed_power')
    if c.get('frequency_Hz',0):
        # Independent quadrature of the displaced incident Gaussian on a disk.
        x,w=np.polynomial.legendre.leggauss(64)
        r=(x+1)/2
        weight=r*w
        drel=c['amplitude_over_R']*np.abs(np.sin(2*np.pi*c['frequency_Hz']*t[:,None]))
        a=2/c['waist_ratio']**2
        rel=(np.exp(-a*(r**2+drel**2))*np.i0(2*a*r*drel))@weight / (np.exp(-a*r**2)@weight)
        np.testing.assert_allclose(p,c['power']*rel,rtol=1e-10)
    else:
        np.testing.assert_allclose(p,c['power'],rtol=1e-12)
    def crossing(v,u,initial):
        mask=np.where(v>=u)[0]
        if not len(mask):return None
        if initial==u:return 0.
        i=mask[0]
        assert i>0
        return t[i-1]+(t[i]-t[i-1])*(u-v[i-1])/(v[i]-v[i-1])
    t99=crossing(F,.99,0.)
    t1900,t2050,t2140=[crossing(T,u,c['initial_temperature']) for u in (1900.,2050.,2140.)]
    return dict(name=d.name,steps=len(rows),dt=c['dt'],split=c['split'],L_kJ_mol=h,width=c['waist_ratio'],
                t50_s=crossing(F,.5,0.),t90_s=crossing(F,.9,0.),t99_s=t99,
                t1900_s=t1900,first_interval_s=t2050-t1900,
                second_interval_s=None if t2140 is None else t2140-t2050,
                duration_from_2050_to_stop_s=t[-1]-t2050,stop_time_s=t[-1],max_mean_surface_K=max(T),
                time_from_1900_to_t99_s=t99-t1900,peak_surface_K=max(arr('max_surface_temperature')),
                peak_spread_K=max(arr('surface_temperature_range')),spread_3s_K=np.interp(3.,t,arr('surface_temperature_range')),
                mean_power_first_1s_W=np.mean(p[t<1.00001]),min_power_W=min(p),max_power_W=max(p),
                max_normalized_balance=max(arr('normalized_BDF_energy_balance')))


def main(results, output):
    folder = results / 'revision_20261212'
    data = [get(d.parent) for d in sorted(folder.glob('*/summary.json'))]
    if not data:
        raise FileNotFoundError(f'No completed extension cases found in {folder}')
    output.mkdir(exist_ok=True, parents=True)
    with (output / 'extended.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print('Recomputed',len(data),'histories and',sum(r['steps'] for r in data),'accepted steps.')
    for r in data:
        print('{name:16s} t99 {t99_s:.7f}  spread {peak_spread_K:.5f}  mean power {mean_power_first_1s_W:.6f}  1900-2050 {first_interval_s:.6f}  2050-2140'.format(**r),r['second_interval_s'])


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=root / 'results',
                        help='parent directory of the simulation folders')
    parser.add_argument('--output', type=Path, default=root / 'analysis',
                        help='directory for the output tables')
    args = parser.parse_args()
    main(args.results, args.output)
