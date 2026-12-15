"""Compare solid heating, liquid cooling and prescribed motion at the 80:20 split.

Run the centered base80 case as a reference for any displacement histories.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


# Lu et al., Table 3, heating. Mean absolute error and signed extreme magnitudes in mm.
scales={'pid':(.1879,.690,.430),'tuned':(.0685,.296,.143),'rbf':(.0416,.185,.140)}


def power(x):
    # Independent integral over the projected disk. x is displacement / radius.
    z,w=np.polynomial.legendre.leggauss(64)
    r=(z+1)/2
    x=np.atleast_1d(x)[:,None]
    a=2/.8**2
    return 6*(np.exp(-a*(r*r+x*x))*np.i0(2*a*r*x))@(r*w)/np.dot(np.exp(-a*r*r),r*w)


def offset(k,t):
    tag,wave=k.split('_')
    m,pos,neg=scales[tag]
    if wave!='pulses':
        f=int(wave[0])
        return (np.pi/2)*m*np.sin(2*np.pi*f*t)
    x,y=m/pos,m/neg
    v=t%1
    return np.where(v<x,pos*np.sin(np.pi*v/x)**2,np.where(v<x+y,-neg*np.sin(np.pi*(v-x)/y)**2,0))


def save(name,rows):
    with name.open('w',newline='') as fh:
        dw=csv.DictWriter(fh,fieldnames=list(rows[0]))
        dw.writeheader()
        dw.writerows(rows)


def load(p):
    return json.loads(p.read_text(encoding='utf8'))


def read_history(folder):
    """Read the run input and accepted steps, checking the final step count."""
    cfg = load(folder / 'configuration.json')
    summary = load(folder / 'summary.json')
    with (folder / 'history.jsonl').open(encoding='utf8') as f:
        data = [json.loads(line) for line in f]
    if cfg != summary['configuration'] or len(data) != summary['steps'] or not data:
        raise ValueError(f'Inconsistent run in {folder}')
    return cfg, data, summary


def centered_time(results, split):
    folder = results / 'revision_20261212' / f'base{split}'
    cfg, data, summary = read_history(folder)
    assert cfg['split'] == split / 100 and cfg['dt'] == .002 and cfg['power'] == 6.
    assert summary['status'] == 'COMPLETED_MELTING'
    t = np.array([r['time'] for r in data])
    f = np.array([r['liquid_fraction'] for r in data])
    return cross(t, f, .99)


def cross(t,v,level):
    j=np.flatnonzero((v[:-1]<level)&(v[1:]>=level))[0]
    return t[j]+(level-v[j])*(t[j+1]-t[j])/(v[j+1]-v[j])


def row(p,ref):
    cfg, data, s = read_history(p)
    assert not s.get('rejected_steps',0)
    def get(k):return np.array([float(x[k]) for x in data])
    t=get('time')
    np.testing.assert_allclose(t,cfg['dt']*np.arange(1,len(t)+1),rtol=0,atol=2e-11)
    temp=get('mean_surface_temperature')
    liquid=get('liquid_fraction')
    P=get('absorbed_power')
    values=dict(name=p.name,steps=len(t),step_s=cfg['dt'],emissivity=cfg['emissivity'],
        interval_s='',t99_s='',delay_s='',first_second_W='',first_second_mae_mm='',
        max_balance=max(get('normalized_BDF_energy_balance')))
    if p.name.startswith('cool'):
        assert s['status']=='END_TIME_REACHED' and cfg['radius']==.001 and cfg['initial_temperature']==2200.
        np.testing.assert_allclose(P,0.)
        dt=cross(np.r_[0,t],-np.r_[2200,temp],-2140)
        assert min(liquid[t<=dt])>1-1e-12
        values.update(interval_s=dt)
    elif p.name.startswith('solid'):
        assert s['status']=='END_TIME_REACHED' and abs(cfg['emissivity']-.3287495)<1e-12
        np.testing.assert_allclose(P,6.)
        assert max(liquid)<1e-12
        values.update(interval_s=cross(t,temp,2050)-cross(t,temp,1900))
    else:
        assert s['status']=='COMPLETED_MELTING' and cfg['split']==.8 and cfg['radius']==.001
        x=offset(p.name,t)
        np.testing.assert_allclose(power(abs(x)),P,rtol=2e-12)
        one=t<=1+1e-9
        mae=np.mean(abs(x[one]))
        assert abs(mae-scales[p.name.split('_')[0]][0])<7e-5
        t99=cross(t,liquid,.99)
        values.update(t99_s=t99,delay_s=t99-ref,first_second_W=P[one].mean(),first_second_mae_mm=mae)
    return values


def main(results, folder):
    src = results / 'review_observables'
    files = sorted(src.glob('*/summary.json'))
    if not files:
        raise FileNotFoundError(f'No completed comparison cases found in {src}')
    moving = any(not f.parent.name.startswith(('cool', 'solid')) for f in files)
    ref = centered_time(results, 80) if moving else None
    rows = [row(f.parent, ref) for f in files]
    folder.mkdir(parents=True, exist_ok=True)
    save(folder/'observables.csv',rows)
    for r in rows:print(r['name'],r['interval_s'],r['t99_s'],r['delay_s'],r['first_second_W'])
    print('Runs',len(rows),'steps',sum(r['steps'] for r in rows))
    T=1975.
    q=T/1000
    cp=22.00069+2.211893*q+.410633*q**2+.705368*q**3+2.927135/q**2
    exp_cp=36.65-1.435e-2*T+6.624e-6*T**2
    print('Solid at 1975 K: model Cp, pulse Cp, total emittance',cp,exp_cp,.2031+6.362e-5*T)
    P=4*np.pi*.001**2*.3*5.670374419e-8*(2173**4-300**4)
    print('2173 K loss, W and output fractions at 21 and 19 W',P,P/21,P/19)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=root / 'results',
                        help='parent directory of the simulation folders')
    parser.add_argument('--output', type=Path, default=root / 'analysis',
                        help='directory for the output tables')
    args = parser.parse_args()
    main(args.results, args.output)
