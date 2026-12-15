"""Energy partition, phase-restricted scales and fixed-time spreads, recalculated from accepted steps.

The enthalpy reference is the initial solid at 1800 K. All cases here use the nominal latent heat and a 10 K band.
For the first upward F_l=0.99 crossing, the same interpolation weights apply to time and all energy components.
The comparisons use coupled minus conduction. No temperature or time is fitted to measurements.
"""
from pathlib import Path
from math import pi, isclose
import json
import csv
import argparse

LATENT_J = (4 * pi / 3) * .001**3 * 6100 * 20920 / .091224
COLUMNS = ('step', 'time', 'liquid_fraction', 'energy', 'latent_energy', 'cumulative_input',
           'surface_temperature_range', 'radiated_power', 'min_surface_temperature',
           'max_surface_temperature', 'Ma', 'We', 'Ca', 'absorbed_power')


def load(d):
    with (d / "history.jsonl").open(encoding="utf-8") as stream:
        records = map(json.loads, stream)
        r = [{k:float(row[k]) for k in COLUMNS if row.get(k) not in (None, "")} for row in records]
    if not r or any(x["step"] != i+1 or abs(x['absorbed_power']-6)>1e-9 or
                    abs(x['liquid_fraction']*LATENT_J-x['latent_energy'])>1e-9 for i,x in enumerate(r)):
        raise ValueError("Check nominal power, latent heat and step order in "+str(d))
    return r


def cross(r):
    p=.99
    for l,h in zip(r,r[1:]):
        if l["liquid_fraction"] < p <= h["liquid_fraction"]:
            a=(p-l["liquid_fraction"])/(h["liquid_fraction"]-l["liquid_fraction"])
            d={k:(1-a)*l[k]+a*h[k] for k in ["time","energy","latent_energy","cumulative_input","surface_temperature_range","radiated_power"]}
            return dict(t99_s=d['time'],E99_J=d['energy'],sensible99_J=d['energy']-d['latent_energy'],
                        latent99_J=d['latent_energy'],DeltaTs99_K=d['surface_temperature_range'],radiation99_W=d['radiated_power'])
    raise ValueError("No crossing")


def summarize(d):
    r = load(d)
    row=dict(name=d.name,**cross(r))
    snapshot=next(i for i in r if abs(i['time']-3)<1e-8)
    row.update(Tspread3_K=snapshot['surface_temperature_range'],sensible3_J=snapshot['energy']-snapshot['latent_energy'],
               latent3_J=snapshot['latent_energy'],E3_J=snapshot['energy'])
    for k,f in [('all',lambda i:True),('nonzero',lambda i:i['liquid_fraction']>0),
                ('activeSurface',lambda i:i['min_surface_temperature']>2123),('Fl90',lambda i:i['liquid_fraction']>=.9)]:
        a=[x for x in r if f(x)]
        if not a:
            continue
        x=max(a,key=lambda i:i['surface_temperature_range'])
        row.update({k+'_spread_K':x['surface_temperature_range'],k+'_time_s':x['time'],k+'_liquid_fraction':x['liquid_fraction'],
                    k+'_Tmin_K':x['min_surface_temperature'],k+'_Tmax_K':x['max_surface_temperature']})
        if k=='activeSurface' or (k=='Fl90' and x['min_surface_temperature']>2123):
            row[k+'_spread_tension_ratio']=x['surface_temperature_range']*.000244/1.459
        if "Ma" in x:
            x=max(a,key=lambda i:i['Ma'])
            row.update({k+'_Ma':x['Ma'],k+'_Ma_time_s':x['time'],k+'_Ma_liquid_fraction':x['liquid_fraction']})
    if "We" in r[-1]:
        x=max(r,key=lambda i:i['We'])
        row.update(We=x['We'],We_time_s=x['time'],We_liquid_fraction=x['liquid_fraction'],Ca_max=max(i['Ca'] for i in r))
    return row


def write(file,records):
    with file.open('w',encoding='utf8',newline='') as h:
        w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for row in records for k in row)))
        w.writeheader();w.writerows(records)


def main(root,output):
    root,output = Path(root),Path(output)
    space=root / "revision_space"
    v2=root / "cmwa_v2"
    rev=root / "revision_20261208/irradiation_material_flow"
    matched=[(space/'a50_conduction_dt4ms',space/'a50_g0_dt4ms',v2/'s5_coupled_Q2_16x24_flow16_dt4ms_iofix1'),
             (rev/'a80_dt4ms',space/'a80_g0_dt4ms',rev/'a80_coupled_dt4ms')]
    dirs = [d for triple in matched for d in triple]
    dirs += [v2/'s4_Q2_32x48_a80_M0',rev/'a80_coupled',v2/'s5_coupled_Q2_16x24_flow16_M0_iofix1',
             v2/'s5_coupled_Q2_16x24_flow24_M0_iofix1',v2/'s5_coupled_Q2_32x48_flow24_M0_iofix1']
    out={d:summarize(d) for d in dirs}
    keys=('Tspread3_K','latent3_J','sensible3_J','E3_J','t99_s','latent99_J','sensible99_J','E99_J')
    diffs=[]
    for cond,micro,ground in matched:
        for other in (micro,ground):
            row=dict(coupled=other.name,conduction=cond.name,**{k:out[other][k]-out[cond][k] for k in keys})
            if not (isclose(row['latent3_J']+row['sensible3_J'],row['E3_J'],abs_tol=1e-11) and
                    isclose(row['latent99_J'],0.,abs_tol=1e-11)):
                raise ValueError("Unexpected energy partition in "+other.name)
            diffs.append(row)
    output.mkdir(exist_ok=True,parents=True)
    write(output/'budget.csv',out.values())
    write(output/'budget_differences.csv',diffs)
    print("Read",len(out),"trajectories. Differences use coupled minus conduction.")


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=root / 'results',
                        help='parent directory of the simulation folders')
    parser.add_argument('--output', type=Path, default=root / 'analysis',
                        help='directory for the output tables')
    args = parser.parse_args()
    main(args.results, args.output)
