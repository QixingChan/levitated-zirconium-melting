"""Compare the matched motion, optical power and fusion enthalpy calculations."""
import argparse
from pathlib import Path

import numpy as np

from check_observables import centered_time, cross, offset, power, read_history, save, scales


def columns(data):
    fields = ('time', 'dt', 'liquid_fraction', 'mean_surface_temperature',
              'max_surface_temperature', 'absorbed_power', 'normalized_BDF_energy_balance')
    return {key: np.array([r[key] for r in data], dtype=float) for key in fields}


def get(folder, name):
    cfg, data, info = read_history(folder / name)
    assert cfg==info['configuration'] and cfg['radius']==.001 and cfg['waist_ratio']==.8
    assert (cfg['p'],cfg['nr_elements'],cfg['nmu_elements'],cfg['dt'])==(2,16,24,.002)
    z=columns(data)
    t=z['time']
    assert len(t)==info['steps'] and max(z['normalized_BDF_energy_balance'])<1e-9
    np.testing.assert_allclose(t,z['dt'].cumsum(),rtol=0.,atol=1e-10)
    return cfg,z,t,info


def pairs(results):
    base = {a: centered_time(results, a) for a in (50, 80)}
    data=[]
    for tag,(m,A,B) in scales.items():
        for suffix in ('1Hz','5Hz','pulses'):
            key=tag+'_'+suffix
            row=dict(case=key,mae_mm=m)
            for f,a in [('review_motion_pairs',50),('review_observables',80)]:
                cfg,z,t,s=get(results / f,key)
                assert cfg['split']==a/100 and cfg['emissivity']==.3 and s['status']=='COMPLETED_MELTING' and not s.get('rejected_steps',0)
                np.testing.assert_allclose(z['dt'],.002)
                x=offset(key,t)
                P=z['absorbed_power']
                np.testing.assert_allclose(P,power(abs(x)),rtol=2e-12)
                assert abs(np.mean(abs(x[:500]))-m)<7e-5
                if a==50:other=P.copy()
                else:
                    n=min(len(P),len(other))
                    np.testing.assert_allclose(other[:n],P[:n],atol=5e-12,rtol=0.)
                tt=cross(t,z['liquid_fraction'],.99)
                row['t99_'+str(a)]=tt
                row['delay_'+str(a)]=tt-base[a]
            row.update(mean_loss_mW=(6-P[:500].mean())*1000,mean_square_mm2=np.mean(x[:500]**2),
                gap_s=row['t99_80']-row['t99_50'],gap_change_s=row['delay_80']-row['delay_50'])
            data.append(row)
    return data


def optics(results):
    data=[]
    for key in ('full_50','full_80','disk_50','disk_80'):
        cfg,z,t,s=get(results / 'review_temperature_windows',key)
        assert s['status']=='END_TIME_REACHED' and abs(t[-1]-cfg['end_time'])<1e-9 and max(z['max_surface_temperature'])<2200 and not s.get('rejected_steps',0)
        assert cfg['emissivity']==.32 and cfg['assumed_absorptivity']==.25 and cfg['split']==int(key[-2:])/100
        f=1 if key.startswith('full') else 1-np.exp(-2/.8**2)
        P=25.6*.25*f
        np.testing.assert_allclose(z['absorbed_power'],P,rtol=2e-12)
        T=z['mean_surface_temperature']
        a,b,c=[cross(t,T,l) for l in [1900,2050,2140]]
        hold=4*np.pi*.001**2*.32*5.670374419e-8*(2173**4-300**4)/(.25*f)
        row=dict(case=key,fraction=f,absorbed_W=P,output_for_hold_W=hold,t1900=a,t2050=b,t2140=c,
                 solid_s=b-a,melting_interval_s=c-b,F_at_2140=np.interp(c,t,z['liquid_fraction']),
                 min_dt_to_crossing_s=min(z['dt'][t<=c+.002]),rejected=s.get('rejected_steps',0))
        assert row['min_dt_to_crossing_s']==.002
        data.append(row)
    return data


def enthalpies(results):
    result=[]
    for key,h in [('low',14.62),('nominal',20.92),('high',27.22)]:
        row=dict(enthalpy_kJ_mol=h)
        for a in ['50','80']:
            if key == 'nominal':
                base = results / 'revision_20261212' / ('base' + a)
            else:
                base = results / 'revision_20261208/irradiation_material_flow' / ('a' + a + '_L' + key)
            cfg, records, info = read_history(base)
            assert cfg['split'] == int(a)/100 and info['status'] == 'COMPLETED_MELTING'
            assert cfg.get('latent_heat_kJ_mol', cfg.get('latent_kJ_per_mol')) == h
            z = columns(records)
            np.testing.assert_allclose(z['dt'],.002)
            t,T=z['time'],z['mean_surface_temperature']
            row['interval_'+a]=cross(t,T,2140)-cross(t,T,2050)
            row['t99_'+a]=cross(t,z['liquid_fraction'],.99)
        for k in ['interval','t99']:
            row[k+'_difference']=row[k+'_80']-row[k+'_50']
        result.append(row)
    return result


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    groups = {
        'motion': (pairs, 'matched_motion.csv'),
        'optics': (optics, 'optical_inputs.csv'),
        'enthalpy': (enthalpies, 'surface_and_bulk.csv'),
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=root / 'results',
                        help='parent directory of the simulation folders')
    parser.add_argument('--output', type=Path, default=root / 'analysis',
                        help='directory for the output tables')
    parser.add_argument('--group', choices=groups, help='process only one set of cases')
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for group in ([args.group] if args.group else groups):
        compute, table = groups[group]
        rows = compute(args.results)
        save(args.output / table, rows)
        print(f'{group}: {len(rows)} rows in {args.output / table}')
