"""Version-2 physical trajectories, with original-quadrature BDF2 heat budgets."""
from dataclasses import dataclass,asdict,field
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from time import perf_counter
import traceback
import numpy as np
from scipy import sparse
from .geometry import TensorSphere
from .materials import ZirconiumMaterial
from .thermal import ThermalSolver,SolverOptions,time_coefficients

ROOT=Path(__file__).resolve().parents[2]
RESULTS=ROOT/'results/cmwa_v2'


@dataclass
class Experiment:
    name:str='pilot_Q2_16x24'
    p:int=2
    nr_elements:int=16
    nmu_elements:int=24
    quadrature:int=6
    radial_grading:float=1.
    radius:float=1e-3
    dt:float=.002
    end_time:float=12.
    stop_fraction:float=.999
    initial_temperature:float=1800.
    delta_T:float=10.
    emissivity:float=.3
    power:float=6.
    split:float=.5
    waist_ratio:float=.8
    solid_k_extension:str='endpoint'
    method:str='M0'
    linear_rtol:float=1e-8
    nonlinear_tolerance_K:float=2e-7
    allow_step_rejection:bool=True
    minimum_dt_ratio:float=1/16
    save_snapshots:bool=True
    sample_times:list=field(default_factory=lambda:[1.,3.,4.5])


def write_json(path,body):
    path.write_text(json.dumps(body,indent=2,allow_nan=False)+'\n',encoding='utf8')


def source_hashes():
    folder=Path(__file__).parent
    files=[folder/name for name in ('geometry.py','materials.py','preconditioners.py','thermal.py','campaign.py',
                                   'banded_solve.c','build_banded.sh')]
    files.append(folder.parent/'esl/materials.py')
    files.append(folder.parent/'esl/preconditioners.py')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def surface_extrema(grid,x):
    values=grid.full(x)[-1,grid.mu_space.connectivity]
    low=float(values.min());high=float(values.max())
    if grid.p==2:
        a=.5*(values[:,0]+values[:,2])-values[:,1]
        b=.5*(values[:,2]-values[:,0]);c=values[:,1]
        point=np.divide(-b,2*a,out=np.full_like(a,2.),where=np.abs(a)>1e-20)
        active=np.abs(point)<1
        if np.any(active):
            critical=a[active]*point[active]**2+b[active]*point[active]+c[active]
            low=min(low,float(critical.min()));high=max(high,float(critical.max()))
    elif grid.p==3:
        for row in values:
            poly=sum(value*shape for value,shape in zip(row,grid.mu_space.polynomials))
            for point in poly.deriv().roots():
                if abs(np.imag(point))<1e-12 and abs(np.real(point))<1:
                    value=float(poly(float(np.real(point))))
                    low=min(low,value);high=max(high,value)
    return low,high


def run_experiment(c):
    hashes=source_hashes()
    output=RESULTS/c.name
    if output.exists():
        prior=output/'summary.json'
        if prior.exists():
            saved=json.loads(prior.read_text())
            if saved['configuration']==asdict(c) and saved['source_sha256']==hashes:
                print(json.dumps({'existing_result_read':str(prior),'status':saved['status']}),flush=True)
                return saved
        raise FileExistsError('Preserve previous attempt; use a new explicit name: '+str(output))
    output.mkdir(parents=True)
    write_json(output/'configuration.json',asdict(c))
    write_json(output/'provenance.json',dict(source_sha256=hashes,python=sys.version,
        executable=sys.executable,thread_environment={k:os.environ.get(k) for k in
         ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
        discretization='continuous tensor Qp, single center DOF, consistent positive Gauss quadrature',
        time_scheme='exact constitutive enthalpy BDF2 with backward Euler startup',
        phase_regularization='quintic C2 smoothstep'))
    started=perf_counter();solver=None;rows=[];rejections=[]
    saved_matrices=set();saved_fields=set();saved_times=set();accepted_path=[]
    try:
        g=TensorSphere(c.nr_elements,c.nmu_elements,c.p,c.radius,c.quadrature,c.radial_grading)
        m=ZirconiumMaterial(c.delta_T,c.emissivity,c.solid_k_extension)
        solver=ThermalSolver(g,m,c.method,SolverOptions(linear_rtol=c.linear_rtol,
                             nonlinear_tolerance_K=c.nonlinear_tolerance_K))
        x=np.full(g.ndof,c.initial_temperature);older_nodal=None
        Hn=solver.enthalpy_quadrature(x);Hnm1=None
        energy0=float(2*np.pi*np.sum(g.Wv*Hn));Eold=energy0;Eolder=None
        prediction=energy0;prediction_older=None
        time=0.;dt=c.dt;previous_dt=None
        cumulative_input=0.;loss_trapezoid=0.
        initial_loss=float(2*np.pi*np.sum(g.surface_weights*solver.loss(g.surface(x))))
        old_loss=initial_loss
        latent_scale=float(2*np.pi*g.volume*m.rho*m.L)
        f_old=0.;stage='solid'

        def snapshot(state,step_dt):
            if not c.save_snapshots or stage is None or stage in saved_matrices:return
            folder=output/('matrix_'+stage);folder.mkdir()
            sparse.save_npz(folder/'A.npz',state['A'])
            np.savez_compressed(folder/'state.npz',rhs=state['rhs'],x=state['x'],
                x_n=x,x_nm1=older_nodal if older_nodal is not None else np.empty(0),
                c_quad=g.quad_tensor(state['capacity']),k_quad=g.quad_tensor(state['k']),
                beta_quad=state['beta'].ravel(),alpha_t=state['coefficients'][0])
            write_json(folder/'metadata.json',dict(time=time,dt=step_dt,coefficients=state['coefficients'],
                mean_liquid_fraction=f_old,ndof=g.ndof,p=g.p,
                source='unchanged actual constrained Qp enthalpy BDF2 Newton system'))
            saved_matrices.add(stage)

        with (output/'history.jsonl').open('w',encoding='utf8') as stream:
            for step in range(1,200001):
                step_dt=min(dt,c.end_time-time)
                if step_dt<1e-14:break
                stage=('solid' if not saved_matrices else
                       'phase' if f_old>=.5 and 'phase' not in saved_matrices else
                       'liquid' if f_old>=.99 and 'liquid' not in saved_matrices else None)
                q=g.laser_flux(c.power,c.split,c.waist_ratio)
                while True:
                    try:
                        new_x,Hnew,diagnostics=solver.step(x,Hn,Hnm1,step_dt,q,
                            previous_dt=previous_dt,snapshot_callback=snapshot)
                        break
                    except (RuntimeError,ValueError) as error:
                        rejections.append(dict(time=time,attempt_dt=step_dt,reason=str(error),
                                               wall_seconds=perf_counter()-started))
                        write_json(output/'rejected_steps.json',rejections)
                        if not c.allow_step_rejection or step_dt<=c.dt*c.minimum_dt_ratio*(1+1e-12):raise
                        step_dt*=.5
                old_x=x;old_time=time
                x=new_x;time+=step_dt
                state=solver.last_state;Tq=state['Tq'];Ts=state['Ts']
                f=m.liquid_fraction(Tq);fraction=float(np.sum(g.Wv*f)/g.volume)
                energy=state['energy_J'];loss=state['loss_power_W'];absorbed=state['absorbed_power_W']
                a0,a1,a2=state['coefficients'];power=absorbed-loss
                prediction_new=(-a1*prediction-(a2*prediction_older if a2 else 0.)+power)/a0
                energy_increment_residual=(a0*(energy-Eold)+(a2*(Eolder-Eold) if a2 else 0.)-power)
                cumulative_input+=step_dt*absorbed
                loss_trapezoid+=.5*step_dt*(loss+old_loss)
                Tmin_s,Tmax_s=surface_extrema(g,x)
                nodal=g.full(x)
                row=dict(step=step,time=time,dt=step_dt,time_coefficient=a0,
                    mean_temperature=float(np.sum(g.Wv*Tq)/g.volume),
                    min_temperature=float(min(nodal.min(),Tq.min())),
                    max_temperature=float(max(nodal.max(),Tq.max())),
                    center_temperature=float(x[0]),
                    mean_surface_temperature=float(np.sum(g.surface_weights*Ts)/(2*g.radius**2)),
                    min_surface_temperature=Tmin_s,max_surface_temperature=Tmax_s,
                    surface_temperature_range=Tmax_s-Tmin_s,liquid_fraction=fraction,
                    absorbed_power=absorbed,radiated_power=loss,net_power=power,
                    energy=energy,energy_from_boundary_recurrence=prediction_new,
                    BDF_energy_rate_defect_W=energy_increment_residual,
                    BDF_energy_balance_defect_J=energy-prediction_new,
                    normalized_BDF_energy_balance=abs(energy-prediction_new)/max(cumulative_input,latent_scale),
                    cumulative_input=cumulative_input,cumulative_loss_trapezoid=loss_trapezoid,
                    continuous_trapezoid_energy_defect_J=energy-energy0-cumulative_input+loss_trapezoid,
                    latent_energy=float(2*np.pi*np.sum(g.Wv*m.rho*m.L*f)),
                    linear_iterations_total=solver.linear_iterations,
                    wall_seconds=perf_counter()-started,**diagnostics)
                if Tmin_s<1790 or Tmax_s>2200:
                    raise RuntimeError(f'Exact FE surface extrema outside declared window: {Tmin_s}, {Tmax_s}')
                rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n')
                if step%20==0:stream.flush()
                accepted_path.append(step_dt)
                for sample_time in c.sample_times:
                    if sample_time not in saved_times and old_time<sample_time<=time+1e-11:
                        weight=min(1.,max(0.,(sample_time-old_time)/step_dt))
                        sample_x=old_x+weight*(x-old_x)
                        sample_Tq=g.evaluate(sample_x)
                        np.savez_compressed(output/f'field_t{sample_time:.6f}.npz',
                            x=sample_x,T=g.full(sample_x),Tq=sample_Tq,
                            fq=m.liquid_fraction(sample_Tq),r=g.r,mu=g.mu,
                            time=sample_time,p=g.p,nr_elements=g.nr_elements,
                            nmu_elements=g.nmu_elements,interpolation_weight=weight,
                            bracket_times=np.array([old_time,time]))
                        saved_times.add(sample_time)
                for threshold in (.1,.5,.9,.99):
                    if fraction>=threshold and threshold not in saved_fields:
                        np.savez_compressed(output/f'field_f{threshold:.2f}.npz',x=x,
                            T=nodal,f=m.liquid_fraction(nodal),r=g.r,mu=g.mu,
                            Tq=Tq,fq=f,time=time,actual_fraction=fraction,p=g.p,
                            nr_elements=g.nr_elements,nmu_elements=g.nmu_elements)
                        saved_fields.add(threshold)
                if step%100==0 or fraction>=c.stop_fraction:
                    print(json.dumps({k:row[k] for k in ('step','time','liquid_fraction',
                        'max_surface_temperature','normalized_BDF_energy_balance','wall_seconds')}),flush=True)
                Hnm1,Hn=Hn,Hnew;previous_dt=step_dt
                older_nodal=old_x
                Eolder,Eold=Eold,energy
                prediction_older,prediction=prediction,prediction_new
                old_loss=loss;f_old=fraction
                dt=min(c.dt,1.5*step_dt)
                if fraction>=c.stop_fraction:break
        np.savez_compressed(output/'final_fields.npz',x=x,T=g.full(x),r=g.r,mu=g.mu,time=time,
                             Tq=Tq,fq=f)
        status='COMPLETED_MELTING' if fraction>=c.stop_fraction else 'END_TIME_REACHED'
        summary=dict(status=status,configuration=asdict(c),source_sha256=hashes,
            final=rows[-1],steps=len(rows),ndof=g.ndof,rejected_steps=len(rejections),
            maximum_normalized_BDF_energy_balance=max(r['normalized_BDF_energy_balance'] for r in rows),
            maximum_original_BDF_rate_defect_W=max(abs(r['BDF_energy_rate_defect_W']) for r in rows),
            maximum_raw_temperature_residual_K=max(r['residual_temperature_K'] for r in rows))
    except Exception as error:
        summary=dict(status='FAILED_RETAINED',configuration=asdict(c),source_sha256=hashes,
            exception=str(error),traceback=traceback.format_exc(),steps=len(rows),
            rejected_steps=len(rejections),final=rows[-1] if rows else None)
        print(summary['traceback'],flush=True)
    total=perf_counter()-started
    if solver is not None:
        summary.update(solver.statistics())
        summary['radial_backend']=getattr(solver.preconditioner,'radial_backend',None)
        summary['native_library']=getattr(solver.preconditioner,'native_library',None)
        summary['native_error']=getattr(solver.preconditioner,'native_error',None)
        summary['cost_seconds']['other']=total-sum(summary['cost_seconds'].values())
    summary.update(wall_seconds=total,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
    write_json(output/'summary.json',summary)
    write_json(output/'accepted_time_path.json',accepted_path)
    print(json.dumps({'summary':str(output/'summary.json'),'status':summary['status'],'wall_seconds':total}),flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path)
    p.add_argument('--name');p.add_argument('--end-time',type=float,default=12.)
    p.add_argument('--nr',type=int,default=16);p.add_argument('--nmu',type=int,default=24)
    p.add_argument('--degree',type=int,default=2);p.add_argument('--method',default='M0')
    args=p.parse_args()
    c=(Experiment(**json.loads(args.config.read_text())) if args.config else
       Experiment(name=args.name or 'pilot_Q2_16x24',nr_elements=args.nr,nmu_elements=args.nmu,
                  p=args.degree,quadrature=2*args.degree+2,end_time=args.end_time,method=args.method))
    result=run_experiment(c)
    sys.exit(2 if result['status']=='FAILED_RETAINED' else 0)
