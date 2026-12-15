"""Implicit enthalpy/momentum BDF2 with a verified conservative flow transfer."""
from dataclasses import dataclass,asdict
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
from .campaign import Experiment,ROOT,RESULTS,write_json,source_hashes,surface_extrema
from .geometry import TensorSphere
from .materials import ZirconiumMaterial
from .thermal import ThermalSolver,SolverOptions,time_coefficients
from .flow_adapter import FlowAdapter


@dataclass
class CoupledExperiment(Experiment):
    name:str='coupled_Q2_16x24_flow16'
    flow_mesh_n:int=16
    mushy_C:float=1e6
    mushy_epsilon:float=1e-3
    surface_activation_power:float=1.
    coupling_temperature_tolerance_K:float=1e-5
    coupling_flux_relative_tolerance:float=1e-4
    coupling_flux_absolute_tolerance:float=1e-16
    coupling_maxiter:int=20
    coupling_relaxation:float=1.
    flow_picard_tolerance:float=2e-7
    flow_original_relative_residual_tolerance:float=1e-5
    allow_step_rejection:bool=False


def save_flow_mesh(adapter,path):
    """Save actual curved geometry and coefficient maps for FE field reuse."""
    flow=adapter.flow_solver;domain=flow.domain
    cells=domain.topology.index_map(2).size_local
    arrays=dict(normalized_geometry_coordinates=domain.geometry.x,
        geometry_cell_dofs=domain.geometry.dofmap,
        velocity_node_coordinates=flow.V.tabulate_dof_coordinates(),
        pressure_node_coordinates=flow.P.tabulate_dof_coordinates(),
        velocity_cell_dofs=np.array([flow.V.dofmap.cell_dofs(i) for i in range(cells)]),
        pressure_cell_dofs=np.array([flow.P.dofmap.cell_dofs(i) for i in range(cells)]),
        boundary_facet_indices=flow.tags.indices,boundary_facet_values=flow.tags.values,
        radius_m=flow.radius,velocity_block_size=flow.V.dofmap.index_map_bs)
    np.savez_compressed(path,**arrays)


def run_coupled(c):
    if c.allow_step_rejection:
        raise ValueError('This coupled experiment uses a registered fixed time path; adaptive retries are disabled.')
    hashes=source_hashes()
    for path in (Path(__file__),Path(__file__).with_name('flow_adapter.py'),
                 Path(__file__).parents[1]/'esl/flow.py'):
        hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    output=RESULTS/c.name
    if output.exists():
        path=output/'summary.json'
        if path.exists():
            saved=json.loads(path.read_text())
            if saved['configuration']==asdict(c) and saved['source_sha256']==hashes:
                print(json.dumps({'existing_result_read':str(path),'status':saved['status']}),flush=True)
                return saved
        raise FileExistsError('Keep previous attempt and choose an explicit new name: '+str(output))
    output.mkdir(parents=True);write_json(output/'configuration.json',asdict(c))
    import scipy
    write_json(output/'provenance.json',dict(source_sha256=hashes,python=sys.version,executable=sys.executable,
        numpy=np.__version__,scipy=scipy.__version__,
        thread_environment={key:os.environ.get(key) for key in
            ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
        heat_time_scheme='constitutive enthalpy BDF2 / BE startup',
        momentum_time_scheme='same BDF coefficients through equivalent positive mass/RHS',
        advection='implicit conservative weighted FE form with solenoidal reconstructed flux',
        heat_linear_solver='GMRES on advective block, SPD radial GFD on mass-diffusion-radiation principal part'))
    started=perf_counter();solver=None;rows=[];saved=set();adapter=None
    coupling_attempts=flow_calls=0
    try:
        g=TensorSphere(c.nr_elements,c.nmu_elements,c.p,c.radius,c.quadrature,c.radial_grading)
        m=ZirconiumMaterial(c.delta_T,c.emissivity,c.solid_k_extension)
        solver=ThermalSolver(g,m,c.method,SolverOptions(linear_rtol=c.linear_rtol,
                             nonlinear_tolerance_K=c.nonlinear_tolerance_K))
        x=np.full(g.ndof,c.initial_temperature);older_x=None
        Hn=solver.enthalpy_quadrature(x);Hnm1=None
        energy0=float(2*np.pi*np.sum(g.Wv*Hn));Eold=energy0;Eolder=None
        prediction=energy0;prediction_older=None
        time=0.;previous_dt=None;cumulative_input=0.
        old_flow=older_flow=None
        latent_scale=2*np.pi*g.volume*m.rho*m.L
        with (output/'history.jsonl').open('w',encoding='utf8') as stream:
            for step in range(1,int(np.ceil(c.end_time/c.dt))+1):
                dt=min(c.dt,c.end_time-time)
                if dt<=1e-14:break
                old_x=x.copy();coefficients=time_coefficients(dt,previous_dt,first=Hnm1 is None)
                q=g.laser_flux(c.power,c.split,c.waist_ratio)
                if older_x is None:
                    guess=old_x.copy()
                else:
                    guess=old_x+dt/previous_dt*(old_x-older_x)
                    try:m.check_temperature(g.full(guess));m.check_temperature(g.evaluate(guess))
                    except ValueError:guess=old_x.copy()
                # No previously molten material exists during the initial
                # all-solid heating interval. A predictor detects activation.
                initially_active=(old_flow is not None or older_flow is not None or
                                  np.max(m.liquid_fraction(g.evaluate(old_x)))>0 or
                                  np.max(m.liquid_fraction(g.surface(old_x)))>0)
                if not initially_active:
                    candidate,Hcandidate,heat_diag=solver.step(old_x,Hn,Hnm1,dt,q,
                            previous_dt=previous_dt,initial_guess=guess)
                    active=(np.max(m.liquid_fraction(g.evaluate(candidate)))>0 or
                            np.max(m.liquid_fraction(g.surface(candidate)))>0)
                    guess=candidate
                else:active=True
                flow_result=None;flow_diag={};transfer_diag={};coupling=0
                temp_change=flux_change=0.;relative_flux_change=0.
                if active:
                    if adapter is None:
                        tick=perf_counter()
                        adapter=FlowAdapter(g,m,inertia=True,mesh_n=c.flow_mesh_n,
                            mushy_C=c.mushy_C,mushy_epsilon=c.mushy_epsilon,
                            surface_activation_power=c.surface_activation_power,
                            picard_tolerance=c.flow_picard_tolerance,
                            output_root=output/'flow_mesh')
                        save_flow_mesh(adapter,output/'flow_mesh_data.npz')
                        solver.cost['flow']+=perf_counter()-tick
                    previous_flux=None
                    for coupling in range(1,c.coupling_maxiter+1):
                        coupling_attempts+=1;tick=perf_counter()
                        try:
                            flow_result=adapter.solve_time_discrete(guess,coefficients,old_flow,older_flow)
                            flow_calls+=1
                            flow_diag=flow_result['flow']['diagnostics']
                            if flow_diag['true_nonlinear_relative_residual']>c.flow_original_relative_residual_tolerance:
                                raise RuntimeError('Original momentum residual exceeds declared tolerance.')
                        finally:solver.cost['flow']+=perf_counter()-tick
                        candidate,Hcandidate,heat_diag=solver.step(old_x,Hn,Hnm1,dt,q,
                            previous_dt=previous_dt,advection=flow_result['advection'],initial_guess=guess)
                        temp_change=float(max(np.max(np.abs(candidate-guess)),
                            np.max(np.abs(g.evaluate(candidate)-g.evaluate(guess)))))
                        flowdata=flow_result['flow']
                        flux=np.r_[flowdata['flux_r'].ravel(),flowdata['flux_mu'].ravel()]
                        fluxnorm=float(np.linalg.norm(flux))
                        flux_change=(float(np.linalg.norm(flux-previous_flux)) if previous_flux is not None else float('inf'))
                        relative_flux_change=flux_change/max(fluxnorm,1e-30)
                        if (temp_change<=c.coupling_temperature_tolerance_K and
                                flux_change<=c.coupling_flux_absolute_tolerance+c.coupling_flux_relative_tolerance*fluxnorm):
                            break
                        previous_flux=flux.copy()
                        guess+=c.coupling_relaxation*(candidate-guess)
                    else:
                        raise RuntimeError(f'Coupling limit t={time}, dT={temp_change:g}, dQrel={relative_flux_change:g}')
                    transfer_diag=flow_result['diagnostics']
                x=candidate;time+=dt
                state=solver.last_state;Tq=state['Tq'];Ts=state['Ts']
                fq=m.liquid_fraction(Tq);fraction=float(np.sum(g.Wv*fq)/g.volume)
                energy=state['energy_J'];loss=state['loss_power_W'];absorbed=state['absorbed_power_W']
                a0,a1,a2=coefficients;power=absorbed-loss
                predicted=(-a1*prediction-(a2*prediction_older if a2 else 0)+power)/a0
                rate_defect=a0*(energy-Eold)+(a2*(Eolder-Eold) if a2 else 0)-power
                cumulative_input+=dt*absorbed
                Tmin_s,Tmax_s=surface_extrema(g,x)
                if Tmin_s<1790 or Tmax_s>2200:raise RuntimeError('Exact FE surface extremum outside property window.')
                if flow_result is not None:
                    vel=np.hypot(flowdata['u_r_cell'],flowdata['u_theta_cell'])
                    sampled_U=float(vel.max())
                    U=max(sampled_U,flow_diag['fe_nodal_velocity_max_m_s'])
                    phase=flow_result['liquid_fraction_cell'];Tcell=flow_result['T_cell']
                    liquid=Tcell[phase>0]
                    eta=float(np.mean(m.viscosity(liquid))) if liquid.size else float(m.viscosity(m.Tm))
                    cp=float(np.mean(m.liquid_cp(liquid))) if liquid.size else float(m.liquid_cp(m.Tm))
                    conductivity=float(np.mean(m.conductivity(liquid))) if liquid.size else float(m.conductivity(m.Tm))
                    solid_max=float(vel[phase<.01].max()) if np.any(phase<.01) else 0.
                else:
                    U=sampled_U=solid_max=0.;eta=float(m.viscosity(m.Tm));cp=float(m.liquid_cp(m.Tm));conductivity=float(m.conductivity(m.Tm))
                alpha=conductivity/(m.rho*cp)
                gamma=float(m.surface_tension(m.Tm))
                row=dict(step=step,time=time,dt=dt,liquid_fraction=fraction,
                    mean_temperature=float(np.sum(g.Wv*Tq)/g.volume),center_temperature=float(x[0]),
                    min_temperature=float(min(x.min(),Tq.min())),max_temperature=float(max(x.max(),Tq.max())),
                    min_surface_temperature=Tmin_s,max_surface_temperature=Tmax_s,
                    mean_surface_temperature=float(np.sum(g.surface_weights*Ts)/(2*g.radius**2)),
                    surface_temperature_range=Tmax_s-Tmin_s,absorbed_power=absorbed,radiated_power=loss,
                    net_power=power,energy=energy,energy_from_boundary_recurrence=predicted,
                    BDF_energy_rate_defect_W=rate_defect,BDF_energy_balance_defect_J=energy-predicted,
                    normalized_BDF_energy_balance=abs(energy-predicted)/max(cumulative_input,latent_scale),
                    cumulative_input=cumulative_input,
                    latent_energy=float(2*np.pi*np.sum(g.Wv*m.rho*m.L*fq)),
                    maximum_velocity=U,cell_sample_maximum_velocity=sampled_U,
                    solid_maximum_velocity=solid_max,
                    solid_to_maximum_velocity_ratio=solid_max/max(U,1e-30),
                    reference_viscosity_Pa_s=eta,reference_liquid_cp_J_kgK=cp,
                    reference_conductivity_W_mK=conductivity,reference_diffusivity_m2_s=alpha,
                    reference_surface_tension_N_m=gamma,
                    reference_active_midpoint_count=int(liquid.size) if flow_result is not None else 0,
                    Re=m.rho*U*g.radius/eta,Pe=U*g.radius/alpha,
                    Ma=abs(-2.44e-4)*(Tmax_s-Tmin_s)*g.radius/(eta*alpha),
                    Ca=eta*U/gamma,We=m.rho*U**2*g.radius/gamma,
                    flow_active=bool(active),coupling_iterations=coupling,coupling_temperature_change_K=temp_change,
                    coupling_flux_relative_change=relative_flux_change if active else 0.,
                    flow_diagnostics=flow_diag,transfer_diagnostics=transfer_diag,
                    time_coefficients=list(coefficients),
                    momentum_time_discretization=flow_result.get('momentum_time_discretization') if flow_result else None,
                    linear_iterations_total=solver.linear_iterations,
                    wall_seconds=perf_counter()-started,**heat_diag)
                rows.append(row);stream.write(json.dumps(row,allow_nan=False)+'\n')
                if step%20==0:stream.flush()
                for threshold in (.1,.5,.9,.99):
                    if fraction>=threshold and threshold not in saved:
                        arrays=dict(x=x,T=g.full(x),f=m.liquid_fraction(g.full(x)),r=g.r,mu=g.mu,
                            Tq=Tq,fq=fq,time=time,actual_fraction=fraction,p=g.p,
                            nr_elements=g.nr_elements,nmu_elements=g.nmu_elements)
                        if flow_result is not None:
                            arrays['streamfunction']=flow_result['streamfunction']
                            arrays['velocity_dofs']=flowdata['state']['velocity_dofs']
                            arrays['pressure_dofs']=adapter.flow_solver.pressure.x.array.copy()
                            arrays['flow_T_cell']=flow_result['T_cell']
                            arrays['flow_liquid_fraction_cell']=flow_result['liquid_fraction_cell']
                            arrays['flow_T_surface']=flow_result['T_surface']
                            for key in ('u_r_cell','u_theta_cell','pressure_Pa_cell','flux_r','flux_mu'):
                                arrays[key]=flowdata[key]
                        np.savez_compressed(output/f'field_f{threshold:.2f}.npz',**arrays)
                        saved.add(threshold)
                if any(abs(time-sample_time)<=1e-10 for sample_time in c.sample_times):
                    arrays=dict(x=x,T=g.full(x),r=g.r,mu=g.mu,time=time,Tq=Tq,fq=fq)
                    if flow_result is not None:
                        arrays['streamfunction']=flow_result['streamfunction']
                        arrays['velocity_dofs']=flowdata['state']['velocity_dofs']
                        arrays['pressure_dofs']=adapter.flow_solver.pressure.x.array.copy()
                        arrays['flow_T_cell']=flow_result['T_cell']
                        arrays['flow_liquid_fraction_cell']=flow_result['liquid_fraction_cell']
                        arrays['flow_T_surface']=flow_result['T_surface']
                        for key in ('u_r_cell','u_theta_cell','pressure_Pa_cell','flux_r','flux_mu'):
                            arrays[key]=flowdata[key]
                    np.savez_compressed(output/f'field_t{time:.6f}.npz',**arrays)
                if step%100==0 or fraction>=c.stop_fraction:
                    print(json.dumps({k:row[k] for k in ('step','time','liquid_fraction',
                        'max_surface_temperature','maximum_velocity','normalized_BDF_energy_balance','wall_seconds')}),flush=True)
                older_x=old_x;Hnm1,Hn=Hn,Hcandidate;previous_dt=dt
                Eolder,Eold=Eold,energy;prediction_older,prediction=prediction,predicted
                older_flow,old_flow=old_flow,flow_result
                if fraction>=c.stop_fraction:break
        arrays=dict(x=x,T=g.full(x),r=g.r,mu=g.mu,time=time,Tq=Tq,fq=fq)
        arrays['x_previous']=older_x if older_x is not None else x.copy()
        if old_flow is not None:
            arrays['streamfunction']=old_flow['streamfunction']
            arrays['velocity_dofs']=old_flow['flow']['state']['velocity_dofs']
            arrays['pressure_dofs']=adapter.flow_solver.pressure.x.array.copy()
            arrays['flow_T_cell']=old_flow['T_cell']
            arrays['flow_liquid_fraction_cell']=old_flow['liquid_fraction_cell']
            arrays['flow_T_surface']=old_flow['T_surface']
            arrays['velocity_previous_dofs']=(older_flow['flow']['state']['velocity_dofs']
                if older_flow is not None else np.zeros_like(arrays['velocity_dofs']))
            for key in ('u_r_cell','u_theta_cell','pressure_Pa_cell','flux_r','flux_mu'):
                arrays[key]=old_flow['flow'][key]
        np.savez_compressed(output/'final_fields.npz',**arrays)
        summary=dict(status='COMPLETED_MELTING' if fraction>=c.stop_fraction else 'END_TIME_REACHED',
            configuration=asdict(c),source_sha256=hashes,final=rows[-1],steps=len(rows),ndof=g.ndof,
            maximum_normalized_BDF_energy_balance=max(r['normalized_BDF_energy_balance'] for r in rows),
            maximum_velocity=max(r['maximum_velocity'] for r in rows),maximum_Pe=max(r['Pe'] for r in rows),
            maximum_Re=max(r['Re'] for r in rows))
    except Exception as error:
        summary=dict(status='FAILED_RETAINED',configuration=asdict(c),source_sha256=hashes,
            exception=str(error),traceback=traceback.format_exc(),steps=len(rows),final=rows[-1] if rows else None)
        print(summary['traceback'],flush=True)
    total=perf_counter()-started
    if solver is not None:
        summary.update(solver.statistics())
        summary['radial_backend']=getattr(solver.preconditioner,'radial_backend',None)
        summary['native_library']=getattr(solver.preconditioner,'native_library',None)
        summary['cost_seconds']['other']=total-sum(summary['cost_seconds'].values())
    summary['loaded_flow_library_versions']={name:getattr(sys.modules.get(name),'__version__',None)
        for name in ('dolfinx','petsc4py','gmsh','basix','ufl')}
    summary.update(wall_seconds=total,peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,
                   flow_calls=flow_calls,coupling_iterations_attempted=coupling_attempts)
    write_json(output/'summary.json',summary)
    print(json.dumps({'summary':str(output/'summary.json'),'status':summary['status'],'wall_seconds':total}),flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path);p.add_argument('--name')
    p.add_argument('--end-time',type=float,default=12.)
    args=p.parse_args()
    c=(CoupledExperiment(**json.loads(args.config.read_text())) if args.config else
       CoupledExperiment(name=args.name or 'coupled_Q2_16x24_flow16',end_time=args.end_time))
    summary=run_coupled(c)
    sys.exit(2 if summary['status']=='FAILED_RETAINED' else 0)
