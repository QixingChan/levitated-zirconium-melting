"""Consistent-quadrature enthalpy BDF2 and frozen-conductivity Newton steps."""
from dataclasses import dataclass,asdict
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import gmres,LinearOperator
from .preconditioners import make_preconditioner

SIGMA=5.670374419e-8


@dataclass
class SolverOptions:
    linear_rtol:float=1e-8
    linear_maxiter:int=500
    nonlinear_tolerance_K:float=2e-7
    nonlinear_maxiter:int=60
    outer_maxiter:int=16
    line_search_maxiter:int=24


def time_coefficients(dt,previous_dt=None,first=False):
    if dt<=0:raise ValueError('Positive time step required.')
    if first:return 1/dt,-1/dt,0.
    ratio=dt/(previous_dt if previous_dt is not None else dt)
    return ((1+2*ratio)/(1+ratio)/dt,-(1+ratio)/dt,
            ratio**2/(1+ratio)/dt)


def pcg(A,b,apply,rtol=1e-8,maxiter=500,record=False):
    started=perf_counter()
    x=np.zeros_like(b);r=b.copy();normb=np.linalg.norm(b)
    history=[(0,0.,1.)] if record else []
    if normb==0:return x,0,0.,history
    z=apply(r);p=z.copy();rz=np.dot(r,z)
    if rz<=0:raise RuntimeError('Nonpositive PCG preconditioner.')
    for iteration in range(1,maxiter+1):
        ap=A@p;pap=np.dot(p,ap)
        if pap<=0:raise RuntimeError('Nonpositive PCG matrix.')
        alpha=rz/pap;x+=alpha*p;r-=alpha*ap
        relative=np.linalg.norm(r)/normb
        true=None
        if record:
            true=b-A@x
            history.append((iteration,perf_counter()-started,float(np.linalg.norm(true)/normb)))
        if relative<=rtol:
            if true is None:true=b-A@x
            actual=float(np.linalg.norm(true)/normb)
            if actual<=rtol:return x,iteration,actual,history
            r=true;z=apply(r);p=z.copy();rz=np.dot(r,z)
            continue
        z=apply(r);new=np.dot(r,z)
        if new<=0:raise RuntimeError('Nonpositive PCG preconditioner.')
        p=z+(new/rz)*p;rz=new
    raise RuntimeError(f'PCG limit: relative residual {relative:.3e}')


class ThermalSolver:
    def __init__(self,grid,material,method='M0',options=None,
                 environment_temperature=300.,gas_transfer=0.):
        self.grid,self.material,self.method=grid,material,method
        self.options=options or SolverOptions()
        self.environment_temperature=environment_temperature
        self.gas_transfer=gas_transfer
        started=perf_counter()
        self.preconditioner=make_preconditioner(method,grid)
        self.cost=dict(initialization=perf_counter()-started,coefficient=0.,
                       assembly=0.,nonlinear=0.,setup=0.,krylov=0.,flow=0.,other=0.)
        self.linear_solves=self.linear_iterations=self.nonlinear_iterations=self.outer_iterations=0
        self.failed_attempts=0
        self.last_state=None

    def loss(self,T):
        return (self.material.emissivity*SIGMA*(T**4-self.environment_temperature**4)+
                self.gas_transfer*(T-self.environment_temperature))

    def enthalpy_quadrature(self,x):
        return self.material.rho*np.asarray(self.material.enthalpy(self.grid.evaluate(x)))

    def residual(self,x,Hn,Hnm1,coefficients,q,source=None,advection=None,frozen_k=None):
        g,m=self.grid,self.material
        tick=perf_counter()
        T,Tr,Tmu=g.evaluate(x,gradients=True)
        Ts=g.surface(x)
        m.check_temperature(T);m.check_temperature(Ts);m.check_temperature(g.full(x))
        H=m.rho*np.asarray(m.enthalpy(T))
        capacity=np.asarray(m.dH(T))
        k=np.asarray(m.conductivity(T)) if frozen_k is None else np.asarray(frozen_k)
        sensible=m.rho*np.asarray(m.sensible_cp(T))
        beta=4*m.emissivity*SIGMA*Ts**3+self.gas_transfer
        loss=self.loss(Ts)
        a0,a1,a2=coefficients
        # Difference form of a0*H+a1*Hn+a2*Hnm1 avoids the large
        # common enthalpy offset; a0+a1+a2=0 for BE and variable BDF2.
        derivative=a0*(H-Hn)
        if a2:derivative+=a2*(Hnm1-Hn)
        if source is not None:derivative-=source
        self.cost['coefficient']+=perf_counter()-tick
        tick=perf_counter()
        local=(g.Wv*derivative)@g.B
        local+=(g.Wv*k*Tr*g.inv_jac_r[:,None])@g.Dr
        local+=(g.weights*(1-g.muq**2)*k*Tmu*g.inv_jac_mu[:,None])@g.Dmu
        surface=(g.surface_weights*(loss-q))@g.surface_B
        R=g.assemble_vector(local)+g.assemble_surface_vector(surface)
        local_A=g.weighted_gram(g.B,g.Wv*capacity*a0)
        local_A+=g.weighted_gram(g.Dr,g.Wr*k)
        local_A+=g.weighted_gram(g.Dmu,g.Wmu*k)
        surface_A=g.weighted_gram(g.surface_B,g.surface_weights*beta)
        principal=g.assemble_matrix(local_A,surface_A)
        A=principal
        if advection is not None:
            Fr,Fmu=advection
            test_gradient=(g.Dr[None,:,:]*g.inv_jac_r[:,None,None]*Fr[:,:,None]+
                           g.Dmu[None,:,:]*g.inv_jac_mu[:,None,None]*Fmu[:,:,None])
            local_conv=-np.einsum('eqa,eq->ea',test_gradient,g.weights*H,optimize=True)
            R+=g.assemble_vector(local_conv)
            conv_A=-np.einsum('eqa,eq,qb->eab',test_gradient,
                             g.weights*capacity,g.B,optimize=True)
            A=principal+g.assemble_matrix(conv_A)
        sensible_scale=g.assemble_vector((g.Wv*sensible*a0)@(g.B**2))
        sensible_scale[0]=np.sum(g.Wv*sensible*a0*g.center_basis**2)
        if np.any(sensible_scale<=0):raise RuntimeError('Positive consistent mass diagonal required.')
        raw=float(np.max(np.abs(R)/sensible_scale))
        roundoff=8*np.finfo(float).eps*(abs(A)@np.abs(x))
        excess=float(np.max(np.maximum(np.abs(R)-roundoff,0)/sensible_scale))
        state=dict(x=np.asarray(x).copy(),Tq=T,Ts=Ts,Hq=H,capacity=capacity,k=k,beta=beta,
            A=A,principal=principal,R=R,rhs=-R,coefficients=coefficients,
            residual_temperature_K=raw,residual_excess_K=excess,
            roundoff_allowance_K=float(np.max(roundoff/sensible_scale)),
            residual_global_W=float(2*np.pi*np.sum(R)),
            merit=excess,converged=excess<=self.options.nonlinear_tolerance_K,
            energy_J=float(2*np.pi*np.sum(g.Wv*H)),
            absorbed_power_W=float(2*np.pi*np.sum(g.surface_weights*q)),
            loss_power_W=float(2*np.pi*np.sum(g.surface_weights*loss)))
        self.cost['assembly']+=perf_counter()-tick
        return state

    def step(self,old_x,Hn,Hnm1,dt,q,previous_dt=None,source=None,
             advection=None,initial_guess=None,snapshot_callback=None):
        coefficients=time_coefficients(dt,previous_dt,first=Hnm1 is None)
        x=old_x.copy() if initial_guess is None else initial_guess.copy()
        full=self.residual(x,Hn,Hnm1,coefficients,q,source,advection)
        total_inner=0
        for outer in range(self.options.outer_maxiter+1):
            if full['converged']:
                self.last_state=full
                return x,full['Hq'].copy(),dict(nonlinear_iterations=total_inner,
                    outer_iterations=outer,residual_temperature_K=full['residual_temperature_K'],
                    residual_excess_K=full['residual_excess_K'],
                    roundoff_allowance_K=full['roundoff_allowance_K'],
                    residual_global_W=full['residual_global_W'])
            if outer==self.options.outer_maxiter:break
            x,_,inner=self._frozen_step(old_x,Hn,Hnm1,dt,q,previous_dt,source,
                advection,initial_guess=x,snapshot_callback=snapshot_callback,frozen_k=full['k'])
            total_inner+=inner['nonlinear_iterations'];self.outer_iterations+=1
            full=self.residual(x,Hn,Hnm1,coefficients,q,source,advection)
        self.failed_attempts+=1
        raise RuntimeError(f'Full variable-conductivity outer limit; residual={full["merit"]:.3e} K.')

    def _frozen_step(self,old_x,Hn,Hnm1,dt,q,previous_dt=None,source=None,
             advection=None,initial_guess=None,snapshot_callback=None,frozen_k=None):
        o,g,m=self.options,self.grid,self.material
        coefficients=time_coefficients(dt,previous_dt,first=Hnm1 is None)
        x=old_x.copy() if initial_guess is None else initial_guess.copy()
        state=self.residual(x,Hn,Hnm1,coefficients,q,source,advection,frozen_k)
        for iteration in range(o.nonlinear_maxiter+1):
            if state['converged']:
                self.last_state=state
                return x,state['Hq'].copy(),dict(nonlinear_iterations=iteration,
                    residual_temperature_K=state['residual_temperature_K'],
                    residual_excess_K=state['residual_excess_K'],
                    roundoff_allowance_K=state['roundoff_allowance_K'],
                    residual_global_W=state['residual_global_W'])
            if iteration==o.nonlinear_maxiter:break
            if snapshot_callback is not None:snapshot_callback(state,dt)
            tick=perf_counter()
            if self.method in ('M0','M1','H2'):
                self.preconditioner.update(g.quad_tensor(state['capacity']),
                    g.quad_tensor(state['k']),state['beta'].ravel(),coefficients[0])
            else:self.preconditioner.update_matrix(state['principal'])
            self.cost['setup']+=perf_counter()-tick
            tick=perf_counter()
            if self.method=='M3':
                if advection is not None:
                    from scipy.sparse.linalg import spsolve
                    d=spsolve(state['A'],state['rhs'])
                else:d=self.preconditioner.apply(state['rhs'])
                nit=1
            elif advection is None:
                d,nit,relative,_=pcg(state['A'],state['rhs'],self.preconditioner.apply,
                                    o.linear_rtol,o.linear_maxiter)
            else:
                iterations=[0]
                def callback(value):iterations[0]+=1
                P=LinearOperator(state['A'].shape,matvec=self.preconditioner.apply,dtype=float)
                d,info=gmres(state['A'],state['rhs'],M=P,rtol=o.linear_rtol,atol=0,
                    restart=50,maxiter=max(1,o.linear_maxiter//50),callback=callback,callback_type='pr_norm')
                nit=iterations[0]
                if info!=0:raise RuntimeError(f'GMRES failed ({info}).')
            relative=np.linalg.norm(state['rhs']-state['A']@d)/np.linalg.norm(state['rhs'])
            self.cost['krylov']+=perf_counter()-tick
            if relative>o.linear_rtol:raise RuntimeError(f'True linear residual {relative:g} exceeds tolerance.')
            self.linear_solves+=1;self.linear_iterations+=nit;self.nonlinear_iterations+=1
            alpha=1.;accepted=False
            tick=perf_counter()
            for line in range(o.line_search_maxiter):
                candidate_x=x+alpha*d
                try:
                    candidate=self.residual(candidate_x,Hn,Hnm1,coefficients,q,source,advection,frozen_k)
                    if candidate['converged'] or candidate['merit']<=(1-1e-4*alpha)*state['merit']:
                        accepted=True;break
                except ValueError:pass
                alpha*=.5
            # residual() owns its coefficient/assembly timers; count only
            # line-search bookkeeping here to keep the cost buckets exclusive.
            if not accepted:
                self.failed_attempts+=1
                raise RuntimeError(f'Nonlinear line search failed; raw={state["residual_temperature_K"]:.3e} K, '
                                   f'excess={state["residual_excess_K"]:.3e} K, T=[{state["Tq"].min():.5f},{state["Tq"].max():.5f}]')
            x,state=candidate_x,candidate
        self.failed_attempts+=1
        raise RuntimeError(f'Nonlinear limit; residual={state["merit"]:.3e} K.')

    def statistics(self):
        return dict(cost_seconds=self.cost.copy(),linear_solves=self.linear_solves,
                    linear_iterations=self.linear_iterations,nonlinear_iterations=self.nonlinear_iterations,
                    outer_iterations=self.outer_iterations,
                    failed_attempts=self.failed_attempts,options=asdict(self.options))
