"""Independent common-time physical differences between continuous Qp fields.

No solve is performed. Positive Gauss rules act on the actual union of both
element partitions, with the spherical physical weights. References remain
computed discrete solutions; a sampled maximum is never a certified norm.
"""
import json
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.polynomial import Polynomial
from .geometry import TensorSphere,LineSpace
from .materials import ZirconiumMaterial

RESULTS=Path(__file__).resolve().parents[2]/'results/cmwa_v2'


def history(folder):
    from .compact import read_history
    return read_history(folder)


def event(rows,threshold,key='liquid_fraction',initial_value=0.):
    """First upward crossing, interpolated in actual accepted observations."""
    old_t=0.;old_value=float(initial_value)
    if old_value>=threshold:return 0.
    for row in rows:
        if row['time']<=old_t:
            raise ValueError('Accepted history times must increase strictly.')
        if row[key]>=threshold and row[key]>old_value:
            f=(threshold-old_value)/(row[key]-old_value)
            return old_t+f*(row['time']-old_t)
        old_t,old_value=row['time'],row[key]
    return None


def get_grid(config):
    return TensorSphere(config['nr_elements'],config['nmu_elements'],config['p'],
        config['radius'],config['quadrature'],config['radial_grading'])


def radial_interfaces(grid,x,angles,temperature,return_degenerate=False):
    """All continuous radial FE roots at fixed angles, with flat-set flags.

    A whole element on the isotherm has no finite root-set representation.
    Such angles are flagged rather than silently treated as empty sets.
    """
    values=np.asarray(grid.full(x)@grid.mu_space.evaluation(angles).T)-temperature
    answer=[];degenerate=[]
    root_tolerance=256*np.finfo(float).eps*grid.radius
    temperature_tolerance=64*np.finfo(float).eps*max(1.,abs(float(temperature)))
    for j in range(len(angles)):
        crossings=[];flat=False
        for element,ids in enumerate(grid.r_space.connectivity):
            if np.max(np.abs(values[ids,j]))<=temperature_tolerance:
                flat=True
                continue
            coeff=sum((v*poly for v,poly in zip(values[ids,j],grid.r_space.polynomials)),Polynomial([0.]))
            for root in coeff.roots():
                if abs(np.imag(root))<1e-9 and -1-1e-9<=np.real(root)<=1+1e-9:
                    local_root=min(1.,max(-1.,float(np.real(root))))
                    coordinate=grid.r_edges[element]+.5*grid.r_space.lengths[element]*(local_root+1)
                    crossings.append(float(coordinate))
        distinct=[]
        for coordinate in sorted(crossings):
            if not distinct or coordinate-distinct[-1]>root_tolerance:distinct.append(coordinate)
        answer.append(np.asarray(distinct));degenerate.append(flat)
    return (answer,np.asarray(degenerate)) if return_degenerate else answer


def surface_extrema_on_union(grid,x,edges):
    """Continuous FE trace extrema from local polynomial critical points."""
    local_nodes=np.linspace(-1.,1.,grid.p+1)
    low=float('inf');high=-float('inf')
    for left,right in zip(edges[:-1],edges[1:]):
        points=left+.5*(right-left)*(local_nodes+1)
        values=grid.sample(x,[grid.radius],points)[0]
        offset=float(values[0])
        poly=Polynomial.fit(local_nodes,values-offset,grid.p,domain=[-1.,1.]).convert()
        candidates=[-1.,1.]+[float(np.real(root)) for root in poly.deriv().roots()
            if abs(np.imag(root))<1e-10 and -1.<np.real(root)<1.]
        extrema=offset+poly(np.asarray(candidates))
        low=min(low,float(extrema.min()));high=max(high,float(extrema.max()))
    return low,high


def surface_difference_maximum(grid,x,reference_grid,xr,edges):
    """Continuous maximum of |Ts-Ts_ref| over the angular union partition."""
    degree=max(grid.p,reference_grid.p);nodes=np.linspace(-1.,1.,degree+1)
    maximum=0.
    for left,right in zip(edges[:-1],edges[1:]):
        points=left+.5*(right-left)*(nodes+1)
        difference=(grid.sample(x,[grid.radius],points)-reference_grid.sample(xr,[reference_grid.radius],points))[0]
        offset=float(difference[0])
        poly=Polynomial.fit(nodes,difference-offset,degree,domain=[-1.,1.]).convert()
        candidates=[-1.,1.]+[float(np.real(root)) for root in poly.deriv().roots()
            if abs(np.imag(root))<1e-10 and -1.<np.real(root)<1.]
        maximum=max(maximum,float(np.abs(offset+poly(np.asarray(candidates))).max()))
    return maximum


def load_field(folder,time):
    with np.load(folder/f'field_t{time:.6f}.npz') as archive:
        if not np.isclose(float(archive['time']),time,rtol=0.,atol=1e-10):
            raise ValueError('Saved field time differs from requested common time.')
        x=archive['x'].copy()
        interpolation=dict(method='linear interpolation of accepted continuous FE nodal temperatures',
            weight=float(archive['interpolation_weight']) if 'interpolation_weight' in archive.files else None,
            bracket_times=archive['bracket_times'].tolist() if 'bracket_times' in archive.files else None)
    return x,interpolation


def phase_integrals(grid,x,material,reference_grid,xr,reference_material,r_edges,mu_edges,order):
    rline=LineSpace(r_edges,1,order);muline=LineSpace(mu_edges,1,order)
    radius,angle=rline.points,muline.points
    weights=rline.weights[:,None]*muline.weights[None,:]*radius[:,None]**2
    f=material.liquid_fraction(grid.sample(x,radius,angle))
    fr=reference_material.liquid_fraction(reference_grid.sample(xr,radius,angle))
    volume=2*grid.radius**3/3
    return float(np.sum(weights*np.abs(f-fr))/volume),float(abs(np.sum(weights*(f-fr))/volume))


def compare(case,reference,time=3.,order=10):
    if order<6:raise ValueError('Use an independent Gauss rule of at least order six.')
    folder=RESULTS/case;ref=RESULTS/reference
    cfg=json.loads((folder/'configuration.json').read_text())
    refcfg=json.loads((ref/'configuration.json').read_text())
    if cfg['radius']!=refcfg['radius']:
        raise ValueError('Physical norms require the same spherical domain radius.')
    g=get_grid(cfg);gr=get_grid(refcfg)
    x,interpolation=load_field(folder,time);xr,reference_interpolation=load_field(ref,time)
    if len(x)!=g.ndof or len(xr)!=gr.ndof:
        raise ValueError('Saved field size differs from its center-constrained FE space.')
    # The union prevents an integration cell straddling either FE break.
    r_edges=np.unique(np.r_[g.r_edges,gr.r_edges]);mu_edges=np.unique(np.r_[g.mu_edges,gr.mu_edges])
    rline=LineSpace(r_edges,1,order)
    muline=LineSpace(mu_edges,1,order)
    r,mu=rline.points,muline.points
    weight=rline.weights[:,None]*muline.weights[None,:]
    volume=2*g.radius**3/3
    T=g.sample(x,r,mu);Tr=gr.sample(xr,r,mu)
    delta=T-Tr
    dr=g.sample(x,r,mu,'r')-gr.sample(xr,r,mu,'r')
    dm=g.sample(x,r,mu,'mu')-gr.sample(xr,r,mu,'mu')
    norm2=float(np.sum(weight*r[:,None]**2*delta**2))
    h1=float(np.sum(weight*(r[:,None]**2*dr**2+(1-mu[None,:]**2)*dm**2)))
    m=ZirconiumMaterial(cfg['delta_T'],cfg['emissivity'],cfg['solid_k_extension'])
    mr=ZirconiumMaterial(refcfg['delta_T'],refcfg['emissivity'],refcfg['solid_k_extension'])
    f=m.liquid_fraction(T);fr=mr.liquid_fraction(Tr)
    ferror=float(np.sum(weight*r[:,None]**2*np.abs(f-fr))/volume)
    # The nonlinear phase map can cross a band endpoint inside an FE cell;
    # unlike polynomial temperature norms, its Gauss-10 integral is not exact.
    phase_check,mean_check=phase_integrals(g,x,m,gr,xr,mr,r_edges,mu_edges,order+4)
    fmeanerror=float(abs(np.sum(weight*r[:,None]**2*(f-fr))/volume))
    energy=float(np.sum(weight*np.asarray(mr.conductivity(Tr))*
        (r[:,None]**2*dr**2+(1-mu[None,:]**2)*dm**2)))
    surface_angles=np.unique(np.r_[np.linspace(-1,1,2001),mu_edges,muline.points])
    surface=g.sample(x,[g.radius],surface_angles)[0]
    sr=gr.sample(xr,[gr.radius],surface_angles)[0]
    angles,angle_weights=leggauss(96)
    _,surface_max=surface_extrema_on_union(g,x,mu_edges)
    _,reference_surface_max=surface_extrema_on_union(gr,xr,mu_edges)
    first,degenerate_first=radial_interfaces(g,x,angles,m.Tm,return_degenerate=True)
    second,degenerate_second=radial_interfaces(gr,xr,angles,mr.Tm,return_degenerate=True)
    distances=[];weights=[];missing=0;count_mismatch=0;empty_both=0;degenerate=0
    for a,b,w,flat_a,flat_b in zip(first,second,angle_weights,degenerate_first,degenerate_second):
        if flat_a or flat_b:
            degenerate+=1
            continue
        if len(a)!=len(b):count_mismatch+=1
        if len(a) and len(b):
            dist=np.abs(a[:,None]-b[None,:])
            distances.append(max(dist.min(axis=1).max(),dist.min(axis=0).max())/g.radius)
            weights.append(w)
        elif len(a) or len(b):missing+=1
        else:empty_both+=1
    rows=history(folder);refrows=history(ref)
    events={}
    for threshold in (.1,.5,.9,.99,.999):
        t=event(rows,threshold,initial_value=float(m.liquid_fraction(cfg['initial_temperature'])))
        tr=event(refrows,threshold,initial_value=float(mr.liquid_fraction(refcfg['initial_temperature'])))
        events[str(threshold)]=dict(time=t,reference_time=tr,
            absolute_difference=None if t is None or tr is None else abs(t-tr),
            relative_difference=None if t is None or tr is None or tr==0 else abs(t-tr)/tr)
    return dict(case=case,reference=reference,time=time,quadrature_order=order,
        union_radial_intervals=len(r_edges)-1,union_angular_intervals=len(mu_edges)-1,
        quadrature_description='positive tensor Gauss rule on the actual union of both FE partitions',
        common_time_field_interpolation=interpolation,reference_time_field_interpolation=reference_interpolation,
        temperature_RMS_K=float(np.sqrt(norm2/volume)),
        temperature_physical_L2_K_m32=float(np.sqrt(2*np.pi*norm2)),
        temperature_sample_max_difference_K=float(np.abs(delta).max()),
        temperature_sample_max_is_certified_Linfinity=False,
        temperature_H1_seminorm_K_m12=float(np.sqrt(2*np.pi*h1)),
        temperature_gradient_RMS_K_m=float(np.sqrt(h1/volume)),
        temperature_energy_seminorm=float(np.sqrt(2*np.pi*energy)),
        energy_seminorm_weight='reference conductivity at the common positive quadrature points',
        surface_sample_max_difference_K=float(np.abs(surface-sr).max()),
        surface_continuous_max_difference_K=surface_difference_maximum(g,x,gr,xr,mu_edges),
        surface_maximum_difference_K=float(abs(surface_max-reference_surface_max)),
        center_temperature_difference_K=float(abs(x[0]-xr[0])),
        liquid_fraction_volume_L1_difference=ferror,
        liquid_fraction_mean_absolute_difference=fmeanerror,
        phase_quadrature_check_order=order+4,
        liquid_fraction_volume_L1_difference_check=phase_check,
        liquid_fraction_volume_L1_quadrature_difference=abs(phase_check-ferror),
        liquid_fraction_mean_quadrature_difference=abs(mean_check-fmeanerror),
        isotherm_definition='radial sets T_h(r,mu)=Tm at 96 positive Gauss angular samples; not a two-dimensional Hausdorff norm',
        isotherm_radial_Hausdorff_max_over_R=max(distances) if distances else None,
        isotherm_radial_Hausdorff_angle_mean_over_R=float(np.average(distances,weights=weights)) if distances else None,
        isotherm_valid_angle_count=len(distances),
        isotherm_compared_angular_measure_fraction=float(sum(weights)/sum(angle_weights)),
        isotherm_topology_mismatch_angle_count=count_mismatch,
        isotherm_one_sided_empty_angle_count=missing,isotherm_both_empty_angle_count=empty_both,
        isotherm_degenerate_angle_count=degenerate,
        events=events,reference_is_discrete=True)
