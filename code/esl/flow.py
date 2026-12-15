"""Axisymmetric Taylor--Hood flow and conservative spherical FV transfer.

The meridian coordinates are cylindrical (s,z), normalized by the fixed radius.
Velocity remains in m/s; the FE pressure unknown is p*R/eta_ref.  Only the
velocity-pressure problem is solved here.  This module imports DOLFINx lazily,
so the thermal code can still be imported on Windows without FEniCSx.
"""
from __future__ import annotations

from pathlib import Path
import time
import numpy as np
from scipy.interpolate import RegularGridInterpolator, PchipInterpolator
from scipy import sparse
from scipy.sparse.linalg import factorized


class FlowSolver:
    """Fixed-sphere axisymmetric P2/P1 velocity-pressure solver, one MPI rank.

    ``solve`` returns integrated face volume fluxes with the factor 2*pi omitted.
    Positive ``flux_r`` points toward increasing radius and positive ``flux_mu``
    toward increasing mu=cos(theta).  These fluxes are projected onto the FV
    divergence-free subspace with closed boundary fluxes.  Both the unprojected
    fluxes and projection correction are returned for an auditable transfer.

    The Stokes operator uses symmetric normal Nitsche enforcement and a single
    pressure gauge. Inertia adds backward Euler and Picard-converged skew-form
    convection. ``u_prev`` may be the previous result from this same instance.
    """

    def __init__(self, nr, nmu, radius=1e-3, *, mesh_n=None, rho0=6100.,
                 material=None, gamma_T=-2.44e-4, gravity=9.81,
                 mushy_C=1e6, mushy_epsilon=1e-3, inertia=False,
                 constant_viscosity=None, nitsche_penalty=80., grad_div=10.,
                 surface_activation_power=1., quadrature=6,
                 picard_tolerance=2e-7, picard_maxiter=40,
                 radial_edges=None, mu_edges=None, output_root=None):
        started = time.perf_counter()
        import basix.ufl
        import dolfinx
        import gmsh
        import ufl
        from dolfinx import fem, geometry
        from dolfinx.io import gmsh as gmshio
        from dolfinx.fem.petsc import LinearProblem
        from mpi4py import MPI
        from petsc4py import PETSc
        if MPI.COMM_WORLD.size != 1:
            raise ValueError('FlowSolver currently requires one CPU MPI rank.')
        self.nr, self.nmu, self.radius = int(nr), int(nmu), float(radius)
        if min(self.nr, self.nmu) < 2 or self.radius <= 0:
            raise ValueError('Positive radius and at least 2 cells per direction required.')
        self.rho0, self.gamma_T, self.gravity = float(rho0), float(gamma_T), float(gravity)
        self.mushy_C, self.mushy_epsilon = float(mushy_C), float(mushy_epsilon)
        self.inertia = bool(inertia)
        self.constant_viscosity = constant_viscosity
        self.surface_activation_power = float(surface_activation_power)
        self.picard_tolerance, self.picard_maxiter = float(picard_tolerance), int(picard_maxiter)
        if (self.rho0 <= 0 or self.mushy_C < 0 or self.mushy_epsilon <= 0
                or self.surface_activation_power <= 0 or self.picard_tolerance <= 0
                or self.picard_maxiter < 1 or nitsche_penalty <= 0 or grad_div < 0):
            raise ValueError('Invalid density, damping, boundary penalty or nonlinear tolerance.')
        if material is None:
            from .materials import ZirconiumMaterial
            material = ZirconiumMaterial()
        self.material = material
        self.eta_ref = (float(constant_viscosity) if constant_viscosity is not None
                        else float(material.viscosity(material.Tm)))
        if not np.isfinite(self.eta_ref) or self.eta_ref <= 0:
            raise ValueError('Reference viscosity must be positive and finite.')
        self.rf = (np.linspace(0., self.radius, self.nr+1) if radial_edges is None
                   else np.asarray(radial_edges, dtype=float))
        self.muf = (np.linspace(-1., 1., self.nmu+1) if mu_edges is None
                    else np.asarray(mu_edges, dtype=float))
        if (self.rf.shape != (self.nr+1,) or self.muf.shape != (self.nmu+1,)
                or np.any(np.diff(self.rf) <= 0) or np.any(np.diff(self.muf) <= 0)
                or abs(self.rf[0]) > 1e-15 or abs(self.rf[-1]-self.radius) > 1e-15
                or abs(self.muf[0]+1.) > 1e-14 or abs(self.muf[-1]-1.) > 1e-14):
            raise ValueError('Invalid radial or mu cell faces.')
        self.rc = .5*(self.rf[1:]+self.rf[:-1])
        self.muc = .5*(self.muf[1:]+self.muf[:-1])
        self.volumes = np.diff(self.rf**3)[:, None]/3*np.diff(self.muf)[None, :]
        self.fem, self.ufl, self.PETSc = fem, ufl, PETSc
        self.geometry = geometry
        self.output_root = (Path(__file__).resolve().parents[2]/'results/cmwa/flow_verification'
                            if output_root is None else Path(output_root))
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.mesh_n = int(mesh_n or max(8, min(36, max(self.nr, self.nmu//2))))
        gmsh.initialize()
        try:
            gmsh.option.setNumber('General.Terminal', 0)
            gmsh.option.setNumber('General.NumThreads', 1)
            gmsh.option.setNumber('Mesh.RandomFactor', 1e-9)
            gmsh.model.add('cmwa_fixed_sphere_meridian')
            g = gmsh.model.geo
            center = g.addPoint(0., 0., 0.)
            north, side, south = [g.addPoint(*p) for p in [(0., 1., 0.), (1., 0., 0.), (0., -1., 0.)]]
            top = g.addCircleArc(north, center, side)
            bottom = g.addCircleArc(side, center, south)
            axis = g.addLine(south, north)
            surface = g.addPlaneSurface([g.addCurveLoop([top, bottom, axis])])
            g.synchronize()
            gmsh.model.addPhysicalGroup(2, [surface], 1)
            gmsh.model.addPhysicalGroup(1, [top, bottom], 1)
            gmsh.model.addPhysicalGroup(1, [axis], 2)
            gmsh.option.setNumber('Mesh.MeshSizeMin', 1./self.mesh_n)
            gmsh.option.setNumber('Mesh.MeshSizeMax', 1./self.mesh_n)
            gmsh.model.mesh.generate(2)
            gmsh.model.mesh.setOrder(2)
            gmsh.model.mesh.optimize('HighOrder')
            data = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2)
            self.domain, self.tags = data.mesh, data.facet_tags
        finally:
            gmsh.finalize()
        domain = self.domain
        cell = domain.basix_cell()
        vel = basix.ufl.element('Lagrange', cell, 2, shape=(2,))
        pres = basix.ufl.element('Lagrange', cell, 1)
        self.W = fem.functionspace(domain, basix.ufl.mixed_element([vel, pres]))
        self.V, self.vmap = self.W.sub(0).collapse()
        self.P, self.pmap = self.W.sub(1).collapse()
        self.S = fem.functionspace(domain, ('Lagrange', 1))
        self.body_space = fem.functionspace(domain,
            basix.ufl.element('Lagrange', cell, 3, shape=(2,)))
        self.external_body = fem.Function(self.body_space)
        self.velocity, self.old_velocity, self.convector = [fem.Function(self.V) for _ in range(3)]
        self.pressure = fem.Function(self.P)
        self.eta, self.drag, self.body_z, self.dTs, self.surface_phase = [fem.Function(self.S) for _ in range(5)]
        self.mass_coeff = fem.Constant(domain, PETSc.ScalarType(0.))
        self.conv_coeff = fem.Constant(domain, PETSc.ScalarType(0.))
        x, n = ufl.SpatialCoordinate(domain), ufl.FacetNormal(domain)
        self.x, self.normal = x, n
        weight = x[0]
        dx = ufl.Measure('dx', domain=domain, metadata={'quadrature_degree': quadrature, 'quadrature_rule': 'xiao_gimbutas'})
        ds = ufl.Measure('ds', domain=domain, subdomain_data=self.tags,
                         metadata={'quadrature_degree': quadrature, 'quadrature_rule': 'gauss_jacobi'})
        self.dx, self.ds, self.weight = dx, ds(1), weight
        def strain(v):
            return ufl.as_tensor([[v[0].dx(0), .5*(v[0].dx(1)+v[1].dx(0)), 0.],
                                  [.5*(v[0].dx(1)+v[1].dx(0)), v[1].dx(1), 0.],
                                  [0., 0., v[0]/x[0]]])
        def divergence(v):
            return v[0].dx(0)+v[1].dx(1)+v[0]/x[0]
        self.strain, self.divergence = strain, divergence
        u, p = ufl.TrialFunctions(self.W)
        v, q = ufl.TestFunctions(self.W)
        un, vn = ufl.dot(u, n), ufl.dot(v, n)
        vt = v-vn*n
        enn = lambda f: ufl.dot(n, ufl.dot(ufl.sym(ufl.grad(f)), n))
        # DOLFINx/FFCx 0.11 cannot lower CellDiameter on curved P2 cells.
        # Store the measured geometric diameter as an explicit DG0 field.
        diameter_space = fem.functionspace(domain, ('DG', 0))
        h = fem.Function(diameter_space)
        local_cells = np.arange(domain.topology.index_map(2).size_local, dtype=np.int32)
        for c, diameter in zip(local_cells, domain.h(2, local_cells)):
            h.x.array[diameter_space.dofmap.cell_dofs(int(c))] = diameter
        h.x.scatter_forward()
        eta = self.eta/self.eta_ref
        a = (2*eta*ufl.inner(strain(u), strain(v))-p*divergence(v)-q*divergence(u)
             +float(grad_div)*divergence(u)*divergence(v)
             +self.drag*self.radius**2/self.eta_ref*ufl.inner(u, v)
             +self.mass_coeff*ufl.inner(u, v))*weight*dx
        a += self.conv_coeff*.5*(ufl.inner(ufl.dot(ufl.grad(u), self.convector), v)
                                -ufl.inner(ufl.dot(ufl.grad(v), self.convector), u))*weight*dx
        a += (-(2*eta*enn(u)-p)*vn-(2*eta*enn(v)-q)*un
              +float(nitsche_penalty)*eta/h*un*vn)*weight*ds(1)
        ez = ufl.as_vector([0., 1.])
        tangential_gradient = self.dTs*(ez-n[1]*n)
        traction = self.gamma_T/self.eta_ref*self.surface_phase*tangential_gradient
        L = (self.mass_coeff*ufl.inner(self.old_velocity, v)
             +self.body_z*self.radius**2/self.eta_ref*v[1]
             +self.radius**2/self.eta_ref*ufl.inner(self.external_body, v))*weight*dx
        L += ufl.inner(traction, vt)*weight*ds(1)
        axis_dofs = fem.locate_dofs_topological(self.W.sub(0).sub(0), 1, self.tags.find(2))
        bcs = [fem.dirichletbc(PETSc.ScalarType(0.), axis_dofs, self.W.sub(0).sub(0))]
        coords = self.P.tabulate_dof_coordinates()
        gauge = coords[np.argmin(np.sum(coords**2, axis=1))]
        gauge_dofs = fem.locate_dofs_geometrical((self.W.sub(1), self.P),
            lambda xx: np.sum((xx-gauge[:, None])**2, axis=0) < 1e-20)
        bcs.append(fem.dirichletbc(fem.Function(self.P), gauge_dofs, self.W.sub(1)))
        self.jit = {'cache_dir': str(self.output_root/'jit_cache'), 'timeout': 600}
        self.problem = LinearProblem(a, L, bcs=bcs, petsc_options_prefix=f'cmwa_flow_{id(self)}_',
            jit_options=self.jit, petsc_options={'ksp_type': 'preonly', 'pc_type': 'lu',
            'pc_factor_mat_solver_type': 'mumps', 'mat_mumps_icntl_14': 100,
            'ksp_error_if_not_converged': True})
        self.bcs = bcs
        self.nonlinear_residual_form = fem.form(ufl.action(a, self.problem.u)-L,
                                               jit_options=self.jit)
        self.tree = geometry.bb_tree(domain, 2)
        self._build_flux_projection()
        self.setup_seconds = time.perf_counter()-started
        self.solve_calls = 0
        self.versions = {'dolfinx': dolfinx.__version__, 'petsc': list(PETSc.Sys.getVersion())}

    def _form_integral(self, expr):
        return float(self.fem.assemble_scalar(self.fem.form(expr, jit_options=self.jit)))

    def _interpolate_fv(self, values, coords):
        radius = np.hypot(coords[0], coords[1])
        mu = np.divide(coords[1], radius, out=np.zeros_like(radius), where=radius > 1e-14)
        query = np.column_stack((np.clip(radius*self.radius, self.rc[0], self.rc[-1]),
                                 np.clip(mu, self.muc[0], self.muc[-1])))
        return RegularGridInterpolator((self.rc, self.muc), values, bounds_error=True)(query)

    def _sample_function(self, function, normalized_cylindrical_points):
        points = np.asarray(normalized_cylindrical_points, dtype=float)
        xyz = np.column_stack((points[:, :2], np.zeros(len(points))))
        candidates = self.geometry.compute_collisions_points(self.tree, xyz)
        colliding = self.geometry.compute_colliding_cells(self.domain, candidates, xyz)
        cells = np.empty(len(points), dtype=np.int32)
        for i in range(len(points)):
            hits = colliding.links(i)
            if len(hits) == 0:
                raise ValueError(f'FV transfer point lies outside curved FE domain: {points[i]}')
            cells[i] = hits[0]
        return np.asarray(function.eval(xyz, cells)).reshape(len(points), -1)

    def sample_velocity(self, normalized_cylindrical_points):
        return self._sample_function(self.velocity, normalized_cylindrical_points)

    def _build_flux_projection(self):
        # Incidence orientation: an internal +r or +mu face leaves its lower
        # indexed cell and enters its higher indexed neighbour.
        low, high, conductance = [], [], []
        for j in range(self.nmu):
            for i in range(1, self.nr):
                low.append(i-1+self.nr*j); high.append(i+self.nr*j)
                conductance.append(self.rf[i]**2*np.diff(self.muf)[j]/(self.rc[i]-self.rc[i-1]))
        for j in range(1, self.nmu):
            for i in range(self.nr):
                low.append(i+self.nr*(j-1)); high.append(i+self.nr*j)
                conductance.append(np.diff(self.rf)[i]*(1-self.muf[j]**2)/(self.muc[j]-self.muc[j-1]))
        count = len(low)
        self.incidence = sparse.coo_matrix((np.r_[np.ones(count), -np.ones(count)],
            (np.r_[low, high], np.r_[np.arange(count), np.arange(count)])),
            shape=(self.nr*self.nmu, count)).tocsr()
        self.face_conductance = np.asarray(conductance)
        lap = self.incidence@sparse.diags(self.face_conductance)@self.incidence.T
        self.project_solver = factorized(lap[1:, 1:].tocsc())

    def _face_fluxes(self, order=5):
        xi, weights = np.polynomial.legendre.leggauss(order)
        qr, qm = np.zeros((self.nr+1, self.nmu)), np.zeros((self.nr, self.nmu+1))
        for i in range(1, self.nr):
            mus = .5*(self.muf[:-1, None]+self.muf[1:, None])+ .5*np.diff(self.muf)[:, None]*xi
            rr = self.rf[i]/self.radius
            pts = np.column_stack((rr*np.sqrt(1-mus.ravel()**2), rr*mus.ravel()))
            vv = self.sample_velocity(pts).reshape(self.nmu, order, 2)
            ur = vv[:, :, 0]*np.sqrt(1-mus**2)+vv[:, :, 1]*mus
            qr[i] = self.rf[i]**2*.5*np.diff(self.muf)*np.sum(ur*weights, axis=1)
        for j in range(1, self.nmu):
            radii = .5*(self.rf[:-1, None]+self.rf[1:, None])+.5*np.diff(self.rf)[:, None]*xi
            mu = self.muf[j]; sine = np.sqrt(1-mu*mu)
            pts = np.column_stack((radii.ravel()/self.radius*sine, radii.ravel()/self.radius*mu))
            vv = self.sample_velocity(pts).reshape(self.nr, order, 2)
            positive_mu = -mu*vv[:, :, 0]+sine*vv[:, :, 1]
            qm[:, j] = .5*np.diff(self.rf)*np.sum(radii*sine*positive_mu*weights, axis=1)
        raw = np.r_[qr[1:-1].ravel(order='F'), qm[:, 1:-1].ravel(order='F')]
        divergence = self.incidence@raw
        potential = np.zeros(self.nr*self.nmu)
        potential[1:] = self.project_solver(divergence[1:])
        correction = self.face_conductance*(self.incidence.T@potential)
        projected = raw-correction
        split = (self.nr-1)*self.nmu
        final_r, final_mu = qr.copy(), qm.copy()
        final_r[1:-1] = projected[:split].reshape((self.nr-1, self.nmu), order='F')
        final_mu[:, 1:-1] = projected[split:].reshape((self.nr, self.nmu-1), order='F')
        volumes = self.volumes.ravel(order='F')
        return final_r, final_mu, qr, qm, {
            'raw_fv_divergence_max_per_s': float(np.max(np.abs(divergence/volumes))),
            'fv_divergence_max_per_s': float(np.max(np.abs((self.incidence@projected)/volumes))),
            'flux_projection_relative_l2_correction': float(np.linalg.norm(correction)/max(np.linalg.norm(raw), 1e-30)),
            'flux_projection_relative_weighted_correction': float(np.sqrt(np.sum(correction**2/self.face_conductance))/max(np.sqrt(np.sum(raw**2/self.face_conductance)), 1e-30)),
            'boundary_flux_max_m3_s_without_2pi': 0.,
            'face_quadrature_order': order,
        }

    def solve(self, T_cell, Ts, liquid_fraction, dt=None, u_prev=None, *, body_force=None):
        """Advance/solve flow for frozen thermal fields.

        ``dt`` is seconds. The optional ``body_force`` is a callable of normalized
        (s,z) coordinates returning physical N/m^3, reserved for manufactured
        verification or explicitly declared external forcing; its default is zero.
        The returned state owns a copy of the velocity values and is never mutated.
        """
        started = time.perf_counter()
        T = np.asarray(T_cell, dtype=float).reshape((self.nr, self.nmu), order='F')
        phase = np.asarray(liquid_fraction, dtype=float).reshape((self.nr, self.nmu), order='F')
        Ts = np.asarray(Ts, dtype=float).reshape(self.nmu)
        if not (np.all(np.isfinite(T)) and np.all(np.isfinite(Ts)) and np.all(np.isfinite(phase))):
            raise ValueError('Nonfinite thermal input to flow solver.')
        if np.any((phase < 0.) | (phase > 1.)):
            raise ValueError('liquid_fraction must lie in [0,1].')
        eta = np.full_like(T, self.eta_ref)
        liquid = phase > 0.
        if self.constant_viscosity is None and np.any(liquid):
            # Never evaluate the liquid empirical law on the solid subset.
            eta[liquid] = self.material.viscosity(T[liquid])
        drag = self.mushy_C*(1-phase)**2/(phase**3+self.mushy_epsilon)
        drho = np.zeros_like(T)
        drho[liquid] = -.2420*(T[liquid]-self.material.Tm)*phase[liquid]
        for field, values in [(self.eta, eta), (self.drag, drag), (self.body_z, -self.gravity*drho)]:
            field.interpolate(lambda x, data=values: self._interpolate_fv(data, x))
            field.x.scatter_forward()
        if body_force is None:
            self.external_body.x.array[:] = 0.
        else:
            self.external_body.interpolate(body_force)
        self.external_body.x.scatter_forward()
        derivative = PchipInterpolator(self.muc, Ts, extrapolate=True).derivative()
        surface_f = np.asarray(self.material.liquid_fraction(Ts))**self.surface_activation_power
        phase_interpolator = PchipInterpolator(self.muc, surface_f, extrapolate=True)
        def mu_coordinates(x):
            norm = np.hypot(x[0], x[1])
            return np.divide(x[1], norm, out=np.zeros_like(norm), where=norm > 1e-14)
        self.dTs.interpolate(lambda x: derivative(mu_coordinates(x)))
        self.surface_phase.interpolate(lambda x: np.clip(phase_interpolator(mu_coordinates(x)), 0., 1.))
        self.dTs.x.scatter_forward(); self.surface_phase.x.scatter_forward()
        self.old_velocity.x.array[:] = 0.
        if u_prev is not None:
            values = u_prev['state']['velocity_dofs'] if isinstance(u_prev, dict) else np.asarray(u_prev)
            if np.shape(values) != self.old_velocity.x.array.shape:
                raise ValueError('u_prev must come from the same FlowSolver instance/mesh.')
            self.old_velocity.x.array[:] = values
        self.old_velocity.x.scatter_forward()
        self.convector.x.array[:] = self.old_velocity.x.array
        if self.inertia:
            if dt is None or not np.isfinite(dt) or dt <= 0:
                raise ValueError('Positive dt required for finite-Re backward Euler flow.')
            self.mass_coeff.value = self.rho0*self.radius**2/(self.eta_ref*dt)
            self.conv_coeff.value = self.rho0*self.radius/self.eta_ref
        else:
            self.mass_coeff.value = 0.; self.conv_coeff.value = 0.
        algebra_seconds = 0.
        relative_change = None
        maxiter = self.picard_maxiter if self.inertia else 1
        for iteration in range(1, maxiter+1):
            previous = self.convector.x.array.copy()
            tick = time.perf_counter()
            mixed = self.problem.solve()
            algebra_seconds += time.perf_counter()-tick
            if self.problem.solver.getConvergedReason() <= 0:
                raise RuntimeError('Flow linear solver failed to converge.')
            self.velocity.x.array[:] = mixed.x.array[self.vmap]
            self.pressure.x.array[:] = mixed.x.array[self.pmap]
            self.velocity.x.scatter_forward(); self.pressure.x.scatter_forward()
            relative_change = float(np.linalg.norm(self.velocity.x.array-previous)/max(np.linalg.norm(self.velocity.x.array), 1e-20))
            self.convector.x.array[:] = self.velocity.x.array
            self.convector.x.scatter_forward()
            if not self.inertia or relative_change <= self.picard_tolerance:
                break
        else:
            raise RuntimeError(f'Finite-Re flow Picard iteration failed: relative change {relative_change:g}')
        # The convection coefficient now contains the final velocity: assemble
        # the original discrete nonlinear residual, not only the last linear one.
        residual_vector = self.fem.petsc.assemble_vector(self.nonlinear_residual_form)
        self.fem.petsc.set_bc(residual_vector, self.bcs)
        true_residual_norm = float(residual_vector.norm())
        true_relative_residual = true_residual_norm/max(float(self.problem.b.norm()), 1e-30)
        residual_vector.destroy()
        tick = time.perf_counter()
        flux_r, flux_mu, raw_r, raw_mu, transfer = self._face_fluxes()
        transfer_seconds = time.perf_counter()-tick
        rr, mm = np.meshgrid(self.rc/self.radius, self.muc, indexing='ij')
        points = np.column_stack((rr.ravel(order='F')*np.sqrt(1-mm.ravel(order='F')**2),
                                  rr.ravel(order='F')*mm.ravel(order='F')))
        vc = self.sample_velocity(points).reshape((self.nr, self.nmu, 2), order='F')
        pressure_cell = self._sample_function(self.pressure, points).reshape((self.nr, self.nmu), order='F')*self.eta_ref/self.radius
        pressure_cell -= np.sum(pressure_cell*self.volumes)/np.sum(self.volumes)
        ur = vc[:, :, 0]*np.sqrt(1-mm**2)+vc[:, :, 1]*mm
        utheta = vc[:, :, 0]*mm-vc[:, :, 1]*np.sqrt(1-mm**2)
        volume = self._form_integral(self.weight*self.dx)
        surface = self._form_integral(self.weight*self.ds)
        rms = np.sqrt(self._form_integral(self.ufl.inner(self.velocity, self.velocity)*self.weight*self.dx)/volume)
        div_rms = np.sqrt(self._form_integral(self.divergence(self.velocity)**2*self.weight*self.dx)/volume)/self.radius
        normal_rms = np.sqrt(self._form_integral(self.ufl.dot(self.velocity, self.normal)**2*self.weight*self.ds)/surface)
        umax = float(np.max(np.linalg.norm(vc, axis=2)))
        nodal_umax = float(np.max(np.linalg.norm(self.velocity.x.array.reshape(-1, 2), axis=1)))
        self.solve_calls += 1
        diagnostics = {'finite_re_inertia': self.inertia, 'picard_iterations': iteration,
            'picard_relative_velocity_change': relative_change,
            'true_nonlinear_residual_norm': true_residual_norm,
            'true_nonlinear_relative_residual': true_relative_residual,
            'fe_velocity_rms_m_s': float(rms), 'cell_sample_velocity_max_m_s': umax,
            'fe_nodal_velocity_max_m_s': nodal_umax,
            'fe_divergence_rms_per_s': float(div_rms),
            'fe_relative_divergence': float(self.radius*div_rms/max(rms, 1e-30)),
            'fe_normal_velocity_rms_m_s': float(normal_rms),
            'fe_relative_normal_velocity': float(normal_rms/max(rms, 1e-30)),
            'Re_from_cell_max_and_eta_ref': self.rho0*umax*self.radius/self.eta_ref,
            'Re_from_fe_nodal_max_and_eta_ref': self.rho0*nodal_umax*self.radius/self.eta_ref,
            'viscosity_min_Pa_s': float(np.min(eta)), 'viscosity_max_Pa_s': float(np.max(eta)),
            'solid_damping_time_s': (self.rho0*self.mushy_epsilon/self.mushy_C if self.mushy_C > 0 else None),
            'mesh_cells': self.domain.topology.index_map(2).size_global,
            'mixed_dofs': self.W.dofmap.index_map.size_global,
            'pressure_gauge': 'one P1 dof; reported pressure errors remove the volume mean',
            'surface_activation_power': self.surface_activation_power,
            'mushy_C_kg_m3_s': self.mushy_C, 'mushy_epsilon': self.mushy_epsilon,
            'gravity_m_s2': self.gravity, 'linear_solve_and_assembly_seconds': algebra_seconds,
            'fv_transfer_seconds': transfer_seconds, 'solve_seconds': time.perf_counter()-started,
            'initial_setup_seconds': self.setup_seconds, **transfer}
        area_r = self.rf[:, None]**2*np.diff(self.muf)[None, :]
        area_mu = .5*np.diff(self.rf**2)[:, None]*np.sqrt(np.maximum(0., 1-self.muf[None, :]**2))
        face_r = np.divide(flux_r, area_r, out=np.zeros_like(flux_r), where=area_r > 0)
        face_mu = np.divide(flux_mu, area_mu, out=np.zeros_like(flux_mu), where=area_mu > 0)
        return {'flux_r': flux_r, 'flux_mu': flux_mu, 'raw_flux_r': raw_r, 'raw_flux_mu': raw_mu,
                'u_r_cell': ur, 'u_theta_cell': utheta, 'velocity_cylindrical_cell': vc,
                'pressure_Pa_cell': pressure_cell,
                'u_r_face': face_r, 'u_positive_mu_face': face_mu,
                'diagnostics': diagnostics,
                'state': {'velocity_dofs': self.velocity.x.array.copy()},
                'flux_units': 'm^3/s, factor 2*pi omitted', 'versions': self.versions}

    def dipole_errors(self, delta_temperature):
        """E4a errors for Ts=Tc+DeltaT*mu, no inertia, buoyancy or damping."""
        ufl = self.ufl
        x = self.x
        Uc = -self.gamma_T*float(delta_temperature)/(6*self.eta_ref)
        exact_u = ufl.as_vector([2*Uc*x[0]*x[1], 2*Uc*(1-2*x[0]**2-x[1]**2)])
        exact_p_scaled = -20*Uc*x[1]
        volume = self._form_integral(self.weight*self.dx)
        du = self.velocity-exact_u
        shift = self._form_integral((self.pressure-exact_p_scaled)*self.weight*self.dx)/volume
        dp = self.pressure-exact_p_scaled-shift
        unorm = self._form_integral(ufl.inner(exact_u, exact_u)*self.weight*self.dx)
        pnorm = self._form_integral(exact_p_scaled**2*self.weight*self.dx)
        return {'Uc_m_s': Uc,
                'relative_velocity_L2': float(np.sqrt(self._form_integral(ufl.inner(du, du)*self.weight*self.dx)/unorm)),
                'relative_pressure_L2_mod_constant': float(np.sqrt(self._form_integral(dp**2*self.weight*self.dx)/pnorm)),
                'pressure_mean_shift_Pa': float(shift*self.eta_ref/self.radius),
                'analytic_scope': 'fixed-sphere Stokes dipole; no heat equation, inertia, buoyancy or phase damping'}
