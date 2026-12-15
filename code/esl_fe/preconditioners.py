"""Center-constrained FE reference inverses for the v2 enthalpy solver.

All matrices omit the common azimuthal factor 2*pi.  Only the reference
coefficients are averaged: the thermal operator retains its full coefficients.
The constant angular mode retains the center; every other radial block is
restricted to the nodes with r>0 before factorization.
"""
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import LinearOperator

from ..esl.preconditioners import Direct, HypreAMG


@lru_cache(maxsize=1)
def _load_native_kernel():
    """Build/load a source-and-toolchain keyed optional local C backsolve.

    Linux uses an existing C compiler only.  Missing or failed native builds
    return a diagnostic and leave all computations on the SciPy path.  The
    first successful compilation is included in preconditioner initialization
    time; subsequent instances share the loaded library and on-disk cache.
    """
    if not sys.platform.startswith('linux'):
        return None, None, 'Native banded kernel is enabled on Linux only.'
    compiler = shutil.which(os.environ.get('CC', 'cc'))
    if compiler is None:
        return None, None, 'No existing C compiler was found.'
    source = Path(__file__).with_name('banded_solve.c')
    flags = ('-O3', '-std=c99', '-fPIC', '-shared', '-ffp-contract=off')
    temporary = None
    try:
        version = subprocess.run([compiler, '--version'], check=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5).stdout
        key = hashlib.sha256(source.read_bytes()+version+
            repr((compiler, flags, platform.machine())).encode()).hexdigest()[:20]
        cache = source.parent/'.native'/key
        cache.mkdir(parents=True, exist_ok=True)
        library = cache/'banded_solve.so'
        if not library.exists():
            temporary = cache/('banded_solve.'+str(os.getpid())+'.so')
            subprocess.run([compiler, *flags, str(source), '-o', str(temporary)],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
            os.replace(temporary, library)
        handle = ctypes.CDLL(str(library))
        kernel = handle.esl_banded_solve
        kernel.argtypes = [ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                           ctypes.c_void_p, ctypes.c_void_p]
        kernel.restype = None
        # ctypes function objects retain their CDLL owner, keeping it loaded.
        return kernel, str(library), None
    except (OSError, subprocess.SubprocessError) as error:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
        return None, None, str(error)


def _gram(basis, weights):
    """Symmetric, consistently integrated one-dimensional Gram matrix."""
    matrix = (basis.T @ basis.multiply(np.asarray(weights)[:, None])).tocsr()
    return ((matrix + matrix.T) * 0.5).tocsr()


def _lower_banded(matrix, bandwidth):
    """SciPy lower-band storage: ab[d,j] = A[j+d,j]."""
    n = matrix.shape[0]
    band = np.zeros((min(bandwidth, n - 1) + 1, n), dtype=np.float64)
    for diagonal in range(band.shape[0]):
        band[diagonal, :n-diagonal] = matrix.diagonal(-diagonal)
    return band


class RadialGFD:
    """Exact inverse of the angular-mean, center-constrained FE reference.

    ``global_coefficients=True`` defines M1 by the r^2 dr weighted global
    means of the M0 capacity and conductivity profiles.  ``two_direction``
    is the H2 implementation-cost ablation of the *same* reference matrix:
    it uses separate radial eigenspaces with and without the center.
    """

    def __init__(self, grid, global_coefficients=False, two_direction=False,
                 native=True):
        started = perf_counter()
        self.grid = grid
        self.global_coefficients = bool(global_coefficients)
        self.two_direction = bool(two_direction)
        self.nr = int(grid.nr_nodes)
        self.nmu = int(grid.nmu_nodes)
        self.ndof = int(grid.ndof)
        self.bandwidth = int(grid.p)
        if self.nr < 2 or self.nmu < 2 or self.ndof != 1+(self.nr-1)*self.nmu:
            raise ValueError('The reference requires one merged center DOF.')
        self.wr = np.asarray(grid.r_space.weights, dtype=float)
        self.wmu = np.asarray(grid.mu_space.weights, dtype=float)
        self.rq = np.asarray(grid.r_space.points, dtype=float)
        self.muq = np.asarray(grid.mu_space.points, dtype=float)
        if (np.any(self.wr <= 0) or np.any(self.wmu <= 0)
                or not np.all(np.isfinite(self.wr))
                or not np.all(np.isfinite(self.wmu))):
            raise ValueError('Positive finite quadrature weights are required.')
        self.Mmu = _gram(grid.mu_space.B, self.wmu)
        self.Kmu = _gram(grid.mu_space.D, self.wmu*(1-self.muq**2))
        self._angular_basis()
        self.native_kernel = self.native_library = self.native_error = None
        if native and not self.two_direction:
            self.native_kernel, self.native_library, self.native_error = _load_native_kernel()
        self.radial_backend = ('two_direction_eigh' if self.two_direction else
            ('native_banded' if self.native_kernel is not None else 'scipy_banded'))
        self.reference_profiles = None
        self._updated = False
        self.operator = self.as_linear_operator()
        self.initialization_seconds = perf_counter()-started

    def _angular_basis(self):
        """Keep the constant mode exact, and diagonalize its M-orthogonal space.

        A Householder complement of M*1 avoids depending on the arbitrary
        sign or roundoff in the zero eigenvector returned by a dense solver.
        """
        mass = self.Mmu.toarray()
        stiffness = self.Kmu.toarray()
        constant = np.ones(self.nmu)
        self.q0 = 1/np.sqrt(np.sum(self.wmu))
        normal = mass @ constant
        normal /= np.linalg.norm(normal)
        householder = -normal
        householder[0] += 1
        norm = np.linalg.norm(householder)
        complement = np.eye(self.nmu)[:, 1:]
        if norm > 10*np.finfo(float).eps:
            householder /= norm
            complement -= 2*np.outer(householder, householder[1:])
        reduced_mass = complement.T @ mass @ complement
        reduced_stiffness = complement.T @ stiffness @ complement
        values, vectors = linalg.eigh(reduced_stiffness, reduced_mass,
                                      check_finite=False)
        if not np.all(values > 0):
            raise ValueError('All nonconstant angular modes must be positive.')
        self.eigenvalues = np.r_[0., values]
        self.Q = np.column_stack((self.q0*constant, complement @ vectors))

    def as_linear_operator(self, dtype=np.float64):
        """SciPy inverse operator; apply is real-valued and symmetric."""
        if np.dtype(dtype) != np.dtype(np.float64):
            raise ValueError('The FE reference factors use float64.')
        return LinearOperator((self.ndof, self.ndof), matvec=self.apply,
                              rmatvec=self.apply, dtype=np.float64)

    def update(self, c_quad, k_quad, beta_quad, alpha_t):
        """Average quadrature coefficients and update all radial factors.

        ``alpha_t`` is the current BE/BDF2 mass coefficient, including the
        time step.  c_quad is the volumetric enthalpy derivative, not c_p.
        """
        self._updated = False
        alpha_t = float(alpha_t)
        shape = (len(self.wr), len(self.wmu))
        capacity = np.broadcast_to(np.asarray(c_quad, dtype=float), shape)
        conductivity = np.broadcast_to(np.asarray(k_quad, dtype=float), shape)
        beta = np.asarray(beta_quad, dtype=float)
        if beta.size == len(self.wmu):
            beta = beta.reshape(-1)
        beta = np.broadcast_to(beta, (len(self.wmu),))
        if (not np.isfinite(alpha_t) or alpha_t <= 0
                or not np.all(np.isfinite(capacity)) or np.any(capacity <= 0)
                or not np.all(np.isfinite(conductivity)) or np.any(conductivity <= 0)
                or not np.all(np.isfinite(beta)) or np.any(beta < 0)):
            raise ValueError('Positive c, k, alpha_t and nonnegative beta required.')
        angular_mean = self.wmu/np.sum(self.wmu)
        self.c0 = capacity @ angular_mean
        self.k0 = conductivity @ angular_mean
        self.beta0 = float(beta @ angular_mean)
        if self.global_coefficients:
            volume_weights = self.wr*self.rq**2
            self.c0[:] = np.average(self.c0, weights=volume_weights)
            self.k0[:] = np.average(self.k0, weights=volume_weights)
        self.alpha_t = alpha_t
        self.Cr = _gram(self.grid.r_space.B, self.wr*self.rq**2*self.c0)
        self.Kr = _gram(self.grid.r_space.D, self.wr*self.rq**2*self.k0)
        self.Br = _gram(self.grid.r_space.B, self.wr*self.k0)
        boundary = sparse.csr_matrix(([self.grid.radius**2*self.beta0],
                                     ([self.nr-1], [self.nr-1])),
                                    shape=(self.nr, self.nr))
        self.Ar = (alpha_t*self.Cr+self.Kr+boundary).tocsr()
        self.reference_profiles = {
            'c0': self.c0.copy(), 'k0': self.k0.copy(), 'beta0': self.beta0,
            'alpha_t': alpha_t, 'radial_quadrature': self.rq.copy(),
            'p': self.bandwidth, 'radius': float(self.grid.radius),
            'global_coefficients': self.global_coefficients,
        }
        # Alias retained for callers that used the earlier FV diagnostics.
        self.reference = self.reference_profiles
        if self.two_direction:
            self.theta0, self.U0 = linalg.eigh(self.Ar.toarray(),
                                              self.Br.toarray(), check_finite=False)
            self.theta, self.U = linalg.eigh(self.Ar[1:, 1:].toarray(),
                                            self.Br[1:, 1:].toarray(), check_finite=False)
            if np.any(self.theta0 <= 0) or np.any(self.theta <= 0):
                raise ValueError('Radial reference eigenvalues must be positive.')
        else:
            # The positive modes have the center *deleted*, not an identity
            # equation or an independently replicated center residual.
            self.factor0 = linalg.cholesky_banded(
                _lower_banded(self.Ar, self.bandwidth), lower=True,
                check_finite=False)
            ar = _lower_banded(self.Ar[1:, 1:], self.bandwidth)
            br = _lower_banded(self.Br[1:, 1:], self.bandwidth)
            modes = ar[None, :, :]+self.eigenvalues[1:, None, None]*br[None, :, :]
            self.factors = np.stack([linalg.cholesky_banded(
                mode, lower=True, check_finite=False) for mode in modes])
            if self.native_kernel is not None:
                # Only storage is padded: factors[ell>0] above were factored
                # after *deleting* the center. The zero dummy variable is not
                # present in either the physical reference or returned field.
                width = self.factor0.shape[0]
                self.native_factors = np.zeros((width, self.nr, self.nmu))
                self.native_factors[:, :, 0] = self.factor0
                self.native_factors[0, 0, 1:] = 1.
                self.native_factors[:self.factors.shape[1], 1:, 1:] = (
                    self.factors.transpose(1, 2, 0))
                self._native_factor_pointer = self.native_factors.ctypes.data
        self._updated = True

    def _solve_modes(self, transformed):
        if self.native_kernel is not None:
            z = np.array(transformed, dtype=np.float64, order='C', copy=True)
            self.native_kernel(self.nr, self.nmu, self.native_factors.shape[0]-1,
                               self._native_factor_pointer, z.ctypes.data)
            return z
        z = np.zeros_like(transformed)
        if self.two_direction:
            z[:, 0] = self.U0 @ ((self.U0.T @ transformed[:, 0])/self.theta0)
            z[1:, 1:] = self.U @ ((self.U.T @ transformed[1:, 1:])/
                                  (self.theta[:, None]+self.eigenvalues[None, 1:]))
        else:
            z[:, 0] = linalg.cho_solve_banded((self.factor0, True),
                                             transformed[:, 0], check_finite=False)
            # A column RHS makes the batch/core dimensions unambiguous to
            # recent SciPy versions.  Older versions use the same LAPACK
            # solves one mode at a time.
            rhs = transformed[1:, 1:].T[:, :, None]
            try:
                solved = linalg.cho_solve_banded((self.factors, True), rhs,
                                                 check_finite=False)
                z[1:, 1:] = solved[:, :, 0].T
            except ValueError:
                for mode, factor in enumerate(self.factors, start=1):
                    z[1:, mode] = linalg.cho_solve_banded(
                        (factor, True), transformed[1:, mode], check_finite=False)
        return z

    def apply(self, rhs):
        """Apply S diag(P_l^-1) S.T with the exact single-center scaling."""
        if not self._updated:
            raise RuntimeError('Call update before applying the FE reference.')
        rhs = np.asarray(rhs, dtype=np.float64)
        if rhs.size != self.ndof:
            raise ValueError('Wrong number of center-constrained FE entries.')
        rhs = rhs.reshape(-1)
        transformed = np.zeros((self.nr, self.nmu), dtype=np.float64)
        transformed[0, 0] = self.q0*rhs[0]
        transformed[1:] = rhs[1:].reshape((self.nr-1, self.nmu), order='F') @ self.Q
        z = self._solve_modes(transformed)
        return np.r_[self.q0*z[0, 0], (z[1:] @ self.Q.T).ravel(order='F')]

    def explicit_reference(self):
        """C.T*(M_mu kron A_r + K_mu kron B_r)*C for small direct checks."""
        if not self._updated:
            raise RuntimeError('Call update before constructing the reference.')
        if hasattr(self.grid, 'injection'):
            injection = self.grid.injection()
        else:
            index = np.empty((self.nr, self.nmu), dtype=np.int64)
            index[0] = 0
            index[1:] = 1+np.arange(self.ndof-1).reshape((self.nr-1, self.nmu), order='F')
            injection = sparse.csr_matrix((np.ones(self.nr*self.nmu),
                (np.arange(self.nr*self.nmu), index.ravel(order='F'))),
                shape=(self.nr*self.nmu, self.ndof))
        tensor = sparse.kron(self.Mmu, self.Ar)+sparse.kron(self.Kmu, self.Br)
        return (injection.T @ tensor @ injection).tocsr()


def make_preconditioner(name, grid):
    """M0/M1 share the FE modal kernel; M2/M3 retain the existing baselines."""
    if name == 'M0':
        return RadialGFD(grid)
    if name == 'M1':
        return RadialGFD(grid, global_coefficients=True)
    if name == 'H2':
        return RadialGFD(grid, two_direction=True)
    if name == 'M2':
        return HypreAMG(grid)
    if name == 'M3':
        return Direct(grid)
    raise ValueError(name)
