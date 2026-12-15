"""Same-matrix radial GFD, global-coefficient GFD, and symmetric Hypre."""
from time import perf_counter
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import LinearOperator, splu


class RadialGFD:
    def __init__(self, grid, global_coefficients=False, two_direction=False):
        self.grid = grid
        self.global_coefficients = global_coefficients
        self.two_direction = two_direction
        started = perf_counter()
        off = -(1 - grid.mu_face[1:-1] ** 2) / np.diff(grid.mu)
        diagonal = np.r_[-off, 0.] + np.r_[0., -off]
        kmu = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
        self.eigenvalues, self.Q = linalg.eigh(kmu, np.diag(grid.dmu))
        if self.eigenvalues[0] < -1e-8:
            raise ValueError('Angular matrix has a negative eigenvalue.')
        self.eigenvalues[0] = 0.
        self.initialization_seconds = perf_counter() - started
        self.operator = LinearOperator((grid.size, grid.size), matvec=self.apply,
                                       dtype=np.float64)

    def update(self, capacity, kr, kmu, beta, dt):
        g = self.grid
        c = np.average(capacity, axis=1, weights=g.dmu)
        r = np.average(kr, axis=1, weights=g.dmu)
        angular_weights = ((1 - g.mu_face[1:-1] ** 2) /
                           np.diff(g.mu))
        a = np.average(kmu, axis=1, weights=angular_weights)
        b = float(np.average(beta, weights=g.dmu))
        if self.global_coefficients:
            c[:] = np.average(c, weights=g.v)
            r[:] = np.average(r, weights=g.r_face[1:-1] ** 2 /
                              np.diff(g.r))
            a[:] = np.average(a, weights=g.dr)
        edge = r * g.r_face[1:-1] ** 2 / np.diff(g.r)
        ar_diagonal = g.v * c / dt + np.r_[edge, 0.] + np.r_[0., edge]
        ar_diagonal[-1] += g.radius ** 2 * b
        self.Br = a * g.dr
        self.Ar_diagonal = ar_diagonal
        self.Ar_off = -edge
        self.reference = {'capacity': c.copy(), 'kr': r.copy(),
                          'kmu': a.copy(), 'beta': b}
        if self.two_direction:
            ar = np.diag(ar_diagonal) + np.diag(-edge, 1) + np.diag(-edge, -1)
            self.theta, self.U = linalg.eigh(ar, np.diag(self.Br))
            return
        diagonal = ar_diagonal[:, None] + self.Br[:, None] * self.eigenvalues
        self.D = diagonal.copy()
        self.lower = np.empty((g.nr - 1, g.nmu))
        for i in range(g.nr - 1):
            self.lower[i] = -edge[i] / self.D[i]
            self.D[i + 1] -= self.lower[i] ** 2 * self.D[i]
        if np.any(self.D <= 0):
            raise ValueError('Radial reference factor is not positive definite.')

    def apply(self, rhs):
        transformed = self.grid.field(rhs) @ self.Q
        if self.two_direction:
            z = self.U @ ((self.U.T @ transformed) /
                         (self.theta[:, None] + self.eigenvalues))
        else:
            z = transformed.copy()
            for i in range(1, self.grid.nr):
                z[i] -= self.lower[i - 1] * z[i - 1]
            z /= self.D
            for i in range(self.grid.nr - 2, -1, -1):
                z[i] -= self.lower[i] * z[i + 1]
        return self.grid.flat(z @ self.Q.T)

    def explicit_reference(self):
        g = self.grid
        ar = sparse.diags([self.Ar_off, self.Ar_diagonal, self.Ar_off], [-1, 0, 1])
        off = -(1 - g.mu_face[1:-1] ** 2) / np.diff(g.mu)
        kmu = sparse.diags([off, np.r_[-off, 0.] + np.r_[0., -off], off], [-1, 0, 1])
        return (sparse.kron(sparse.diags(g.dmu), ar) +
                sparse.kron(kmu, sparse.diags(self.Br))).tocsr()


class HypreAMG:
    initialization_seconds = 0.

    def __init__(self, grid):
        from petsc4py import PETSc
        self.PETSc = PETSc
        self.grid = grid
        self.matrix = self.pc = self.x = self.y = None
        self.operator = LinearOperator((grid.size, grid.size), matvec=self.apply,
                                       dtype=np.float64)

    def update_matrix(self, matrix):
        self.close()
        P = self.PETSc
        self.csr = matrix
        self.matrix = P.Mat().createAIJ(size=matrix.shape,
            csr=(matrix.indptr.astype(P.IntType), matrix.indices.astype(P.IntType),
                 matrix.data), comm=P.COMM_SELF)
        self.pc = P.PC().create(comm=P.COMM_SELF)
        self.pc.setOptionsPrefix('esl_')
        opts = P.Options()
        opts['esl_pc_hypre_type'] = 'boomeramg'
        opts['esl_pc_hypre_boomeramg_relax_type_all'] = 'symmetric-SOR/Jacobi'
        opts['esl_pc_hypre_boomeramg_max_iter'] = 1
        opts['esl_pc_hypre_boomeramg_tol'] = 0.
        self.pc.setType('hypre')
        self.pc.setOperators(self.matrix)
        self.pc.setFromOptions()
        self.pc.setUp()
        self.x, self.y = self.matrix.createVecs()

    def apply(self, rhs):
        self.x.array[:] = rhs
        self.pc.apply(self.x, self.y)
        return self.y.array.copy()

    def close(self):
        for name in ('x', 'y', 'pc', 'matrix'):
            obj = getattr(self, name, None)
            if obj is not None:
                obj.destroy()
                setattr(self, name, None)


class Direct:
    initialization_seconds = 0.
    def __init__(self, grid):
        self.grid = grid
    def update_matrix(self, matrix):
        self.factor = splu(matrix.tocsc())
    def apply(self, rhs):
        return self.factor.solve(rhs)


def make_preconditioner(name, grid):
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
