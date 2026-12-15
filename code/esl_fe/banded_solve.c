/* Batched real SPD band backsolves, with angular modes as the fast index.
 *
 * factors[d, j, ell] stores L_ell[j+d, j] in a lower Cholesky factor.
 * The center-deleted positive modes are embedded with an uncoupled unit
 * center factor and zero center RHS.  Their physical solves therefore
 * remain exactly the original (nr-1)-dimensional restricted solves.
 * No factorization, coefficient approximation, or angular transform occurs
 * in this kernel.  Build without fast-math or contraction reassociation.
 */
#include <stddef.h>

void esl_banded_solve(size_t nr, size_t nmu, size_t bandwidth,
                      const double *restrict factors, double *restrict rhs)
{
    const size_t plane = nr * nmu;
    size_t i, d, ell;
    for (i = 0; i < nr; ++i) {
        double *row = rhs + i*nmu;
        const size_t width = i < bandwidth ? i : bandwidth;
        for (d = 1; d <= width; ++d) {
            const double *lower = factors + d*plane + (i-d)*nmu;
            const double *previous = rhs + (i-d)*nmu;
            for (ell = 0; ell < nmu; ++ell)
                row[ell] -= lower[ell]*previous[ell];
        }
        const double *diagonal = factors + i*nmu;
        for (ell = 0; ell < nmu; ++ell)
            row[ell] /= diagonal[ell];
    }
    for (i = nr; i-- > 0;) {
        double *row = rhs + i*nmu;
        const size_t available = nr-1-i;
        const size_t width = available < bandwidth ? available : bandwidth;
        for (d = 1; d <= width; ++d) {
            const double *lower = factors + d*plane + i*nmu;
            const double *following = rhs + (i+d)*nmu;
            for (ell = 0; ell < nmu; ++ell)
                row[ell] -= lower[ell]*following[ell];
        }
        const double *diagonal = factors + i*nmu;
        for (ell = 0; ell < nmu; ++ell)
            row[ell] /= diagonal[ell];
    }
}
