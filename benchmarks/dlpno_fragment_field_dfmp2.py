"""Full-space DF-MP2 AO density and the accuracy of the CPHF solve."""
import json

import numpy as np
from pyscf import lib
from pyscf.mp import dfmp2_native

from benchmarks.dlpno_fragment_field import problem, solve
from electrolites import dlpno_field
from electrolites.dlpno.reference_cpu import rebind


def check(case='full'):
    mol, opts = problem(case, 'rhf', 'mp2')
    parent = solve(mol, opts, kind='rhf', level='mp2')
    mf = parent.mf
    response = dlpno_field.kernel(parent)
    report = dict(case=case)

    def control(rhf, rhs, max_cycle, tol, logger):
        no = rhs.shape[1]
        eps = rhf.mo_energy
        gap = (eps[no:, None]-eps[:no]).ravel()
        basis = np.eye(len(gap))
        action = np.column_stack([dfmp2_native.fock_response_rhf(
            rhf, e.reshape(rhs.shape), full=False).ravel() for e in basis])
        matrix = np.diag(gap)+action
        # PySCF's source is defined with the negative orbital Hessian.
        b = -rhs.ravel()
        solution = np.linalg.solve(matrix, b)
        default = dfmp2_native.solve_cphf_rhf(rhf, rhs, max_cycle, tol, logger).ravel()

        def solve_krylov(**kwargs):
            return lib.krylov(lambda x: (x @ action.T)/gap, (b/gap)[None, :],
                              max_cycle=max_cycle, tol=tol, **kwargs).ravel()

        same, tight = solve_krylov(), solve_krylov(lindep=1.e-26)
        report.update(tol=float(tol), variables=b.size,
                      default_residual=float(max(abs(matrix @ default-b))),
                      repeated_default=float(max(abs(default-same))),
                      tighter_residual=float(max(abs(matrix @ tight-b))),
                      direct_residual=float(max(abs(matrix @ solution-b))))
        return solution.reshape(rhs.shape)

    # Rebind only this imported function in a local copy. Neither the
    # global PySCF solver nor the production density path is changed.
    direct = rebind(dfmp2_native.make_rdm1, solve_cphf_rhf=control)
    with dfmp2_native.DFRMP2(mf, auxbasis=opts['auxbasis']) as mp2:
        mp2.kernel()
        default = mp2.make_rdm1_relaxed(ao_repr=True)
        dense = mf.mo_coeff @ direct(mp2, relaxed=True) @ mf.mo_coeff.T
        report.update(energy_error=float(parent.e['corr']-mp2.e_corr),
                      default_dm_error=float(np.max(abs(response.dm-default))),
                      direct_dm_error=float(np.max(abs(response.dm-dense))))
    return report


if __name__ == '__main__':
    print(json.dumps([check(case) for case in ('full', 'charged')], indent=2, allow_nan=False))
