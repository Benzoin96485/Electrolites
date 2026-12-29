"""Compare complete CPU and GPU subspace matrices at identical orbitals.

Run PYTHONPATH=. python tests/test_eom_degenerate_gpu.py on a GPU.
"""

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.eom_degenerate import AUX, CH3, NH3, calculate, directions, reference


def compare(name, states):
    from electrolites.dfccsd import DFCCSD
    from electrolites.dfuccsd import DFUCCSD

    a = reference(name)
    cls = DFCCSD if np.isscalar(a.nocc) else DFUCCSD
    b = cls(a._scf, auxbasis=AUX, frozen=a.frozen)
    b.conv_tol, b.conv_tol_normt, b.max_cycle = 1e-13, 2e-11, 200
    b.kernel()
    assert b.converged
    assert_allclose(a.mo_coeff, b.mo_coeff, atol=1e-12, rtol=0)
    for state in states:
        cpu = calculate(a, state)
        old = b.l1, b.l2, getattr(b, '_grad_ecorr', None)
        gpu = calculate(b, state, basis=[[1.3, -.45], [.25, .7]])
        assert (b.l1, b.l2, getattr(b, '_grad_ecorr', None)) == old
        # A different SVD may select different axes in the same subspace.
        t = cpu.left @ gpu.right.T
        assert_allclose(t @ gpu.left, cpu.left, atol=2e-8, rtol=0)
        assert_allclose(t.T @ cpu.right, gpu.right, atol=2e-8, rtol=0)

        def change(x):
            return np.einsum('ai,ij...,jb->ab...', np.linalg.inv(t), x, t)

        de = np.max(abs(change(cpu.gradient_matrix) - gpu.gradient_matrix))
        dd = np.max(abs(change(cpu.dm1_matrix) - gpu.dm1_matrix))
        print(name, state, 'max matrix errors nuclear density', de, dd, flush=True)
        assert de < 2e-8 and dd < 2e-8
        assert_allclose(cpu.mean_gradient, gpu.mean_gradient, atol=2e-8, rtol=0)
        for v in directions(name):
            assert_allclose(cpu.branch_gradients(v), gpu.branch_gradients(v),
                            atol=2e-8, rtol=0)


if __name__ == '__main__':
    compare('nh3_df', NH3)
    compare('ch3_df', CH3)
