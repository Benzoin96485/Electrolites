"""Cold-process test of the GPU semilocal exchange parameter on shared orbitals."""
import numpy as np
from pyscf import gto

from benchmarks.td_window_fci import NH2
from electrolites import dh_td


def check():
    import cupy as cp
    from gpu4pyscf.dft import libxc

    mol = gto.M(atom=NH2, basis='6-31g', spin=1, verbose=0)
    host = dh_td.reference(mol, 'WB2PLYP')
    host.grids.level = 1
    host.small_rho_cutoff = 0.
    host.run(conv_tol=1.e-11, conv_tol_grad=1.e-8)
    if not host.converged:
        raise RuntimeError('parent calculation did not converge')
    i, a = ([4, 2, 1], [1, 3]), ([5, 9, 8], [6, 7, 11, 4, 10])
    opts = dict(occupied=i, virtual=a)
    ref = dh_td.solve_window(host.TDA().set(nstates=2), **opts)

    # Measure the unmodified GPU4PySCF action without using the new guard.
    # Both sides use the same one-electron orbitals and energy gaps.
    device = host.to_gpu()
    td = device.TDA().set(nstates=2)
    action, diag = td.gen_vind()
    idx, offset = [], 0
    for n, occ, vir in zip(mol.nelec, i, a):
        idx += [offset+p*(mol.nao-n)+q-n for p in occ for q in vir]
        offset += n*(mol.nao-n)
    seeds = cp.eye(diag.size)[idx]
    raw = cp.linalg.eigvalsh(action(seeds)[:, idx])[:2].get()
    err = max(abs(raw-ref.e))
    print('CPU', ref.e, 'direct transfer', raw, 'max error', err)
    try:
        dh_td.solve_window(td, **opts)
    except ValueError as exc:
        if 'omega' not in str(exc):
            raise
        print('guard', exc)
    else:
        if err > 2.e-7 and libxc._libxc is not None:
            raise AssertionError('inconsistent range parameter was accepted')

    # Construct a fresh GPU parent, which installs matching long-range
    # parameters before either the SCF or response uses device libxc.
    built = dh_td.reference(mol, 'WB2PLYP', gpu=True)
    built.grids.level = 1
    built.small_rho_cutoff = 0.
    for key in ('mo_coeff', 'mo_occ', 'mo_energy'):
        setattr(built, key, cp.asarray(getattr(host, key)))
    built.converged = True
    fixed = dh_td.solve_window(built.TDA().set(nstates=2), **opts)
    print('matched omega', fixed.e, 'max error', max(abs(fixed.e-ref.e)))
    np.testing.assert_allclose(fixed.e, ref.e, rtol=0, atol=2e-7)


if __name__ == '__main__':
    check()
