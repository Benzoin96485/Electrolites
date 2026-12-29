"""Four-orbital RHF EOM-CCSD(2) controls independent of the GPU solver."""
from itertools import product

import numpy as np
from pyscf import ao2mo, cc, df, gto, scf
from pyscf.cc import dfccsd, eom_rccsd
from scipy import sparse


SECTORS = {'IP': eom_rccsd.EOMIP, 'EA': eom_rccsd.EOMEA, 'EE': eom_rccsd.EOMEESinglet}
AUX = 'cc-pvdz-ri'


def hydrogen():
    mol = gto.M(atom='H 0 0 0; H 0 .1 1.5; H .3 1.7 .2; H 1.4 2.1 1.6',
                unit='Bohr', basis='sto-3g', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10)


def reference(mf, fitted, frozen=None):
    ref = (dfccsd.RCCSD if fitted else cc.CCSD)(mf, frozen=frozen)
    if fitted:
        ref.with_df = df.DF(mf.mol, auxbasis=AUX)
    eris = ref.ao2mo()
    ref.e_corr, ref.t1, ref.t2 = ref.init_amps(eris)
    ref.t1[:] = 0.
    return ref, eris


def explicit_h4(mf, fitted):
    """Build [exp(-T2) H exp(T2), R] in the 256-dimensional Fock space.

    All annihilation signs follow from the occupied lower bits. No EOM,
    CC amplitude, or PySCF spin-conversion routine enters this calculation.
    """
    mo = mf.mo_coeff
    n, o, v = 4, 2, 2
    if fitted:
        # Keep the same exact RHF Fock matrix with fitted residual ERIs.
        eri = df.DF(mf.mol, auxbasis=AUX).ao2mo(mo, compact=False).reshape((n,)*4)
        h1 = (mo.T @ mf.get_fock() @ mo - 2*np.einsum('pqii->pq', eri[:, :, :o, :o])
              + np.einsum('piiq->pq', eri[:, :o, :o, :]))
    else:
        h1 = mo.T @ mf.get_hcore() @ mo
        eri = ao2mo.restore(1, ao2mo.kernel(mf.mol, mo), n)
    eps = mf.mo_energy
    t2 = np.empty((o, o, v, v))
    for i, j, a, b in np.ndindex(t2.shape):
        t2[i, j, a, b] = eri[i, a+o, j, b+o]/(eps[i] + eps[j] - eps[a+o] - eps[b+o])

    det = np.arange(1 << (2*n))
    destroy = []
    for p in range(2*n):
        col = det[((det >> p) & 1) == 1]
        sign = [(-1)**(int(k) & ((1 << p)-1)).bit_count() for k in col]
        destroy.append(sparse.csr_matrix((sign, (col ^ (1 << p), col)), shape=(len(det),)*2))
    e = {(p, q): sum(destroy[2*p+s].T @ destroy[2*q+s] for s in (0, 1))
         for p, q in product(range(n), repeat=2)}
    ref = np.zeros(len(det))
    ref[(1 << (2*o))-1] = 1.
    h = sum(h1[p, q]*e[p, q] for p, q in e)
    for p, q, r, s in np.ndindex(eri.shape):
        h += .5*eri[p, q, r, s]*(e[p, q] @ e[r, s] - float(q == r)*e[p, s])
    t = sum(.5*t2[i, j, a, b]*(e[o+a, i] @ e[o+b, j]) for i, j, a, b in np.ndindex(t2.shape))
    # No room for more than two doubles excitations in these eight spin orbitals.
    even = sparse.eye(len(det)) + .5*(t @ t)
    hbar = (even-t) @ h @ (even+t)
    g = hbar @ ref
    ecorr = ref @ (g - h @ ref)
    singles = [e[o+a, i] for i, a in np.ndindex(o, v)]
    ops = {
        'IP': [destroy[2*i] for i in range(o)]
              + [e[o+a, j] @ destroy[2*i] for i, j, a in np.ndindex(o, o, v)],
        'EA': [destroy[2*(o+a)].T for a in range(v)]
              + [destroy[2*(o+a)].T @ e[o+b, i] for i, a, b in np.ndindex(o, v, v)],
        'EE': singles + [(1. if k != partner else .5)*(singles[k] @ singles[partner])
                         for k, partner in zip(*np.tril_indices(o*v))],
    }
    jac, metric, shifted = {}, {}, {}
    for key, operators in ops.items():
        b = np.column_stack([r @ ref for r in operators])
        metric[key] = b.T @ b
        comm = hbar @ b - np.column_stack([r @ g for r in operators])
        jac[key] = np.linalg.solve(metric[key], b.T @ comm)
        shifted[key] = np.linalg.solve(metric[key], b.T @ (hbar @ b)) - np.eye(len(operators))*(ref @ g)
    return t2, ecorr, jac, metric, shifted
