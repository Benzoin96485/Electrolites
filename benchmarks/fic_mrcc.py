"""Independent dense-operator benchmark for the quadratic FIC-MRCC model.

Run python -m benchmarks.fic_mrcc [--case h4] [--gpu] [--fit].
The reference keeps all electrons, including frozen pairs, in full
Fock-sector matrices. Only small examples are practical.
"""
import argparse

import numpy as np
from pyscf import fci, gto, mcscf, scf
from scipy.optimize import root

from benchmarks import caspt2k_ri as ri
from electrolites.fic_mrcc import fic_mrcc
from electrolites.mrpt2_ref import FullSpace, class_operators, embed_ci

H4 = 'H 0 0 0; H 2 0 0; H 0 2.3 0; H 1.9 2.3 .1'
LIH = 'Li 0 0 0; H 0 0 3.1'
# geometry (bohr), charge, spin projection * 2, active electrons, active orbitals, frozen
CASES = {
    'h4': (H4, 0, 0, 2, 2, 0),
    'h4-3': (H4, 0, 0, 2, 3, 0),
    'h5': (H4+'; H .1 1.2 3.3', 0, 1, 3, 3, 0),
    'lih': (LIH, 0, 0, 2, 2, 0),
    'lih-fc': (LIH, 0, 0, 2, 2, 1),
    'lih-ion': (LIH, 1, 1, 1, 2, 0),
}


def reference(name, fitted=False):
    atom, charge, spin, ne, na, nf = CASES[name]
    mol = gto.M(atom=atom, charge=charge, spin=spin, basis='sto-3g', unit='Bohr', verbose=0)
    mf = scf.ROHF(mol)
    if fitted:
        mf = mf.density_fit(auxbasis='weigend')
    mf.kernel()
    if not mf.converged:
        raise RuntimeError('unconverged RHF')
    mc = mcscf.CASCI(mf, na, ne)
    mc.canonicalization = False
    mc.fcisolver.conv_tol = 1.e-14
    mc.kernel()
    if not np.all(mc.converged):
        raise RuntimeError('unconverged CASCI')
    return mc, nf


def _hamiltonian(mc, ne):
    """All-electron direct FCI Hamiltonian in the original CASCI MO frame."""
    c = mc.mo_coeff
    n = c.shape[1]
    fit = getattr(mc, 'with_df', None)
    if fit is None:
        eri = mc.mol.intor('int2e', aosym='s1')
    else:
        b = ri._three(mc.mol, fit.auxmol)
        eri = ri.four_index(b, ri._metric(fit.auxmol), fit.get_naoaux())
    g = np.einsum('ip,jq,kr,ls,ijkl->pqrs', c, c, c, c, eri, optimize=True)
    addr, h = fci.direct_spin1.pspace(c.T @ mc.get_hcore() @ c, g, n, ne, np=1000)
    order = np.argsort(addr)
    return h[np.ix_(order, order)]


def _basis(mc, nf, ref, sp, thresh):
    """Dense E_pq E_rs matrices and SVD of their actions on the CAS vector."""
    ops = class_operators(mc.ncore-nf, mc.ncas, sp.norb-mc.ncore-mc.ncas)
    ident = np.eye(len(ref)).reshape(-1, sp.na, sp.nb)
    basis, cluster, ranks = [], [], {}
    for name, products in ops.items():
        ranks[name] = 0
        if not products:
            continue
        matrices = []
        for (p, q), (r, s) in products:
            tmp = sp.apply(r+nf, s+nf, ident)
            matrix = sp.apply(p+nf, q+nf, tmp)
            matrices.append(matrix.reshape(len(ref), -1).T)
        a = np.asarray(matrices)
        u, w, v = np.linalg.svd(a @ ref, full_matrices=False)
        keep = w*w > thresh
        ranks[name] = int(np.sum(keep))
        basis.extend(v[keep])
        cluster.extend((u[:, keep].T/w[keep, None]) @ a.reshape(len(a), -1))
    return np.asarray(basis), np.asarray(cluster), ranks


def dense(mc, nf, thresh=1.e-6):
    n = mc.mo_coeff.shape[1]
    ref, ne = embed_ci(mc.ci, mc.ncore, mc.ncas, mc.nelecas, n)
    ref = ref.ravel()
    if len(ref) > 250:
        raise ValueError('dense benchmark limited to 250 determinants')
    sp = FullSpace(n, ne)
    h = _hamiltonian(mc, ne)
    basis, op, ranks = _basis(mc, nf, ref, sp, thresh)

    def evaluate(x):
        t = (x @ op).reshape(h.shape)
        commutator = h @ t-t @ h
        second = .5*(commutator @ t-t @ commutator)
        r = basis @ (h+commutator+second) @ ref
        return t, ref @ commutator @ ref, ref @ second @ ref, r

    # A dense finite-difference Newton solve independent of the DIIS iteration.
    solution = root(lambda x: evaluate(x)[-1], np.zeros(len(op)), tol=1.e-11)
    t, first, second, residual = evaluate(solution.x)
    if not np.linalg.norm(residual) < 1.e-9:
        raise RuntimeError(solution.message)
    psi = ref+t @ ref
    dm = fci.direct_spin1.make_rdm1(psi/np.linalg.norm(psi), n, ne)
    return ref @ h @ ref+mc.energy_nuc(), first, second, mc.mo_coeff @ dm @ mc.mo_coeff.T, ranks


def check(name, fitted=False, backend='cpu'):
    mc, nf = reference(name, fitted)
    e0, first, second, density, ranks = dense(mc, nf)
    r = fic_mrcc(mc, nfrozen=nf, density_fit=getattr(mc, 'with_df', None),
                 conv_tol=1.e-10, backend=backend)
    if not r.converged or ranks != r.class_dimensions:
        raise ArithmeticError(f'nonconvergence or rank mismatch {r} vs {ranks}')
    errors = np.array([abs(e0-r.e_ref), abs(first-r.e_linear), abs(second-r.e_quadratic),
                       np.max(abs(density-r.linearized_rdm1(True)))])
    return r, errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for case in args.case or CASES:
        result, errors = check(case, args.fit, 'gpu' if args.gpu else 'cpu')
        print(case, result.dimension, 'E', result.e_tot, 'errors', errors, flush=True)
        if not np.all(errors < 1.e-8):
            raise ArithmeticError('inconsistent quadratic FIC-MRCC')
