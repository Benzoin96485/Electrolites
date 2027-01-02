"""State-specific frozen core in QD-NEVPT2 against full-electron determinants."""

import argparse
from copy import copy
from itertools import combinations

import numpy as np
from pyscf import fci
from pyscf.fci import cistring
from scipy.linalg import block_diag

from benchmarks import qd_nevpt_bloch as native
from benchmarks.caspt2k_orbitals import reference
from benchmarks.mrpt2_transitions import _axes, _fic, _sc
from electrolites.mrpt2_multistate import QDNEVPT2
from electrolites.nevpt2_density import density

CASES = tuple(k for k in native.CONTROLS if native.CASES[k][3])


def _embed(v, u, ne, nf):
    """Fill paired occupations and undo the ket rotation by determinant minors."""
    n = len(u)
    mask = (1 << nf)-1
    rows = [(cistring.make_strings(range(n), k) & mask) == mask for k in ne]
    x = np.zeros(tuple(map(len, rows)))
    x[np.ix_(*rows)] = v
    return fci.addons.transform_ci_for_orbital_rotation(x, n, ne, u.T)


def _column(mc, r, eri, j, nf, kind, *, core_orbitals='state'):
    # Start with the all-electron determinant Fock, then retransform
    # and dress the Hamiltonian of the chosen correlated subspace.
    c = mc.ncore
    u = np.eye(r.norb)
    gap = None
    if core_orbitals == 'state' and 0 < nf < c:
        eps, u[:c, :c] = np.linalg.eigh(r.fock[:c, :c])
        gap = eps[nf]-eps[nf-1]
    child = copy(mc)
    child.ci, child.e_tot = mc.ci[j], mc.e_tot[j]
    child.mo_coeff = mc.mo_coeff @ u
    ref, e = reference(child, dict(nfrozen=nf), eri)
    if kind == 'sc':
        u = u @ block_diag(np.eye(nf), _axes(ref, child, {}))
        child.mo_coeff = mc.mo_coeff @ u
        ref, e = reference(child, dict(nfrozen=nf), eri)
        total, _, psi = _sc(ref, e)
    elif kind == 'fic':
        total, _, psi = _fic(ref, e, {}, False)
    else:
        raise ValueError(kind)
    psi = _embed(psi, u, r.nelec, nf)
    first = psi/np.vdot(r.c0, psi)-r.c0
    return first, psi, total, u[:, :nf], gap


def _moments(pt, vectors, ne):
    errors = []
    mc = pt.mc
    c = mc.mo_coeff
    n = c.shape[1]
    nuclear = mc.mol.atom_charges() @ mc.mol.atom_coords()
    op = mc.mol.intor_symmetric('int1e_r', comp=3)
    for p, a in zip(pt.pts, vectors):
        d = density(p, pt.contraction)
        for q, b in zip(pt.pts, vectors):
            tr = p.transition(q, kind=pt.contraction)
            ov = np.vdot(a, b)
            # PySCF stores <q+ p>, and the public blocks use <p+ q>.
            ao = c @ np.array(fci.direct_spin1.trans_rdm1s(a, b, n, ne)).swapaxes(1, 2) @ c.T
            g = np.zeros((2, 2, len(c), len(c)))
            g[0, 0], g[1, 1] = ao
            mu = ov*nuclear-np.einsum('xpq,pq->x', op, ao.sum(axis=0))
            errors.append([abs(ov-tr.overlap), np.max(abs(g-tr.spin_blocks(True))),
                           np.max(abs(mu-tr.dipole())),
                           np.max(abs(d.dm1s_ao-ao)) if p is q else 0.])
    return np.max(errors, axis=0)


def dense(pt):
    """Project corrections only after embedding in the original common space."""
    mc = pt.mc
    nf = pt.nfrozen
    eri = native._integrals(mc)
    s = mc.mo_coeff.T @ mc._scf.get_ovlp()
    columns, bras, images, vectors, frozen, checks = [], [], [], [], [], []
    for j, p in enumerate(pt.pts):
        r, _ = reference(mc, dict(root=j, nfrozen=0), eri)
        t, v, total, f, gap = _column(mc, r, eri, j, nf, pt.contraction)
        a = s @ p.mo_coeff[:, :nf]
        checks.append([abs(total-pt.e_single[j]), abs(gap-p.frozen_gap),
                       np.max(abs(a @ a.T-f @ f.T))])
        bras.append(r.c0.ravel())
        images.append(r.full_space().apply_2e(r.h1, r.eri, r.c0).ravel())
        columns.append(t.ravel())
        vectors.append(v)
        frozen.append(f @ f.T)
    b = np.array(images) @ np.array(columns).T
    h = np.diag(mc.e_tot)+b
    overlap = np.array(bras) @ np.array(columns).T
    angle = max(np.linalg.norm(f-g, ord=2) for f, g in combinations(frozen, 2))
    errors = np.r_[np.max(checks, axis=0), np.max(abs(overlap)),
                   np.max(abs(h-pt.heff_bloch)),
                   np.max(abs(np.sort(np.linalg.eigvals(h))-np.sort(pt.bloch().e_tot))),
                   np.max(abs(np.linalg.eigvalsh((h+h.T)/2)-pt.e_tot))]
    if pt.pts[0]._h_ranges is None:
        errors = np.r_[errors, _moments(pt, vectors, r.nelec)]
    return angle, errors


def check(name, kind, *, fitted=False, backend='cpu', blocks=False, nfrozen=None):
    row = native.archived(name)
    mc = native.reference(name, row, fitted)
    nf = native.CASES[name][3] if nfrozen is None else nfrozen
    pt = QDNEVPT2(mc, nfrozen=nf, contraction=kind, backend=backend, core_orbitals='state',
                  h_class='blocks' if blocks else 'store', h_block_size=1)
    pt.kernel()
    angle, errors = dense(pt)
    orca = None
    if kind == 'sc' and not fitted and nf == native.CASES[name][3]:
        orca = native.native_errors(pt, pt.bloch(), row)
    return pt, angle, errors, orca


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=CASES, action='append')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--fit', action='store_true')
    p.add_argument('--blocks', action='store_true')
    args = p.parse_args()
    for name in args.case or CASES:
        for kind in ('sc', 'fic'):
            obj, sine, errors, orca = check(name, kind, fitted=args.fit, blocks=args.blocks,
                                             backend='gpu' if args.gpu else 'cpu')
            print(name, kind, 'max sin', sine, 'min gap', min(q.frozen_gap for q in obj.pts),
                  'errors', *errors)
            if orca is not None:
                print(name, 'ORCA', *orca)
