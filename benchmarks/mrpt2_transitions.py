"""Independent determinant moments and SOC for three single-state PT2 models.

Run python -m benchmarks.mrpt2_transitions [--case beh2] [--fit] [--mixed] [--gpu] [--probe].
"""
import argparse
from copy import copy
from functools import partial

import numpy as np
from pyscf import fci
from pyscf.fci import cistring
from scipy.linalg import block_diag

from benchmarks import fic_mrci_transitions as ci
from benchmarks.caspt2k_orbitals import reference
from benchmarks.caspt2k_transitions import _explicit
from benchmarks.fic_nevpt_transitions import references
from electrolites import mrpt2_ref as det
from electrolites import somf
from electrolites.caspt2_gpu import CASPT2
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_transitions import state_interaction
from electrolites.nevpt2_density import density

# Two CASPT2 models and both contractions of NEVPT2 for each molecule.
MODELS = {
    'lih': [dict(), dict(ipea=.25, coupled=False, shift=.2)],
    'beh2': [dict(coupled=False, imag_shift=.15),
             dict(ipea=.25, ipea_basis='canonical', shift=.1, imag_shift=.12)],
    'water': [dict(shift=.13), dict(ipea=.25, imag_shift=.14)],
}


def _axes(r, mc, options):
    """External Fock axes and active axes of the IPEA correction."""
    c, n, f = r.ncore, r.ncas, r.nfrozen
    u = np.eye(r.norb)
    for s in (slice(0, c), slice(c+n, None)):
        e, w = np.linalg.eigh(r.fock[s, s])
        if np.any(np.diff(e) < 1.e-5):
            # Resolve the two pi virtuals of LiH with a quadrupole.
            mol = mc.mol
            z = mol.atom_charges()
            with mol.with_common_origin(z @ mol.atom_coords()/z.sum()):
                q = mol.intor_symmetric('int1e_rr').reshape(3, 3, mol.nao, mol.nao)
            deg = np.flatnonzero(np.diff(e) < 1.e-5)
            if len(deg) != 1:
                raise ValueError('multiple unresolved pairs in the control')
            pair = slice(deg[0], deg[0]+2)
            a = mc.mo_coeff[:, f:][:, s] @ w[:, pair]
            op = a.T @ (q[0, 0]+2.*q[1, 1]+3.*q[2, 2]) @ a
            w[:, pair] = w[:, pair] @ np.linalg.eigh(op)[1]
        u[s, s] = w
    if options.get('ipea'):
        a = slice(c, c+n)
        if options.get('ipea_basis', 'natural') == 'canonical':
            u[a, a] = np.linalg.eigh(r.fock[a, a])[1]
        else:
            d, w = np.linalg.eigh(r.dm1[a, a])
            # Exact occupation ties, e.g. the triplet's SOMOs.
            for group in np.unique(np.round(d, 10)):
                idx = np.flatnonzero(abs(d-group) < 1.e-9)
                if len(idx) > 1:
                    fock = w[:, idx].T @ r.fock[a, a] @ w[:, idx]
                    w[:, idx] = w[:, idx] @ np.linalg.eigh(fock)[1]
            u[a, a] = w
    return u


def _raw(r, cls, ops, rows, ipea):
    """Independent IPEA shift on the unorthogonalized determinant images."""
    index = dict(zip(ops, rows))
    d, n = np.diag(r.dm1), r.ncore
    act = range(n, n+r.ncas)
    raw, shifts = [], []
    for (p, q), (s, t) in ops:
        if (cls == 'B' and q == t and p < s) or (cls == 'F' and p == s and q < t):
            continue
        x = index[(p, q), (s, t)]
        penalty = sum(d[j] for j in (p, s) if j in act)
        penalty += sum(2.-d[j] for j in (q, t) if j in act)
        if (cls == 'E' and q != t) or (cls == 'G' and p != s):
            if cls == 'E':
                if q > t:
                    continue
                y = index[(p, t), (s, q)]
            else:
                if p > s:
                    continue
                y = index[(s, q), (p, t)]
            group = [x+y, x-y]
        else:
            group = [x]
        for v in group:
            raw.append(v)
            shifts.append(.5*ipea*penalty*np.vdot(v, v))
    return np.asarray(raw).reshape(len(raw), r.c0.size), np.asarray(shifts)


def _fic(r, e0, options, caspt2):
    """Projected Fock or Dyall operator in SVD bases of explicit images."""
    ops = det.class_operators(r.ncore, r.ncas, r.nvir)
    rows = r.vectors()
    bases, shifts, sizes = [], [], []
    for cls in det.CLASSES:
        raw, penalties = _raw(r, cls, ops[cls], rows[cls], options.get('ipea', 0.))
        u, s, vh = np.linalg.svd(raw, full_matrices=False)
        keep = s**2 > 1.e-6
        lift = u[:, keep]/s[keep]
        shifts.append(lift.T @ (penalties[:, None]*lift))
        bases.append(vh[keep])
        sizes.append(np.count_nonzero(keep))
    basis = np.vstack(bases)
    sp = r.full_space()
    if caspt2:
        v = sp.apply_1e(r.fock, basis.reshape(-1, sp.na, sp.nb))
        hv = v.reshape(basis.shape)-r.e0_fock*basis
    else:
        hv = r.h0_dyall(basis)[0]
    a = basis @ hv.T+block_diag(*shifts)
    idx = np.repeat(np.arange(len(sizes)), sizes)
    diag = np.where(idx[:, None] == idx, a, 0.)
    if not options.get('coupled', True) or not caspt2:
        a = diag
    rhs = basis @ sp.apply_2e(r.h1, r.eri, r.c0).ravel()
    shift = np.eye(len(rhs))*options.get('shift', 0.)
    lhs = a+shift
    if options.get('imag_shift'):
        lhs += options['imag_shift']**2*np.linalg.inv(diag+shift)
    x = np.linalg.solve(lhs, -rhs)
    psi = r.c0+(x @ basis).reshape(r.c0.shape)
    return e0+x @ (2.*rhs+a @ x), len(x), psi/np.linalg.norm(psi)


def _sc(r, e0):
    """Partition H|0> directly by spatial occupations outside the CAS."""
    sp = r.full_space()
    hc = sp.apply_2e(r.h1, r.eri, r.c0)
    alpha, beta = [cistring.make_strings(range(r.norb), k) for k in r.nelec]
    sectors = np.zeros_like(hc, dtype=int)
    for k in range(r.norb):
        if not r.ncore <= k < r.ncore+r.ncas:
            sectors = 3*sectors+((alpha[:, None] >> k) & 1)+((beta[None, :] >> k) & 1)
    central = sectors[np.unravel_index(abs(r.c0).argmax(), r.c0.shape)]
    vec = np.array([hc*(sectors == i) for i in np.unique(sectors) if i != central])
    norm = np.einsum('aij,aij->a', vec, vec)
    vec, norm = vec[norm > 1.e-30], norm[norm > 1.e-30]
    inv = -norm/np.einsum('aij,aij->a', vec, r.h0_dyall(vec)[0])
    psi = r.c0+np.einsum('a,aij->ij', inv, vec)
    return e0+inv @ norm, len(vec), psi/np.linalg.norm(psi)


def _state(control, model, options):
    mc = control.mc
    root, f = control.options['root'], control.options['nfrozen']
    args = dict(root=root, nfrozen=f)
    r, e0 = reference(mc, args, control.g)
    if options.get('ipea') or model == 'sc':
        u = _axes(r, mc, options)
        mc = copy(mc)
        mc.mo_coeff = mc.mo_coeff @ block_diag(np.eye(f), u)
        a = slice(r.ncore, r.ncore+r.ncas)
        mc.ci = fci.addons.transform_ci_for_orbital_rotation(r.ci, r.ncas, r.nelecas, u[a, a])
        mc.e_tot = e0
        r, e0 = reference(mc, dict(root=0, nfrozen=f), control.g)
    if model == 'sc':
        e, rank, psi = _sc(r, e0)
    else:
        e, rank, psi = _fic(r, e0, options, model == 'caspt2')
    return _explicit(mc, f, e, rank, r, psi)


def solve(control, model, options, backend='cpu', *, mc=None, root=None):
    cls = CASPT2 if model == 'caspt2' else FICNEVPT2
    mc = control.mc if mc is None else mc
    root = control.options['root'] if root is None else root
    pt = cls(mc, nfrozen=control.options['nfrozen'], root=root)
    pt.backend, pt.h_class, pt.conv_tol = backend, 'store', 1.e-11
    for key, value in options.items():
        setattr(pt, key, value)
    pt.kernel()
    if not pt.converged:
        raise ArithmeticError('PT2 solver did not converge')
    return pt


def check(name, fitted, model, options, backend='cpu', probe=False, *, mixed=False):
    kind = 'sc' if model == 'sc' else 'fic'
    inputs = references(name, fitted, mixed)
    roots, refs, errors = [], [], []
    for control, mc, root, _ in inputs:
        pt = solve(control, model, options, backend, mc=mc, root=root)
        if mixed:
            control.mc.e_tot = mc.e_states[root]
        ref = _state(control, model, options)
        if model == 'sc':
            weight = density(pt, 'sc').reference_weight
            energy = pt.e_tot_sc
        else:
            if ref.rank != sum(s.rank*s.next for s in pt._subs):
                raise ArithmeticError('inconsistent rank in the determinant comparison')
            weight = 1./(1.+pt.norm)
            energy = pt.e_tot
        roots.append(pt)
        refs.append(ref)
        errors.append([abs(energy-ref.energy), abs(weight-ref.weight)])
    mf = inputs[0][0].mc._scf
    c = mf.mo_coeff
    pairs = []
    for i in range(3):
        for j in range(3):
            tr = roots[i].transition(roots[j], kind=kind)
            ov, g = ci.blocks(refs[i].state, refs[j].state, len(c))
            pairs.append([abs(ov-tr.overlap), np.max(abs(c @ g @ c.T-tr.spin_blocks(True)))])
    if probe:
        a = np.random.default_rng(255).normal(size=(3, len(c), len(c)))
        z = (a-a.swapaxes(-1, -2))*1.e-4
    else:
        z = somf.somf_integrals(mf.mol, mf.make_rdm1(), method='exact')
    so, soc = ci.soc_test(mf, refs[0].state, refs[2].state, [roots[0], roots[2]], z,
                          solve=partial(state_interaction, kind=kind),
                          energies=[refs[0].energy, refs[2].energy])
    return roots, refs, so, z, np.r_[np.max(errors, axis=0), np.max(pairs, axis=0), soc]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=MODELS, action='append')
    parser.add_argument('--fit', action='store_true')
    parser.add_argument('--mixed', action='store_true')
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    for case in args.case or MODELS:
        models = [('caspt2', k) for k in MODELS[case]]+[('fic', {}), ('sc', {})]
        for model, options in models:
            roots, refs, _, _, errors = check(case, args.fit, model, options,
                                              'gpu' if args.gpu else 'cpu', args.probe,
                                              mixed=args.mixed)
            kind = 'sc' if model == 'sc' else 'fic'
            ov = roots[0].transition(roots[1], kind=kind).overlap
            sep = max(abs(r.energy-r.rayleigh) for r in refs)
            print(case, model, options, 'singlet overlap', ov, 'energy vs Rayleigh', sep,
                  'errors', errors.tolist(), flush=True)
            if np.max(errors) > 1.e-8:
                raise ArithmeticError('inconsistent PT2 transitions')
