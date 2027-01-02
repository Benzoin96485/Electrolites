"""Joint MS-MR XMS-CASPT2 on A100 against SVD of all excited determinants."""

import argparse
from copy import copy

import numpy as np

from benchmarks import qd_nevpt_bloch as native
from benchmarks.caspt2k_orbitals import reference
from benchmarks.mrpt2_transitions import _raw
from benchmarks.ms_caspt2_transitions import CASES, _rotation
from benchmarks.qd_nevpt_core import _embed
from benchmarks.qd_nevpt_transitions import _all_orders
from electrolites import mrpt2_ref as det
from electrolites import nevpt2_density as N
from electrolites.mrpt2_multistate import MSCASPT2

MODES = {'real': dict(shift=.2), 'imag': dict(shift=.1, imag_shift=.12),
         'diagonal': dict(coupled=False, shift=.2), 'bare': {}}


def _direct_columns(cis, ne, dims, raw):
    """Expand arbitrary joint excitations for small determinant controls."""
    nc, a = dims['c'], dims['a']
    n = sum(dims[k] for k in "cav")
    numbers = tuple(k+nc for k in ne)
    sp = det.FullSpace(n, numbers)
    z = np.array([det.embed_ci(c, nc, a, ne, n)[0] for c in cis])
    y = np.zeros_like(z)
    off = dict(zip('ijtuvab', [0, 0, nc, nc, nc, nc+a, nc+a]))
    for name, v in raw.items():
        pq, rs, axes = N.CLASSES[name]
        for ix in np.ndindex(v.shape[2:]):
            idx = {name: value+off[name] for name, value in zip(axes, ix)}
            p, q, r, s = [idx[k] for k in pq+rs]
            images = sp.apply(p, q, sp.apply(r, s, z))
            y += np.einsum('ij,jpq->ipq', v[(slice(None), slice(None))+ix], images)

    return z, y, numbers


def _basis(refs):
    """Orthonormal union over sources, one SVD per class."""
    r = refs[0]
    ops = det.class_operators(r.ncore, r.ncas, r.nvir)
    vectors = [a.vectors() for a in refs]
    rows, idx = [], []
    for k, name in enumerate(det.CLASSES):
        images = [_raw(a, name, ops[name], v[name], 0.)[0] for a, v in zip(refs, vectors)]
        _, s, v = np.linalg.svd(np.vstack(images), full_matrices=False)
        live = s**2 > 1.e-6
        rows.append(v[live])
        idx.extend([k]*np.count_nonzero(live))
    return np.vstack(rows), np.array(idx)


def _systems(refs, options):
    """Apply the common Fock Hamiltonian in the union of the excited spaces."""
    f = np.mean([r.fock for r in refs], axis=0)
    sp = refs[0].full_space()
    z, idx = _basis(refs)
    fz = sp.apply_1e(f, z.reshape(-1, sp.na, sp.nb)).reshape(z.shape)
    ff = z @ fz.T
    eye = np.eye(len(ff))
    shift, imag = options.get('shift', 0.), options.get('imag_shift', 0.)
    diag = np.where(idx[:, None] == idx, ff, 0.)
    h0 = ff if options.get('coupled', True) else diag
    systems = []
    for r in refs:
        f0 = np.vdot(f, r.dm1)
        v = z @ sp.apply_2e(r.h1, r.eri, r.c0).ravel()
        a = h0-f0*eye
        lhs = a+shift*eye
        if imag:
            lhs += imag**2*np.linalg.inv(diag+(shift-f0)*eye)
        systems.append((lhs, v, a, diag+(shift-f0)*eye))
    return z, systems


def _first(refs, options):
    z, systems = _systems(refs, options)
    cols, corr = [], []
    for r, (lhs, v, a, _) in zip(refs, systems, strict=True):
        x = np.linalg.solve(lhs, -v)
        corr.append(np.vdot(x, 2*v+a @ x))
        cols.append((x @ z).reshape(r.c0.shape))
    return cols, np.array(corr), len(z)


def _rotated(ms):
    mc = ms.mc
    eri = native._integrals(mc)
    original = [reference(mc, dict(root=j, nfrozen=0), eri)[0] for j in range(len(mc.ci))]
    u = _rotation(original, ms)
    h = u.T @ np.diag(mc.e_tot) @ u
    refs = []
    for j in range(len(u)):
        child = copy(mc)
        child.ci = sum(v*c for v, c in zip(u[:, j], mc.ci))
        child.e_tot = h[j, j]
        refs.append(reference(child, dict(nfrozen=ms.nfrozen), eri)[0])
    return original, refs, u, h


def _vectors(ms, opts):
    original, refs, u, h = _rotated(ms)
    ne, n = original[0].nelec, original[0].norb
    cols, corr, rank = _first(refs, opts)
    y = np.array([_embed(x, np.eye(n), ne, ms.nfrozen).ravel() for x in cols])
    z = u.T @ np.array([r.c0.ravel() for r in original])
    images = [r.full_space().apply_2e(r.h1, r.eri, r.c0).ravel() for r in original]
    b = u.T @ np.array(images) @ y.T
    np.fill_diagonal(b, corr)
    h += b
    e, v = np.linalg.eigh((h+h.T)/2)
    if np.min(np.diff(e)) < 1.e-7:
        raise ArithmeticError('control requires isolated roots')
    v *= np.sign(np.einsum('ij,ij->j', v, ms.si))
    return rank, h, z, y, e, v, ne


def _control(ms, opts):
    rank, h, z, y, e, v, ne = _vectors(ms, opts)
    return rank, h, e, y @ y.T, _all_orders(z, y, v, ms.mc.mo_coeff, ne)


def check(name, mode, *, fitted=False):
    mc = native.reference(name, native.archived(name), fitted)
    options = MODES[mode]
    ms = MSCASPT2(mc, xms=True, msmr=True, backend='gpu', h_class='store', conv_tol=1.e-11,
                  nfrozen=native.CASES[name][3], **options)
    ms.kernel()
    if not ms.converged:
        raise ArithmeticError('MS-MR solution did not converge')
    rank, h, e, g, targets = _control(ms, options)
    if rank != sum(s.rank*s.next for s in ms.pts[0]._subs):
        raise ArithmeticError('determinant and internal contraction ranks disagree')
    nuclear = mc.mol.atom_charges() @ mc.mol.atom_coords()
    pos = mc.mol.intor_symmetric('int1e_r', comp=3)
    errors, results = [], {}
    for order, target in targets.items():
        d = results[order] = ms.state_densities(order)
        dip = np.eye(len(e))[:, :, None]*nuclear-np.einsum('ijqp,xpq->ijx', target, pos)
        errors.append([np.max(abs(h-ms.heff_raw)), np.max(abs(e-d.e_tot)),
                       np.max(abs(d.gram-g)) if d.gram is not None else 0.,
                       np.max(abs(d.dm1_ao-target)), np.max(abs(d.dipole()-dip))])
    return ms, rank, results, np.array(errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--mode', choices=MODES, action='append')
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    for name in args.case or CASES:
        for mode in args.mode or ('real', 'imag', 'diagonal'):
            ms, rank, results, errors = check(name, mode, fitted=args.fit)
            print(name, mode, rank, 'errors', *errors.max(axis=0), 'gram',
                  *results['full'].gram[0], 'dipole', *results['full'].dipole()[0, 1])
