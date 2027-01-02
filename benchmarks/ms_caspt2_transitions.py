"""Independent full-electron MS, XMS, XDW, RMS and MS-CASPT2-K densities."""

import argparse
from copy import copy

import numpy as np
from pyscf import fci
from scipy.linalg import block_diag

from benchmarks import qd_nevpt_bloch as native
from benchmarks.caspt2k_orbitals import determinants, reference
from benchmarks.mrpt2_transitions import _axes, _fic
from benchmarks.qd_nevpt_core import _embed
from benchmarks.qd_nevpt_transitions import _all_orders
from electrolites.mrpt2_multistate import MSCASPT2

CASES = ('h4', 'beh2', 'ch2-small-fc', 'water-fc')
MODELS = {'ms': {}, 'xms': dict(xms=True), 'xdw': dict(zeta=5.), 'rms': dict(zeta=np.inf),
          'ms-k': dict(h0='koopmans', active_basis='canonical')}


def _rotation(original, solved):
    if not solved.xms and solved.zeta is None:
        return np.eye(len(original))
    avg = np.mean([r.fock for r in original], axis=0)
    # Project the entire all-electron one-body operator onto the original roots.
    z = np.array([r.c0.ravel() for r in original])
    images = [r.full_space().apply_1e(avg, r.c0).ravel() for r in original]
    m = z @ np.array(images).T
    e, u = np.linalg.eigh((m+m.T)/2)
    if np.min(np.diff(e)) < 1.e-7:
        raise ArithmeticError('control requires separated Fock eigenvalues')
    # Only relative signs, independent of the signs of final mixed states.
    u *= np.sign(np.einsum('ij,ij->j', u, solved.u_xms))
    return u


def _averages(states, h_ref, model):
    n = len(states)
    weights = np.eye(n)
    if model == 'xms':
        weights[:] = 1./n
    elif model == 'xdw':
        gap = np.subtract.outer(np.diag(h_ref), np.diag(h_ref))
        weights = np.exp(-MODELS[model]['zeta']*gap**2)
        weights /= weights.sum(axis=1)[:, None]
    elif model == 'rms' and np.min(np.diff(np.sort(np.diag(h_ref)))) < 1.e-7:
        raise ArithmeticError('control requires separated RMS energies')
    densities = [fci.direct_spin1.make_rdm1(r.ci, r.ncas, r.nelecas) for r in states]
    return np.einsum('ij,jpq->ipq', weights, densities)


def _column(child, nf, eri, dm, model, options):
    r, e0 = reference(child, dict(nfrozen=nf), eri)
    u = np.eye(r.norb+nf)
    if model == 'ms-k':
        args = {**MODELS[model], **options, 'nfrozen': nf}
        total, _, r, psi = determinants(child, args, eri, state=True)
    else:
        # The Fock density can differ from the actual density defining <J|F|J>.
        a = slice(r.ncore, r.ncore+r.ncas)
        d = r.dm1.copy()
        d[a, a] = dm
        f = r.h1+np.einsum('pqrs,rs->pq', r.eri, d)-.5*np.einsum('prsq,rs->pq', r.eri, d)
        r.fock, r.e0_fock = f, np.vdot(r.dm1, f)
        # Omitting duplicate B/F pairs gives a nonorthogonal raw
        # transformation under orbital rotations. With a nonzero metric
        # cutoff even unshifted SVD projections can therefore depend on
        # the axes used before truncation.
        if options.get('ipea') or options.get('canonical_active', True):
            if options.get('ipea') and options.get('ipea_density') == 'fock':
                r.dm1 = d
            v = _axes(r, child, options)
            if not options.get('ipea'):
                v[a, a] = np.linalg.eigh(f[a, a])[1]
            u = block_diag(np.eye(nf), v)
            rot = copy(child)
            rot.mo_coeff = child.mo_coeff @ u
            rot.ci = fci.addons.transform_ci_for_orbital_rotation(
                r.ci, r.ncas, r.nelecas, v[a, a])
            x, _ = reference(rot, dict(nfrozen=nf), eri)
            x.fock, x.e0_fock = v.T @ f @ v, r.e0_fock
            x.dm1 = v.T @ r.dm1 @ v
            r = x
        total, _, psi = _fic(r, e0, options, True)
    t = psi/np.vdot(r.c0, psi)-r.c0
    return total, _embed(t, u, tuple(k+nf for k in r.nelec), nf)


def _vectors(pt, model, options):
    mc = pt.mc
    eri = native._integrals(mc)
    refs = [reference(mc, dict(root=j, nfrozen=0), eri)[0] for j in range(len(mc.ci))]
    u = _rotation(refs, pt)
    h = u.T @ np.diag(mc.e_tot) @ u
    states = []
    for j, e in enumerate(np.diag(h)):
        child = copy(mc)
        child.ci = sum(v*c for v, c in zip(u[:, j], mc.ci))
        child.e_tot = e
        states.append(child)
    dms = _averages(states, h, model)
    totals, vecs = zip(*[_column(c, pt.nfrozen, eri, d, model, options)
                         for c, d in zip(states, dms)])
    y = np.array(vecs).reshape(len(h), -1)
    z = u.T @ np.array([r.c0.ravel() for r in refs])
    images = [r.full_space().apply_2e(r.h1, r.eri, r.c0).ravel() for r in refs]
    b = u.T @ np.array(images) @ y.T
    h += b
    # Shifted diagonal energies use the Hylleraas functional.
    np.fill_diagonal(h, totals)
    e, v = np.linalg.eigh((h+h.T)/2)
    if np.min(np.diff(e)) < 1.e-7:
        raise ArithmeticError('control requires isolated mixed roots')
    v *= np.sign(np.einsum('ij,ij->j', v, pt.si))
    return h, z, y, e, v, refs[0].nelec


def _solve(pt, model, options):
    h, z, y, e, v, ne = _vectors(pt, model, options)
    return h, e, y @ y.T, _all_orders(z, y, v, pt.mc.mo_coeff, ne)


def check(name, model, options, *, fitted=False, backend='cpu'):
    mc = native.reference(name, native.archived(name), fitted)
    pt = MSCASPT2(mc, backend=backend, nfrozen=native.CASES[name][3],
                  conv_tol=1.e-11, h_class='store', **MODELS[model], **options)
    pt.kernel()
    if not pt.converged:
        raise ArithmeticError('energy solver did not converge')
    raw, energies, gram, targets = _solve(pt, model, options)
    pos = mc.mol.intor_symmetric('int1e_r', comp=3)
    nuclear = mc.mol.atom_charges() @ mc.mol.atom_coords()
    results, errors = {}, []
    for order, target in targets.items():
        d = results[order] = pt.state_densities(order)
        dip = np.eye(len(energies))[:, :, None]*nuclear-np.einsum('ijqp,xpq->ijx', target, pos)
        errors.append([np.max(abs(raw-pt.heff_raw)), np.max(abs(d.e_tot-energies)),
                       np.max(abs(d.gram-gram)) if d.gram is not None else 0.,
                       np.max(abs(d.dm1_ao-target)), np.max(abs(d.dipole()-dip))])
    return pt, results, np.array(errors)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', choices=CASES, action='append')
    p.add_argument('--model', choices=MODELS, action='append')
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--fit', action='store_true')
    p.add_argument('--shift', type=float, default=.2)
    p.add_argument('--imag', type=float, default=0.)
    p.add_argument('--ipea', type=float, default=0.)
    p.add_argument('--fock-ipea', action='store_true')
    p.add_argument('--diagonal', action='store_true')
    args = p.parse_args()
    opts = dict(shift=args.shift, imag_shift=args.imag, ipea=args.ipea, coupled=not args.diagonal,
                ipea_density='fock' if args.fock_ipea else 'state')
    for name in args.case or CASES:
        for model in args.model or MODELS:
            if model == 'ms-k' and args.ipea:
                continue
            pt, out, errors = check(name, model, opts, fitted=args.fit,
                                    backend='gpu' if args.gpu else 'cpu')
            print(name, model, 'errors', *errors.max(axis=0),
                  'gram', *out['full'].gram[0], 'dipole', *out['full'].dipole()[0, 1])
