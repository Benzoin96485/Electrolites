"""Independent fields and geometry derivatives for small CASPT2-K references.

Run with python -m benchmarks.caspt2k_orbitals [--case water] [--gpu] [--cartesian].
All displaced energies are built from determinants and solved densely on
the host. Only the central analytic calculation uses the production kernel.
"""
import argparse

import numpy as np
from scipy.linalg import block_diag

from benchmarks import fic_nevpt_eri as two
from benchmarks import fic_nevpt_nuclear as geometry
from benchmarks import fic_nevpt_relax as one
from benchmarks.caspt2k_response import checkpoint, solve
from electrolites import mrpt2_ref as det

CASES = {
    'ch2': ('casci', dict(nfrozen=1, active_basis='reference')),
    'beh2': ('rhf', dict(nfrozen=1, active_basis='natural')),
    'beh2-casscf': ('casscf', dict(nfrozen=1, active_basis='natural', shift=.15, imag_shift=.12)),
    'water': ('rhf', dict(nfrozen=1, active_basis='canonical', root=1)),
    'nh2': ('casscf', dict(nfrozen=1, active_basis='canonical')),
}


def molecule(name):
    if name == 'ch2':
        return checkpoint()
    if name == 'water':
        return one.canonical(one.H2O, 3, 4, root=1)
    if name == 'nh2':
        return one.optimized(one.NH2, 3, 3, canonicalize=True)
    if name == 'beh2-casscf':
        return one.optimized(canonicalize=True)
    if name == 'beh2':
        return one.canonical()
    raise KeyError(name)


def reference(mc, options, eri=None):
    """Determinant reference, including a common two-electron fit if supplied."""
    root, f = options.get('root', 0), options['nfrozen']
    mo, n, nc = mc.mo_coeff, mc.ncas, mc.ncore-f
    ci = mc.ci[root] if isinstance(mc.ci, (list, tuple)) else mc.ci
    h = mc.get_hcore()
    r = det.Reference(mc.mol, mo, ci, nc, n, mc.nelecas, f, h1ao=h)
    if eri is not None:
        # A two-body test changes the frozen potential and both ordinary
        # Fock and Koopmans fits as well as the right-hand side.
        h = mo.T @ h @ mo
        g = np.einsum('ip,jq,kr,ls,ijkl->pqrs', mo, mo, mo, mo, eri, optimize=True)
        v = (2.*np.einsum('pqii->pq', g[:, :, :f, :f]) -
             np.einsum('piiq->pq', g[:, :f, :f]))
        r.efrozen = 2.*np.trace((h+.5*v)[:f, :f])
        r.h1 = (h+v)[f:, f:]
        r.eri = g[f:, f:, f:, f:]
        r.fock = (r.h1 + np.einsum('pqrs,rs->pq', r.eri, r.dm1)
                  - .5*np.einsum('prsq,rs->pq', r.eri, r.dm1))
        r.e0_fock = np.sum(r.dm1*r.fock)
    e0 = r.energy_ref()
    if abs(e0-np.atleast_1d(mc.e_tot)[root]) > 1.e-10:
        raise ArithmeticError('the displaced determinant reference changed')
    return r, e0


def determinants(mc, options, eri=None, *, state=False):
    """Build the perturbed Hamiltonian and optionally the normalized first-order state."""
    r, e0 = reference(mc, options, eri)
    nc, n = r.ncore, r.ncas
    a = slice(nc, nc+n)
    u = np.eye(n)
    if options['active_basis'] == 'canonical':
        _, u = np.linalg.eigh(r.fock[a, a])
    if options['active_basis'] == 'natural':
        occ, u = np.linalg.eigh(r.dm1[a, a])
        if np.min(np.diff(occ)) < 1.e-4:
            raise ValueError('the determinant control needs distinct natural occupations')
    s, b, v = r.build('caspt2k', treg=options.get('treg', .01), u=u)
    w = {k: det.orthonormal_basis(s[k], thresh=1.e-6, scaled=False) for k in det.CLASSES}
    m = [[w[k].T @ b[k, j] @ w[j] for j in det.CLASSES] for k in det.CLASSES]
    diag = block_diag(*[x[i] for i, x in enumerate(m)])
    a = np.block(m) if options.get('coupled', True) else diag
    rhs = np.concatenate([w[k].T @ v[k] for k in det.CLASSES])
    shift = options.get('shift', 0.)*np.eye(len(rhs))
    lhs = a+shift
    if options.get('imag_shift'):
        lhs += options['imag_shift']**2*np.linalg.inv(diag+shift)
    x = np.linalg.solve(lhs, -rhs)
    energy = e0 + (2.*rhs+a @ x) @ x
    if state:
        rows = r.vectors()
        basis = np.concatenate([w[k].T @ rows[k] for k in det.CLASSES])
        psi = r.c0.ravel()+x @ basis
        return energy, len(rhs), r, (psi/np.linalg.norm(psi)).reshape(r.c0.shape)
    return energy, len(rhs)


def check(mc, reference, options, pt, derivatives, kind, op, step):
    """Reoptimize each perturbed state and rebuild its full contraction."""
    root = options.get('root', 0)
    if kind == 'one':
        target = derivatives.one_body(op, ao_repr=True)
    elif kind == 'two':
        target = derivatives.two_body(op, ao_repr=True)
        base = mc.mol.intor('int2e', aosym='s1')
    elif kind == 'coord':
        target = np.sum(derivatives.nuclear_gradient()*op)
    else:
        raise ValueError(kind)
    overlaps = []
    size = sum(s.rank*s.next for s in pt._subs)

    def field(t):
        eri = None
        if kind == 'one':
            m, overlap = one._solve(mc, root, mc.get_hcore()+t*op, reference)
        elif kind == 'two':
            eri = base+t*op
            m, overlap = two._solve(mc, reference, eri, root)
        else:
            m, overlap = geometry.displaced(mc, reference, root, t*op)
        overlaps.append(overlap)
        e, count = determinants(m, options, eri)
        if count != size:
            raise ArithmeticError('the perturbation changed the retained rank')
        return e

    def central(h):
        return (field(h)-field(-h))/(2.*h)

    coarse, fine = central(step), central(step/2.)
    return target, np.array([coarse, fine, (4.*fine-coarse)/3.]) - target, min(overlaps)


def run(name, backend, cartesian=False):
    mc = molecule(name)
    reference, options = CASES[name]
    pt = solve(mc, backend, **options)
    p = pt.integral_derivatives(reference)
    e, count = determinants(mc, options)
    print(name, 'energy error', pt.e_tot-e, 'rank', count, 'orbital gap', p.orbital_gap,
          'dipole', p.dipole(), flush=True)
    if abs(e-pt.e_tot) > 1.e-9:
        raise ArithmeticError('inconsistent unperturbed energies')
    tests = [('one', one.external_operator(mc), .0002),
             ('two', two.operator(mc), .00005),
             ('two', two.operator(mc, shift=True), .0002)]
    if reference != 'casci':
        direction = np.random.default_rng(42).normal(size=(mc.mol.natm, 3))
        tests.append(('coord', direction/np.linalg.norm(direction), .002))
        if cartesian:
            tests.extend(('coord', x.reshape(-1, 3), .002)
                         for x in np.eye(direction.size))
    for kind, op, step in tests:
        value, err, overlap = check(mc, reference, options, pt, p, kind, op, step)
        print(name, kind, 'derivative', value, 'errors', err, 'overlap', overlap, flush=True)
        if abs(err[-1]) > 1.e-7 or overlap < .99:
            raise ArithmeticError(f'{name} {kind} check failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=CASES, action='append')
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--cartesian', action='store_true', help='also check all gradient components')
    args = parser.parse_args()
    for key in args.case or CASES:
        run(key, 'gpu' if args.gpu else 'cpu', args.cartesian)
