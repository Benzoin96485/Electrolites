"""Check every derivative matrix element using transported PySCF right actions.

No displaced left eigenvectors or state labels enter the finite difference.
The coordinate transport is independent of the production gradient code.
"""

import argparse

import numpy as np
from pyscf import gto
from scipy.linalg import block_diag, polar

from benchmarks.eom_degenerate import CASES, SHIFTS, action, calculate, directions, reference


def _rotations(a, b, core):
    """Map the undistorted occupied and virtual columns to the displaced ones."""
    s = gto.intor_cross('int1e_ovlp', b.mol, a.mol)
    u = not np.isscalar(a.nocc)
    mo = zip(a.mo_coeff, b.mo_coeff, a.nocc) if u else [(a.mo_coeff, b.mo_coeff, a.nocc)]
    occ, vir = [], []
    for old, new, no in mo:
        old, new = old[:, a.frozen or 0:], new[:, b.frozen or 0:]
        cross = new.T @ s @ old
        if core is None:
            o = polar(cross[:no, :no])[0]
        else:
            assert core == 0
            o = block_diag(polar(cross[:1, :1])[0], polar(cross[1:no, 1:no])[0])
        occ.append(o)
        vir.append(polar(cross[no:, no:])[0])
    return occ, vir


def _transport(obj, sector, v, o, p):
    """Apply a change of occupied/virtual frames to full right amplitudes."""
    x, y = obj.vector_to_amplitudes(v)
    u = not np.isscalar(obj.nocc)
    if not u:
        x, y = (x,), (y,)
    if sector == 'EE':
        a = tuple(h @ t @ r.T for h, r, t in zip(o, p, x))
        b = tuple(np.einsum('ip,jq,ar,bs,pqrs->ijab', o[i], o[j], p[i], p[j], t,
                            optimize=True)
                  for (i, j), t in zip(((0, 0), (0, 1), (1, 1)), y))
    else:
        if sector == 'IP':
            z, spins = o, ((0, 0, 0), (1, 0, 0), (0, 1, 1), (1, 1, 1))
        else:
            z, spins = p, ((0, 0, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1))
        a = tuple(h @ t for h, t in zip(z, x))
        b = tuple(np.einsum('ip,jq,kr,pqr->ijk', o[i], z[j], p[k], t, optimize=True)
                  for (i, j, k), t in zip(spins, y))
    return obj.amplitudes_to_vector(a, b) if u else obj.amplitudes_to_vector(a[0], b[0])


def _measure(a, b, r, core):
    """Evaluate L(0) U^-1 J(q) U R(0), projected in the displaced MO frame."""
    o, p = _rotations(a, b, core)
    obj, k, apply = action(b, r.sector, r.spin, core)
    other = np.ones(obj.vector_size(), dtype=bool)
    other[k] = False
    back = [t.T for t in o], [t.T for t in p]
    rows = []
    for x in r.right:
        v = _transport(obj, r.sector, x, o, p)
        np.testing.assert_allclose(v[other], 0., atol=1e-12)
        y = apply(v)
        y[other] = 0
        rows.append(_transport(obj, r.sector, y, *back))
    rel = r.left @ np.array(rows).T
    return np.stack((rel + b.e_tot*np.eye(len(rel)), rel))


def _field(mc, field, d):
    op = np.einsum('x,xij->ij', field, mc.mol.intor_symmetric('int1e_r', comp=3))
    if d.ndim == 4:
        c = mc.mo_coeff
        return np.einsum('ijpq,qp->ij', d, c.T @ op @ c)
    return sum(np.einsum('ijpq,qp->ij', d[:, :, s], c.T @ op @ c)
               for s, c in enumerate(mc.mo_coeff))


def check(name, *, fields=False):
    """Exercise asymmetric gauges so that transposed or symmetrized pairs fail."""
    a = reference(name)
    v = np.array([.6, -.8, 0.]) if fields else directions(name)[1]
    h = .0002 if fields else .001
    points = [reference(name, field=h*k*v) if fields else reference(name, h*k*v)
              for k in SHIFTS]
    for state in CASES[name]:
        m = state[2]
        s = np.eye(m)
        s[0, 0], s[0, 1], s[1, 0] = 1.7, .63, -.19
        r = calculate(a, state, basis=s)
        vals = np.array([_measure(a, b, r, state[-1]) for b in points])
        coarse = (vals[3] - vals[0])/(4*h)
        fine = (vals[2] - vals[1])/(2*h)
        limit = (4*fine - coarse)/3
        if fields:
            target = np.array([_field(a, v, d) for d in (r.dm1_matrix, r.difference_dm1_matrix)])
        else:
            target = np.array([r.directional_matrix(v, relative=t) for t in (False, True)])
        errs = [abs(y - target).max() for y in (coarse, fine, limit)]
        asym = abs(target - target.swapaxes(1, 2)).max()
        print(name, state, 'field' if fields else 'nuclear', 'matrix errors 2h h extrapolated',
              *errs, 'asymmetry', asym, flush=True)
        np.testing.assert_allclose(target, limit, atol=1e-7 if fields else 5e-8, rtol=0)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fields', action='store_true')
    p.add_argument('names', nargs='*')
    args = p.parse_args()
    for label in args.names or ['nh3', 'ch3', 'ch4']:
        check(label, fields=args.fields)
