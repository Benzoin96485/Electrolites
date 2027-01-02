"""Check signed PCG against explicit determinant equations for XMS BeH2."""

import argparse

import numpy as np
from pyscf import fci

from benchmarks.msmr_caspt2_transitions import _rotated, _systems, check
from electrolites import mrpt2_ref as det
from electrolites import nevpt2_density as N
from electrolites._msmr_density import _raw
from electrolites._population import host


def images(cis, ne, dims, raw):
    """Apply every raw O_P to all embedded CAS source states at once."""
    nc, a = dims['c'], dims['a']
    n = sum(dims[k] for k in 'cav')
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
            columns = sp.apply(p, q, sp.apply(r, s, z))
            y += np.einsum('ij,jpq->ipq', v[(slice(None), slice(None))+ix], columns)
    return z, y


def _columns(ms):
    """Apply the raw excitation operators, then undo orbital rotations."""
    p, = ms.pts
    amps = {name: host(value) for name, value in _raw(p).items()}
    _, y = images(p.ci_ms, p.nelecas, p._data.dims, amps)
    nf = p.nfrozen
    s = p.mol.intor_symmetric('int1e_ovlp')
    u = p.mo_coeff[:, nf:].T @ s @ p.mc.mo_coeff[:, nf:]
    ne = tuple(k+p.mc.ncore-nf for k in p.nelecas)
    return np.array([fci.addons.transform_ci_for_orbital_rotation(
        v, len(u), ne, u).ravel() for v in y])


def _positive_only(a, v, d):
    """Reproduce the former sign restriction in this independent basis."""
    x = np.linalg.solve(d, -v)
    r = -v-a@x
    p = np.linalg.solve(d, r)
    rz = r@p
    for _ in range(100):
        if np.linalg.norm(r) < np.linalg.norm(v)*1.e-11:
            break
        w = a@p
        pap = p@w
        alpha = rz/pap if pap > 0. else 0.
        x += alpha*p
        r -= alpha*w
        z = np.linalg.solve(d, r)
        next_rz = r@z
        p = z + (next_rz/rz if rz > 0. else 0.)*p
        rz = next_rz
    return np.linalg.norm(a@x+v)/np.linalg.norm(v)


def audit(ms):
    """Certify the unshifted solutions using no internal sigma products."""
    _, refs, _, _ = _rotated(ms)
    z, systems = _systems(refs, {})
    actual = _columns(ms)
    rows = []
    for y, (a, v, _, d) in zip(actual, systems, strict=True):
        ev = np.linalg.eigvalsh(a)
        direct = np.linalg.solve(a, -v)
        residual = np.linalg.norm(a@(z@y) + v)/np.linalg.norm(v)
        rows.append((ev[0], np.min(abs(ev)), np.linalg.cond(a),
                     _positive_only(a, v, d), residual, np.linalg.norm(y-direct@z)))
    return np.array(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', action='store_true')
    args = parser.parse_args()
    ms, rank, _, errors = check('beh2', 'bare', fitted=args.fit)
    p, = ms.pts
    print('BeH2 rank', rank, 'errors', *errors.max(axis=0))
    print('cycles', p.cycles, 'signed', p.signed_steps, 'relative', p.relative_residual_norm)
    print('minimum eigenvalue, minimum magnitude, condition, old |r|/|v|, '
          'current |r|/|v|, wavefunction error')
    for i, row in enumerate(audit(ms)):
        print('root', i, *row)
