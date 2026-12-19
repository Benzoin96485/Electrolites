"""Compare core-PNO truncation and Hamiltonian rebuilding in the same CI space."""
from dataclasses import replace

import numpy as np

from . import rocis
from ._population import array_module, host
from ._rocis_matrix import transition_densities
from .ecd import gauge_origin

__all__ = ['analyze']


def _groups(dets, n, occupied):
    """Factor determinants into their occupied part and at most one virtual."""
    mask = (1 << occupied)-1
    groups = {}
    for row, det in enumerate(dets):
        alpha, beta = det % (1 << n), det >> n
        a, b = alpha >> occupied, beta >> occupied
        if a.bit_count()+b.bit_count() > 1:
            raise ValueError('expected at most one virtual electron')
        # Count the spin of the external particle separately. All occupied
        # orbitals precede it within that spin, so no permutation is needed.
        key = (alpha & mask, beta & mask, int(bool(a))-int(bool(b)))
        groups.setdefault(key, []).append(((a | b).bit_length()-1, row))
    return groups


def _embedding(full, reduced, info):
    """Exact Slater overlaps, including all open-shell spin recouplings."""
    u, dets, active = full
    v, other, slots = reduced
    xp = array_module(u)
    nocc = len(active)-len(info['virtual'])
    if (not np.array_equal(active[nocc:], info['virtual'])
            or not np.array_equal(active[:nocc], slots[:nocc])
            or not np.array_equal(slots[nocc:], info['slots'])):
        raise ValueError('inconsistent PNO embedding')
    left = _groups(dets, len(active), nocc)
    right = _groups(other, len(slots), nocc)
    lift = xp.zeros((len(dets), len(other)))
    rot = xp.asarray(info['rotation'])
    for key, columns in right.items():
        if key[-1] == 0:
            lift[left[key][0][1], columns[0][1]] = 1.
        else:
            i = xp.asarray([r for _, r in sorted(left[key])])
            j = xp.asarray([r for _, r in sorted(columns)])
            lift[i[:, None], j] = rot
    q = u.T @ lift @ v
    if not xp.allclose(q.T @ q, xp.eye(q.shape[1]), atol=1.e-9, rtol=0.):
        raise RuntimeError('the reduced CSFs do not form an isometry')
    return q


def _solve(h, transform, links, c, dipole, nroots):
    xp = array_module(c)
    w, x = xp.linalg.eigh(h)
    size = len(w) if nroots is None else nroots+1
    w, x = w[:size], x[:, :size]
    if not xp.isfinite(w).all() or float(xp.max(abs(h @ x-x*w))) > 1.e-8:
        raise RuntimeError('inconsistent ROCIS eigenproblem')
    gaps = w[1:]-w[0]
    if float(gaps[0]) < 1.e-8:
        raise ValueError('degenerate ROCIS initial state, use rocis.matrices')
    det = transform @ x
    density = transition_densities(det[:, 0], det[:, 1:], links, c.shape[1])
    r = c.T @ dipole @ c
    moments = density.reshape(size-1, -1) @ r.reshape(3, -1).T
    strength = (2./3)*gaps*(moments**2).sum(axis=1)
    return x, dict(dimension=len(h), ground_shift=float(w[0]), energy=host(gaps),
                   f_length=host(strength), reference_weight=float(x[0, 0]**2))


def _build(mf, nroots, orbwin, classes, block_size, stationarity_tol, limit, dftcis, pno):
    c, f, eri, specs, checks = rocis._prepare(
        mf, orbwin, classes, {0: nroots}, block_size, stationarity_tol, limit,
        'singles', dftcis=dftcis, pno=pno)
    h, u, dets, links, info = rocis._project(f, eri, specs[0])
    return h, (u, dets, info['active']), links, c, checks


def _point(full, reference, options, pno, dipole):
    h0, basis, x0 = full
    h, sub, links, c, checks = _build(**options, pno=pno)
    q = _embedding(basis, sub, checks['pno'])
    projected = q.T @ h0 @ q
    args = sub[0], links, c, dipole, options['nroots']
    xp = array_module(h)
    y, ritz = _solve(projected, *args)
    z, rebuilt = _solve(h, *args)
    overlap = x0.T @ q
    n = len(ritz['energy'])
    truncation = ritz['energy']-reference['energy'][:n]
    # Rayleigh-Ritz applies to ordered eigenvalues. Subtracting two
    # different CI ground energies need not preserve an upper bound.
    delta = ritz['ground_shift']-reference['ground_shift']
    if min(delta, delta+truncation.min()) < -1.e-8:
        raise RuntimeError('projected eigenvalues violate the variational bound')
    return dict(pno=checks['pno'], projected=ritz, rebuilt=rebuilt,
                truncation=truncation, rebuilding=rebuilt['energy']-ritz['energy'],
                total=rebuilt['energy']-reference['energy'][:n],
                matrix_error=float(xp.max(abs(h-projected))),
                retained_weight=host((overlap**2).sum(axis=1)),
                projected_overlap=host((overlap @ y)**2),
                rebuilt_overlap=host((overlap @ z)**2))


def analyze(mf, nroots=None, *, pno, cutoffs=None, dftcis=None, orbwin=None, classes=None,
            block_size=32, stationarity_tol=1.e-6, max_memory=None, origin='charge'):
    """Audit ordered spin-free excitation gaps and length strengths.

    The full virtual window is solved once. Each point first projects the
    full Hamiltonian, then compares to a fresh calculation on the same
    recanonicalized PNOs. Use a rocis.CorePNO configuration. cutoffs, if
    given, overrides its cutoff. nroots counts excited reference-spin
    roots, and must fit the smallest reduced space. None returns all.

    All energies are Hartree. Overlaps are squared, with full roots on
    rows and reduced roots on columns, including both ground states.
    retained_weight sums over the entire selected space regardless of
    nroots. Use sums over complete degenerate groups when comparing lines.
    With project_dft=True the rebuilt result uses the compact projection
    algorithm and rebuilding measures its numerical discrepancy. This dense
    validation calculation requires space for the full problem.
    """
    if not isinstance(pno, rocis.CorePNO):
        raise ValueError('pno requires a CorePNO selection')
    if cutoffs is None:
        selections = [pno]
    else:
        if (not isinstance(cutoffs, (tuple, list, np.ndarray)) or np.ndim(cutoffs) != 1
                or not len(cutoffs)):
            raise ValueError('cutoffs must be a nonempty sequence')
        selections = [replace(pno, cutoff=t) for t in cutoffs]
    rocis._requests(nroots, 0, 0)
    point = gauge_origin(mf.mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    limit = mf.max_memory if max_memory is None else max_memory
    options = dict(mf=mf, nroots=nroots, orbwin=orbwin, classes=classes, block_size=block_size,
                   stationarity_tol=stationarity_tol, limit=limit, dftcis=dftcis)
    h0, basis, links, c, checks = _build(**options, pno=None)
    xp = array_module(c)
    with mf.mol.with_common_orig(point):
        dipole = xp.asarray(mf.mol.intor_symmetric('int1e_r', comp=3))
    x0, ref = _solve(h0, basis[0], links, c, dipole, nroots)
    del links, c
    # Reserve full-space arrays and intermediates across the second solve.
    reserve = 1.e-6*(h0.nbytes+x0.nbytes+basis[0].nbytes+dipole.nbytes)
    if reserve >= limit:
        raise MemoryError('insufficient memory for the ROCIS convergence comparison')
    options['limit'] -= reserve
    points = [_point((h0, basis, x0), ref, options, sel, dipole) for sel in selections]
    return dict(reference=ref, points=points, backend='cpu' if xp is np else 'gpu',
                orbital_residual=checks['orbital_residual'], origin=point)
