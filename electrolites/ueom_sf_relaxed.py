"""Relaxed DF-EOM-SF-CCSD populations and natural difference orbitals.

The reference is the correlated DF-UCCSD state. Both densities are
stationary energy derivatives. For ordered, unrelaxed transition densities
and NTOs use ueom_sf_density instead. See docs/M3_UEOM_SF_RELAXED.md.
"""
from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np

from . import excited_population, ueom_sf_grad
from ._state_population import NDO, _metric, _spin, _transpose
from ._ueom_sf_left import SpinFlipPairs, _slices


__all__ = ['State', 'NDO', 'solve', 'from_pairs']


@dataclass(frozen=True)
class State:
    """One isolated SF state relative to its DF-UCCSD parent.

    ground and excited are full AO density pairs with alpha first. The
    corresponding _mo matrices include frozen occupied orbitals and use
    the separate spin bases in mo_coeff. All arrays are on the host.
    Energies and residuals are in Eh. The index is zero based.
    """

    mol: object
    index: int
    delta_ms: int
    energy: float
    excitation: float
    mo_coeff: np.ndarray
    ground: np.ndarray
    excited: np.ndarray
    ground_mo: np.ndarray
    excited_mo: np.ndarray
    ground_density_error: float
    density_error: float
    gap: float
    right_residual: float
    left_residual: float

    @property
    def difference(self):
        """Relaxed target minus parent, in the common AO basis."""
        return self.excited - self.ground

    @property
    def difference_mo(self):
        """Relaxed target minus parent, in each spin's own MO basis."""
        return self.excited_mo - self.ground_mo

    def _ndo(self, spin_resolved, root, inverse):
        diff = root @ _spin(self.difference, spin_resolved) @ root
        w, v = np.linalg.eigh(.5*(diff + _transpose(diff)))
        return NDO(w, inverse @ v)

    def ndo(self, *, spin_resolved=False):
        """Return signed occupations and S-orthonormal AO orbitals.

        The default diagonalizes the total density change. Request
        spin_resolved=True for separate alpha and beta decompositions.
        """
        _, root, inverse = _metric(self.mol, np)
        return self._ndo(spin_resolved, root, inverse)

    def analyze(self, *, methods=('mulliken', 'lowdin'), spin_resolved=False,
                grids=None, level=3, proatoms='auto', block_size=32768):
        """Partition both states and their attachment and detachment densities.

        Always report alpha and beta populations, charges (Z - N) and
        spin populations (N_alpha - N_beta). spin_resolved selects only
        how to split the density change. Per-spin population errors are
        the sums over atoms minus the exact electron counts.
        """
        methods = excited_population._methods(methods, block_size)
        overlap, root, inverse = _metric(self.mol, np)
        ndo = self._ndo(spin_resolved, root, inverse)
        a, d = ndo.split()
        if not spin_resolved:
            a, d = a[None], d[None]
        stack = np.concatenate((self.ground, self.excited, a, d))
        result = dict(method='DF-EOM-SF-CCSD', index=self.index, delta_ms=self.delta_ms,
                      energy=self.energy, excitation=self.excitation, backend='cpu',
                      density='relaxed', spin_resolved=spin_resolved,
                      weight=float(ndo.occupations.clip(min=0).sum()))
        z = self.mol.atom_charges()
        ng = np.asarray(self.mol.nelec)
        ne = ng + (self.delta_ms, -self.delta_ms)
        for method, p, model in excited_population._partitions(
                self.mol, stack, np, methods, lambda: overlap, grids, level, block_size,
                proatoms, root=root):
            if not np.isfinite(p).all():
                raise RuntimeError(f'nonfinite {method} populations')
            g, e = p[:4].reshape(2, 2, -1)
            pos, neg = p[4:].reshape(2, -1, self.mol.natm)
            sg, se = g[0]-g[1], e[0]-e[1]
            table = dict(ground_populations=g, populations=e, delta_populations=e-g,
                         ground_population_error=g.sum(axis=1)-ng,
                         population_error=e.sum(axis=1)-ne,
                         ground_charges=z-g.sum(axis=0), charges=z-e.sum(axis=0),
                         delta_charges=(g-e).sum(axis=0), ground_spin=sg,
                         spin=se, delta_spin=se-sg,
                         attachment=pos.sum(axis=0), detachment=neg.sum(axis=0))
            if spin_resolved:
                table.update(attachment_by_spin=pos, detachment_by_spin=neg,
                             attachment_spin=pos[0]-pos[1], detachment_spin=neg[0]-neg[1])
            if method == 'hirshfeld':
                table['proatoms'] = model
            result[method] = table
        return result


def _matrices(c, s, dm1, counts):
    """Check the full spin traces on both sides of the AO transformation."""
    d = np.array(dm1, copy=True)
    if (d.shape != (2, c.shape[2], c.shape[2]) or not np.isrealobj(d)
            or not np.isfinite(d).all()
            or not np.allclose(d, _transpose(d), atol=1e-9, rtol=0)):
        raise RuntimeError('expected a real symmetric pair of full relaxed MO densities')
    ao = c @ d @ _transpose(c)
    for n in (d.trace(axis1=1, axis2=2), np.einsum('sij,ji->s', ao, s)):
        if not np.allclose(n, counts, atol=1e-7, rtol=0):
            raise RuntimeError('incorrect relaxed spin populations')
    d.flags.writeable = ao.flags.writeable = False
    return d, ao


def _states(mol, coeff, dm1, error, responses):
    """Store the common reference once, independently of the device solver."""
    mol = mol.copy()
    c = np.array(coeff, copy=True)
    s = mol.intor_symmetric('int1e_ovlp')
    if (c.ndim != 3 or c.shape[:2] != (2, mol.nao) or not np.isrealobj(c)
            or not np.allclose(_transpose(c) @ s @ c, np.eye(c.shape[2]), atol=1e-8, rtol=0)):
        raise ValueError('expected S-orthonormal spin orbitals')
    c.flags.writeable = False
    counts = np.asarray(mol.nelec)
    gm, g = _matrices(c, s, dm1, counts)
    out = []
    for r in responses:
        em, e = _matrices(c, s, r.dm1, counts + (r.delta_ms, -r.delta_ms))
        out.append(State(mol, r.index, r.delta_ms, r.energy, r.excitation, c, g, e, gm, em,
                         error, r.density_error, r.gap, r.right_residual, r.left_residual))
    return tuple(out)


def _ground(mc, z_tol):
    import cupy as cp
    from . import dfuccsd_grad

    # _reference gave us a private CC object with empty Lambda and ERI caches.
    prel, _ = dfuccsd_grad.grad_elec(mc, z_tol=z_tol, _density_only=True)
    if not mc.converged_lambda:
        raise RuntimeError('DF-UCCSD reference Lambda did not converge')
    mc.l1 = mc.l2 = None
    error = float(mc._grad_ecorr - mc.e_corr)
    if not np.isfinite(error) or abs(error) > 1e-5:
        raise RuntimeError(f'DF-UCCSD density reconstruction failed ({error:g} Eh)')
    return tuple(cp.asnumpy(d) + np.diag(o) for d, o in zip(prel, mc.mo_occ)), error


def _indices(indices, z_tol, gap_tol):
    try:
        indices = (indices,) if isinstance(indices, Integral) else tuple(indices)
    except TypeError as exc:
        raise ValueError('expected an index or an iterable of indices') from exc
    if not indices:
        raise ValueError('select at least one spin-flip root')
    for i in indices:
        ueom_sf_grad._options(i, z_tol, gap_tol, True)
    if len(set(indices)) != len(indices):
        raise ValueError('select each spin-flip root once')
    return tuple(map(int, indices))


def _solve(mc, pairs, indices, z_tol, gap_tol):
    for i in indices:
        ueom_sf_grad._gap(pairs, i, gap_tol)
    dm1, error = _ground(mc, z_tol)
    responses = (ueom_sf_grad._run(mc, pairs, i, z_tol, gap_tol, density_only=True, verify=False)
                 for i in indices)
    return _states(mc.mol, mc.mo_coeff, dm1, error, responses)


def from_pairs(cc, pairs, indices=None, *, z_tol=1e-9, gap_tol=1e-7):
    """Reuse current paired roots, in either or both spin directions.

    Return a tuple in the selected order, defaulting to all supplied rows.
    Recheck both eigenvector equations and normalization before computing
    densities. The gap check can only see supplied same-sector neighbors.
    """
    if not isinstance(pairs, SpinFlipPairs):
        raise TypeError('expected SpinFlipPairs from eomsf_pairs')
    if indices is None:
        indices = range(len(pairs.energies))
    indices = _indices(indices, z_tol, gap_tol)
    mc = ueom_sf_grad._reference(cc)
    from . import eom_gpu
    rn, ln = eom_gpu._on_pool(ueom_sf_grad._verify)(mc, pairs)
    pairs = replace(pairs, right_residual=rn, left_residual=ln)
    return _solve(mc, pairs, indices, z_tol, gap_tol)


def solve(cc, indices=None, *, delta_ms=-1, nroots=None, conv_tol=1e-12,
          z_tol=1e-9, gap_tol=1e-7):
    """Solve one spin sector and return the selected states as a tuple.

    Indices start at zero in this sector. The default is the first root.
    Return states in the requested order and, when nroots is omitted,
    include an extra neighbor in the search when available. All states
    share a single reference Lambda and orbital response.
    """
    indices = _indices((0,) if indices is None else indices, z_tol, gap_tol)
    if (not isinstance(delta_ms, Integral) or isinstance(delta_ms, bool)
            or delta_ms not in (-1, 1)):
        raise ValueError('delta_ms must be -1 or +1')
    mc = ueom_sf_grad._reference(cc)
    if nroots is None:
        nroots = min(max(indices)+2, int(_slices(mc.t1, delta_ms)[-1][1].stop))
    if not isinstance(nroots, Integral) or isinstance(nroots, bool) or nroots <= max(indices):
        raise ValueError('nroots must cover every index in the requested spin sector')
    pairs = mc.eomsf_pairs(nroots, delta_ms=delta_ms, conv_tol=conv_tol,
                           degeneracy_tol=gap_tol)
    return _solve(mc, pairs, indices, z_tol, gap_tol)
