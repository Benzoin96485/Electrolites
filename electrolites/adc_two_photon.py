"""Resonant one- and two-colour electric-dipole absorption in singlet ADC(2).

See docs/M3_ADC_TWO_PHOTON.md for tensor ordering and strength conventions.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np
from pyscf import lib

from . import _adc_esa as esa, adc_ops, adc_polarizability as ap
from . import adc_population, adc_rixs, radc_count, uadc_population
from ._population import array_module, host

__all__ = ['analyze', 'Response']


@dataclass
class Response:
    """Ordered tensors per final state and intensities per final multiplet.

    Rows follow the concatenated groups. Frequencies and energies are
    in hartree. Each component of tensor is in atomic units.
    """
    groups: tuple
    energy: np.ndarray
    photons: np.ndarray
    damping: float
    first: np.ndarray
    second: np.ndarray
    residual: np.ndarray
    final_residual: np.ndarray
    metadata: dict

    @property
    def tensor(self):
        """S[f, i, j] for photon 1 along i and photon 2 along j."""
        return self.first+self.second

    @property
    def backend(self):
        return self.metadata['backend']

    def strength(self, polarization=None, *, orientational_average=True):
        """Sum |p.T S q|² over each group, optionally averaging over SO(3).

        Supply two incoming complex unit polarizations (p, q) in photon
        order. The default is a parallel linear powder average.
        """
        if not isinstance(orientational_average, (bool, np.bool_)):
            raise TypeError('orientational_average must be boolean')
        if polarization is None:
            if not orientational_average:
                raise ValueError('provide two polarizations for a fixed orientation')
            polarization = ([1., 0., 0.],)*2
        pol = host(polarization)
        if (pol.shape != (2, 3) or pol.dtype.kind not in 'iufc' or not np.isfinite(pol).all()
                or np.max(abs(np.linalg.norm(pol, axis=1)-1.)) > 1.e-9):
            raise ValueError('supply a pair of finite Cartesian unit polarizations')
        p, q = pol
        if orientational_average:
            # The RIXS projector uses one outgoing field. Undo that
            # conjugation and align the Cartesian axes with our S[i,j].
            weights = adc_rixs._average((q.conj(), p), None)
            rows = self.tensor.reshape(-1, 9) @ weights.T
            intensity = (abs(rows)**2).sum(axis=1)
        else:
            intensity = abs(p @ self.tensor @ q)**2
        return np.add.reduceat(intensity, np.cumsum([0]+list(map(len, self.groups[:-1]))))

    @property
    def parallel(self):
        return self.strength()

    @property
    def perpendicular(self):
        return self.strength(np.eye(3)[:2])


def _audit(adc, system, stop, tolerance):
    """Independent rank check, including a possibly absent last partner."""
    def count(_, shifts):
        parts = []
        for a, b in lib.prange(0, len(shifts), system.batch_size):
            r = radc_count._inertia(system.es, system.eris, system.a, shifts[a:b],
                                    1.e-9, system.block_size)
            parts.append(r['count'])
        return dict(count=np.concatenate(parts))

    report = radc_count._audit(adc, count, tolerance/2., {}, stop,
                               outer_dimension=system.info['dimension'])
    if not report['complete']:
        raise ValueError('incomplete final-state window or multiplet, increase nroots')
    return report


def _residual(system, vectors, energy):
    """Reapply the same secular operator to the selected physical roots."""
    xp = array_module(system.a)
    o, v = system.es._nocc, system.es._nvir
    n = o*v
    errors = np.empty(len(energy))
    for a, b in lib.prange(0, len(energy), system.batch_size):
        x = xp.asarray(vectors[a:b])
        e = xp.asarray(energy[a:b])
        u = x[:, :n]
        d = x[:, n:].reshape(-1, o, o, v, v)
        single = u @ system.a.T-e[:, None]*u
        double = xp.zeros(b-a)
        for c, gc, gap, _, _, (i, j, lo, hi) in system.rows():
            col = d[:, i, j, lo:hi].reshape(b-a, -1)
            single += col @ gc
            delta = u @ c.T+(gap-e[:, None])*col
            double += (1 if i == j else 2)*(delta**2).sum(axis=1)
        errors[a:b] = host(xp.sqrt((single**2).sum(axis=1)+double))
    return errors


def _recover(system, shifts, solution):
    """Restore both orientations of each spatial pair after elimination."""
    xp = array_module(solution)
    o, v = system.es._nocc, system.es._nvir
    n = o*v
    z = xp.asarray(shifts)
    width = solution.shape[-1]
    x = xp.empty((len(z), width, n+n*n), dtype=solution.dtype)
    x[:, :, :n] = solution.swapaxes(1, 2)
    d = x[:, :, n:].reshape(len(z), width, o, o, v, v)
    for c, _, gap, source, _, (i, j, lo, hi) in system.rows():
        tile = (source-c @ solution)/(gap[None, :, None]-z[:, None, None])
        rows = tile.swapaxes(1, 2).reshape(len(z), width, hi-lo, v)
        d[:, :, i, j, lo:hi] = rows
        if i != j:
            d[:, :, j, i, :, lo:hi] = rows.swapaxes(-1, -2)
    return x


def _project(system, vectors, shifts, select):
    """Blockwise elastic and excited dipoles with the response index first.

    select(k) lists the final rows needed at shift k. This keeps a
    scattering scan from projecting every emission shift onto every state.
    """
    if vectors is None:
        for a, b in lib.prange(0, len(shifts), system.batch_size):
            elastic, errors, _ = system.solve(shifts[a:b])
            for k in range(a, b):
                yield k, elastic[k-a, 0], errors[k-a], {}
        return
    xp = array_module(system.a)
    es = system.es
    c, s, t = esa._reference(es, xp, True, vectors)
    with es.mol.with_common_orig(system.info['origin']):
        r = c[0].T @ xp.asarray(es.mol.intor_symmetric('int1e_r', comp=3)) @ c[0]
    metric = esa._doubles(t, t)
    shapes = tuple(u.shape for u in s)

    def root(column):
        u, d = esa._unpack(column, shapes, True, xp)
        return esa._root(u, d, t, metric, xp)

    for a, b in lib.prange(0, len(shifts), system.batch_size):
        elastic, errors, solution = system.solve(shifts[a:b])
        response = _recover(system, shifts[a:b], solution)
        for k, columns in enumerate(response, a):
            incoming = [root(u) for u in columns]
            rows = {}
            for j in select(k):
                final = root(xp.asarray(vectors[j]))
                values = []
                for initial in incoming:
                    aa, bb = esa._pair(final, initial, t, s, xp)
                    values.append(xp.einsum('aij,ij->a', r, aa+bb))
                rows[j] = xp.stack(values)
            yield k, elastic[k-a, 0], errors[k-a], rows


def _transition(system, vectors, shifts, index):
    """Contract a complex response ket with the subtracted ISR operator."""
    xp = array_module(system.a)
    out = xp.full((len(vectors), 2, 3, 3), xp.nan, dtype=complex)
    errors = np.empty(len(shifts))

    def select(k):
        return np.flatnonzero(np.any(index == k, axis=1))

    for k, _, residual, rows in _project(system, vectors, shifts, select):
        errors[k] = residual
        for j, matrix in rows.items():
            if index[j, 0] == k:
                out[j, 0] = matrix
            if index[j, 1] == k:
                out[j, 1] = matrix.T
    out = host(out)
    if not np.isfinite(out).all():
        raise ArithmeticError('nonfinite two-photon transition tensor')
    return out[:, 0], out[:, 1], errors[index]


def _states(adc, indices, degeneracy_tol):
    """Select complete final groups in a common valence singlet parent."""
    tol = ap._positive(degeneracy_tol, 'degeneracy_tol')
    if tol <= 2.e-9:
        raise ValueError('degeneracy_tol must exceed twice the count clearance of 1.e-9')
    xp, es = adc_population._spectrum(adc)
    if es.method_type != 'ee' or adc.ncvs is not None or hasattr(es, 'cvs_core_orbitals'):
        raise NotImplementedError('use valence RHF singlet EE-ADC(2) states')
    if (es.with_df is not adc.with_df or es._scf is not adc._scf
            or not np.array_equal(es.E, adc.E) or not np.array_equal(es.U, adc.U)):
        raise ValueError('the reference, fit or published eigenpairs changed after the solve')
    if xp is not np and es.t2[0].device.id != xp.cuda.runtime.getDevice():
        raise ValueError('activate the GPU holding the ADC amplitudes')
    if indices is None:
        indices = range(len(es.E))
    groups = uadc_population._groups(es.E, indices, True, tol)
    data = adc_ops._selection(xp, es, True, 'EE-ADC(2)', groups)
    energy = es.E[data.selected]
    converged = getattr(es, 'conv', np.ones_like(es.E, dtype=bool))
    if (np.any(energy <= 0.) or np.any(np.diff(es.E) < 0.)
            or not np.all(np.asarray(converged)[data.selected])):
        raise ValueError('require ordered, positive and converged final states')
    return data, energy, tol


def _system(adc, data, energy, tol, nshift, origin, block_size, batch_size, max_memory, *,
            extra_mb=0.):
    """Match the active space and recheck the selected roots, including device solves."""
    xp, es, groups = data.xp, data.es, data.groups
    ns = es._nocc*es._nvir
    nf = len(energy)
    nb = min(nshift, ap._integer(batch_size, 'batch_size'))
    extra = 8.e-6*((4*nf+12*nb+72)*ns*(ns+1)+4*nf**2+32*(es._nocc+es._nvir)**2)
    frozen = np.flatnonzero(~adc.get_frozen_mask()).tolist()
    auxbasis = None if adc.with_df is None else adc.with_df.auxbasis
    system = ap._system(adc._scf, nshift, frozen=frozen, auxbasis=auxbasis, gpu=xp is not np,
                        origin=origin, block_size=block_size, batch_size=batch_size,
                        max_memory=max_memory, extra_mb=extra+extra_mb)
    if (not np.array_equal(es.mo_coeff, system.es.mo_coeff)
            or system.info['fitted'] != (adc.with_df is not None)):
        raise ValueError('the response and final states require identical orbitals and fit')
    report = _audit(adc, system, max(data.selected)+1, tol)
    vectors = es.U[:, data.selected].T.copy()
    adc_ops._restricted_metric(es, groups, data.slices, vectors, np)
    final = _residual(system, vectors, energy)
    if not np.max(final) < min(1.e-7, .5*tol):
        raise ValueError('final-state residual exceeds the response tolerance')
    return system, vectors, final, report


def analyze(adc, indices=None, *, fraction=.5, damping=0., origin='mass',
            degeneracy_tol=1.e-8, block_size=16, batch_size=4, max_memory=None):
    """Compute resonant two-photon transition tensors from adc_ee.solve.

    Use valence RHF singlets with full moments. The selected zero-based
    final indices must contain complete multiplets. All intermediate
    singlets enter, irrespective of the number of converged final states.
    The two photon energies are fraction and 1-fraction of the multiplet
    mean. Damping is a common intermediate half width in hartree.
    """
    if (not isinstance(fraction, Real) or not 0. < fraction < 1.):
        raise ValueError('fraction must be strictly between zero and one')
    if (not isinstance(damping, Real) or isinstance(damping, bool)
            or not np.isfinite(damping) or damping < 0.):
        raise ValueError('damping must be finite and nonnegative in hartree')
    data, energy, tol = _states(adc, indices, degeneracy_tol)
    groups = data.groups
    means = np.repeat([np.mean(data.es.E[list(g)]) for g in groups], list(map(len, groups)))
    photons = means[:, None]*np.array([fraction, 1.-fraction])
    shifts, inv = np.unique((photons+1j*damping).ravel(), return_inverse=True)
    system, vectors, final, report = _system(adc, data, energy, tol, len(shifts), origin,
                                            block_size, batch_size, max_memory)
    system.check(shifts)
    first, second, residual = _transition(system, vectors, shifts, inv.reshape(photons.shape))
    info = dict(system.info, fraction=float(fraction), rank_check=report,
                degeneracy_tol=tol, shifts=len(shifts))
    return Response(groups, energy, photons, float(damping), first, second, residual, final, info)
