"""Orbital Faraday B terms by projected RHF singlet EE-ADC(2) response.

See docs/M3_ADC_MCD_B.md for field units, moment signs and degeneracies.
"""
from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
from pyscf.data import nist

from . import _adc_esa as esa, adc_polarizability as ap, adc_two_photon as tpa, mcd
from ._population import array_module, host

__all__ = ['analyze', 'Response']

_FIELD_AU_TESLA = nist.HARTREE2J/(2*nist.BOHR_MAGNETON)
_KEEP_GAP = 1.e-5


@dataclass
class Response:
    """Group energies and signed Faraday B strengths, in atomic units."""
    groups: tuple
    energy: np.ndarray
    f_length: np.ndarray
    ground_mixing: np.ndarray
    excited_mixing: np.ndarray
    ground_residual: float
    projected_residual: np.ndarray
    overlap: np.ndarray
    retained_doubles: np.ndarray
    final_residual: np.ndarray
    metadata: dict

    @property
    def backend(self):
        return self.metadata['backend']

    @property
    def energy_ev(self):
        return self.energy*nist.HARTREE2EV

    @property
    def b_term(self):
        return self.ground_mixing+self.excited_mixing

    @property
    def df_length_per_tesla(self):
        """Powder left-minus-right oscillator strength slope from the B term."""
        return -2./3.*self.energy*self.b_term/_FIELD_AU_TESLA

    def spectrum(self, grid_ev, *, field=1., fwhm_ev=.2):
        """Gaussian length-gauge lines with the orbital B term at field in tesla."""
        if not isinstance(field, Real) or isinstance(field, bool) or not np.isfinite(field):
            raise ValueError('field must be finite in tesla')
        lines = dict(weights=np.ones(1), energy_ev=self.energy_ev[None],
                     f_length=self.f_length[None], df_length=field*self.df_length_per_tesla[None])
        return mcd.spectrum(lines, grid_ev, fwhm_ev=fwhm_ev)


def _metric(rows):
    """Apply I - P_ab/2 to the complete restricted spatial doubles."""
    return rows-.5*rows.swapaxes(-1, -2)


def _border(system, energy):
    """Keep one spatial representative for each exceptional double."""
    o, v = system.es._nocc, system.es._nvir
    eps = host(system.es.mo_energy)
    ev = eps[o:, None]+eps[o:]
    by_tile, labels = {}, []
    size = system.block_size
    for i in range(o):
        for j in range(i+1):
            mask = abs(ev-eps[i]-eps[j]-energy) <= _KEEP_GAP
            for a, b in zip(*np.nonzero(mask), strict=True):
                lo = (a//size)*size
                rows = by_tile.setdefault((i, j, lo), [])
                # A self-pair has two equal rows for a != b.
                if i != j or a >= b:
                    rows.append((len(labels), (a-lo)*v+b, 2 if i == j and a != b else 1))
                    labels.append((i, j, a, b))
    return by_tile, labels


def _projected(system, energy, roots, max_memory, *, check_pole=False):
    """Constrain each physical solution, then eliminate regular doubles.

    The real constraints span an entire multiplet. A complex shift and
    multiple electric sources are used for excited-state polarizabilities.
    """
    xp = array_module(system.a)
    o, v = system.es._nocc, system.es._nvir
    n, k = o*v, len(roots)
    u = roots[:, :n]
    d = roots[:, n:].reshape(k, o, o, v, v)
    border, labels = _border(system, energy)
    h = n+k
    width = h+len(labels)
    dtype = np.result_type(system.singles.dtype, energy)
    columns = system.singles.shape[1]
    extra = dtype.itemsize*1.e-6*(6*(width**2-h**2)+4*columns*len(labels))
    system.info['retained_mb'] = max(extra, system.info.get('retained_mb', 0.))
    if system.info['workspace_mb']+extra > max_memory:
        raise MemoryError('retained doubles exceed the ADC response workspace')
    if xp is not np and extra:
        pool = xp.get_default_memory_pool()
        available = xp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
        if pool.get_limit():
            available = min(available, pool.get_limit()-pool.used_bytes())
        if extra*1.e6 > available:
            raise MemoryError('retained doubles exceed available device memory')
    a = xp.zeros((width, width), dtype=dtype)
    a[:n, :n] = system.a-energy*xp.eye(n)
    a[:n, n:h], a[n:h, :n] = u.T, u
    rhs = xp.zeros((width, columns), dtype=dtype)
    rhs[:n] = system.singles

    def reciprocal(gap):
        delta = gap-energy
        return 1./xp.where(abs(delta) <= _KEEP_GAP, xp.inf, delta)

    for c, gc, gap, source, _, (i, j, lo, hi) in system.rows():
        pair = d[:, i, j]
        block = pair[:, lo:hi]
        gb = .5*block if i == j else 2*block-pair.swapaxes(1, 2)[:, lo:hi]
        ext = xp.concatenate((c, block.reshape(k, -1).T), axis=1)
        gext = xp.concatenate((gc, gb.reshape(k, -1).T), axis=1)
        w = reciprocal(gap)[:, None]
        a[:h, :h] -= gext.T @ (w*ext)
        rhs[:h] -= gext.T @ (w*source)
        # The retained rows use physical spatial coordinates. Upward
        # coupling includes the metric and both equal self-pair rows.
        if rows := border.get((i, j, lo)):
            pos, index, mult = xp.asarray(rows).T
            pos = h+pos
            a[:h, pos] = gext[index].T*mult
            a[pos, :h] = ext[index]
            a[pos, pos] = gap[index]-energy
            rhs[pos] = source[index]

    if check_pole and abs(energy.imag) <= 1.e-9:
        # A pole may be dark to all right-hand sides. Test the constrained
        # equations, so a bare pole or the removed cluster alone is legal.
        if not float(xp.linalg.svd(a, compute_uv=False).min()) > 1.e-9:
            raise ValueError('move the frequency away from a projected ADC pole')
    sol = xp.linalg.solve(a, rhs)
    err = float(abs(a @ sol-rhs).max())
    if not err < 1.e-8:
        raise ArithmeticError('inaccurate projected ADC response')
    y = xp.empty((o, o, v, v, columns), dtype=dtype)
    for c, _, gap, source, _, (i, j, lo, hi) in system.rows():
        # The doubles of the constraints enter both the eliminated
        # system and the recovered ket.
        corr = d[:, i, j, lo:hi].reshape(k, -1).T @ sol[n:h]
        x = (source-c @ sol[:n]-corr)*reciprocal(gap)[:, None]
        tile = x.reshape(hi-lo, v, columns)
        y[i, j, lo:hi] = tile
        if i != j:
            y[j, i, :, lo:hi] = tile.swapaxes(0, 1)
    if labels:
        i, j, alpha, beta = xp.asarray(labels).T
        y[i, j, alpha, beta] = sol[h:]
        y[j, i, beta, alpha] = sol[h:]
    gd = _metric(d).reshape(k, -1)
    overlap = u @ sol[:n]+gd @ y.reshape(-1, columns)
    error = float(abs(overlap).max())
    if not error < 1.e-8:
        raise ArithmeticError('the projected response is not orthogonal in the spatial metric')
    mu = u @ system.singles+gd @ system.doubles.reshape(-1, columns)
    response = xp.concatenate((sol[:n], y.reshape(-1, columns)), axis=0).T
    return response, mu, err, error, len(labels)


def _terms(system, vectors, slices, energies, budget):
    xp = array_module(system.a)
    es = system.es
    c, s, t = esa._reference(es, xp, True, vectors)
    with es.mol.with_common_orig(system.info['origin']):
        r = -c[0].T @ xp.asarray(es.mol.intor_symmetric('int1e_r', comp=3)) @ c[0]
        m = .5*c[0].T @ xp.asarray(es.mol.intor('int1e_cg_irxp', comp=3, hermi=2)) @ c[0]
    f, d = ap._vertex(es, m, antisymmetric=True)
    magnetic = replace(system, singles=f, doubles=d)
    electric = replace(system, singles=-system.singles, doubles=-system.doubles)
    zero = np.array([0.])
    _, residual, sol = magnetic.solve(zero)
    x = tpa._recover(magnetic, zero, sol.real)[0]
    metric = esa._doubles(t, t)
    shapes = tuple(v.shape for v in s)

    def root(row):
        u, v = esa._unpack(row, shapes, True, xp)
        return esa._root(u, v, t, metric, xp)

    def moments(left, right, op):
        columns = []
        for ket in right:
            aa, bb = esa._pair(left, ket, t, s, xp)
            columns.append(xp.einsum('aij,ij->a', op, aa+bb))
        return xp.stack(columns)

    # Cartesian indices of each mixing tensor are electric then magnetic.
    initial = [root(row) for row in x]
    values = xp.zeros((len(slices), 3))
    errors = np.empty((len(slices), 2))
    retained = np.empty(len(slices), dtype=int)
    for j, (sl, energy) in enumerate(zip(slices, energies, strict=True)):
        roots = xp.asarray(vectors[sl])
        y, mu, errors[j, 0], errors[j, 1], retained[j] = _projected(electric, energy, roots, budget)
        response = [root(row) for row in y]
        values[j, 0] = (2./3.*energy)*(mu**2).sum()
        for i in range(len(roots)):
            final = root(roots[i])
            a = -moments(final, initial, r).T
            b = moments(final, response, m)
            values[j, 1] += xp.trace(xp.cross(mu[i], a.T))
            values[j, 2] += xp.trace(xp.cross(mu[i], b.T))
    values = host(values)
    if not np.isfinite(values).all():
        raise ArithmeticError('nonfinite Faraday B term')
    return *values.T, float(residual[0]), *errors.T, retained


def analyze(adc, indices=None, *, origin='charge', degeneracy_tol=1.e-8, block_size=16,
            batch_size=4, max_memory=None):
    """Compute orbital B terms from a completed valence adc_ee.solve parent.

    A complete final group is excluded from its own shifted electric
    response. Sum intensities over that group using its mean energy.
    The static magnetic response uses the full excited space. The
    gauge origin is in bohr. No spin, diamagnetic, A or C terms.
    """
    data, levels, tol = tpa._states(adc, indices, degeneracy_tol)
    energy = np.array([np.mean(levels[sl]) for sl in data.slices])
    system, vectors, final, report = tpa._system(adc, data, levels, tol, len(energy), origin,
                                                 block_size, batch_size, max_memory)
    system.check(np.array([0.]))
    budget = adc._scf.max_memory if max_memory is None else max_memory
    result = _terms(system, vectors, data.slices, energy, budget)
    info = dict(system.info, rank_check=report, degeneracy_tol=tol)
    info['workspace_mb'] += info['retained_mb']
    return Response(data.groups, energy, *result, final, info)
