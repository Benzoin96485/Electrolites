"""Full singlet EE-ADC(2) electric-dipole response of an RHF ground state.

See docs/M3_ADC_POLARIZABILITY.md for the ADC/ISR approximation,
frequency convention, memory costs and independent controls.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf import lib
from pyscf.adc import radc_amplitudes, radc_ao2mo, radc_ee
from pyscf.data.nist import ALPHA

from . import _adc_core_valence, adc_cvs_resolvent as cvs, adc_ee, ops, radc_count
from ._population import array_module

__all__ = ['run', 'c6', 'Response', 'Dispersion']


def _dipoles(es, origin):
    """Adjoint ground-state ISR transition operator in the spatial metric."""
    xp = array_module(es.t2[0])
    c = xp.asarray(es.mo_coeff)
    with es.mol.with_common_orig(origin):
        r = c.T @ xp.asarray(es.mol.intor_symmetric('int1e_r', comp=3)) @ c
    return _vertex(es, r)


def _vertex(es, r, *, antisymmetric=False):
    """Spatial source for <0|O|k> with real symmetric or odd MO integrals."""
    xp = array_module(r)
    o = es._nocc
    h, p, q = r[:, :o, :o], r[:, :o, o:], r[:, o:, o:]
    s = xp.asarray(es.t1[0])
    t, u = [xp.asarray(x[:]) for x in es.t2[:2]]
    spin = 2*t-t.swapaxes(2, 3)
    oo = xp.einsum('ikab,jkab->ij', t, spin)
    vv = xp.einsum('ijac,ijbc->ab', t, spin)

    def apply(block, x):
        return xp.einsum('ijab,xjb->xia', block, x)

    first = apply(spin, p)
    # The first-order and second-order doubles here couple to the vo
    # block. The normalization and Gram terms couple to the ov block.
    sign = -1 if antisymmetric else 1
    singles = (p+sign*first+sign*apply(2*u-u.swapaxes(2, 3), p)-h @ s+s @ q
               + .5*(apply(spin, first)-oo @ p-p @ vv))
    # The same spatial double occurs in both simultaneous pair
    # orientations. Embed its dual using G^{-1} before folding.
    d = sign*xp.einsum('xac,ijcb->ijabx', q, t) - xp.einsum('xik,kjab->ijabx', h, t)
    doubles = d+d.transpose(1, 0, 3, 2, 4)
    return np.sqrt(2.)*singles.reshape(len(r), -1).T, np.sqrt(2.)*doubles


def _rows(es, eris, doubles, size):
    xp = array_module(doubles)
    width = doubles.shape[-1]
    all_holes = np.ones(es._nocc, bool)
    for c, gc, gaps, labels in cvs._couplings(es, eris, all_holes, all_holes, size, xp):
        i, j, lo, hi = labels
        d = doubles[i, j, lo:hi]
        gd = .5*d if i == j else 2*d-doubles[i, j].swapaxes(0, 1)[lo:hi]
        yield c, gc, gaps, d.reshape(-1, width), gd.reshape(-1, width), labels


def _prepare(mf, frozen, auxbasis, gpu, max_memory):
    if gpu:
        import cupy as xp
        from . import adc_gpu
        adc = adc_gpu.RADC(mf, frozen=frozen)
        factory, amplitudes = adc_gpu._es_class('ee'), adc_gpu.AMP
    else:
        adc = adc_ee._RADC(mf, frozen=frozen)
        factory, amplitudes = radc_ee.RADCEE, radc_amplitudes
    adc.max_memory = min(adc.max_memory, max_memory)
    adc.method_type = 'ee'
    adc.compute_properties, adc.approx_trans_moments = True, False
    if auxbasis is not None:
        adc.density_fit(auxbasis=auxbasis)
    if gpu:
        eris = adc.transform_integrals() if adc.with_df is not None else adc._conventional(True)
        adc.mo_energy = xp.asarray(adc.mo_energy)
    else:
        eris = _adc_core_valence._integrals(adc, radc_ao2mo, True, full_moments=True)
    adc.e_corr, adc.t1, adc.t2 = amplitudes.compute_amplitudes_energy(adc, eris=eris)
    return factory(adc), eris


def _integer(x, name):
    if not isinstance(x, Integral) or isinstance(x, bool) or x < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(x)


def _positive(x, name):
    if isinstance(x, bool) or not isinstance(x, Real) or not np.isfinite(x) or x <= 0.:
        raise ValueError(f'{name} must be finite and positive')
    return float(x)


def _frequencies(freq):
    z = np.atleast_1d(freq)
    if (z.ndim != 1 or not len(z) or z.dtype.kind not in 'fiuc'
            or not np.all(np.isfinite(z)) or np.any(z.imag < 0.)):
        raise ValueError('use finite frequencies in Eh with nonnegative imaginary part')
    return z.astype(complex)


@dataclass
class _System:
    es: object
    eris: object
    a: object
    singles: object
    doubles: object
    block_size: int
    batch_size: int
    info: dict

    def rows(self):
        yield from _rows(self.es, self.eris, self.doubles, self.block_size)

    def check(self, shifts):
        # An undamped shift can coincide with a *dark* root even if
        # all three source contractions happen to be finite.
        real = np.unique(np.r_[0., shifts.real[shifts.imag <= 1.e-9]])
        counts = {}
        for lo, hi in lib.prange(0, len(real), self.batch_size):
            values = real[lo:hi]
            r = radc_count._inertia(self.es, self.eris, self.a, values, 1.e-9, self.block_size)
            if np.any(r['count'][values == 0.]):
                raise ValueError('require positive singlet ADC(2) excitation energies')
            counts.update(zip(values.tolist(), r['count'].tolist(), strict=True))
        return counts

    def solve(self, shifts):
        width = self.singles.shape[1]
        return cvs._shifted(self.a, self.singles, (row[:5] for row in self.rows()), shifts, width)


def _system(mf, nshift, *, frozen, auxbasis, gpu, origin, block_size, batch_size, max_memory,
            noutput=None, extra_mb=0., extra_vectors=0):
    if not isinstance(gpu, (bool, np.bool_)):
        raise TypeError('gpu must be boolean')
    if auxbasis is not None and (not isinstance(auxbasis, (str, dict, list, tuple)) or not auxbasis):
        raise ValueError('supply an ADC auxiliary basis or None')
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    cvs._rhf(mf)
    cvs._molecule(mf)
    block_size = _integer(block_size, 'block_size')
    batch_size = min(nshift, _integer(batch_size, 'batch_size'))
    max_memory = _positive(mf.max_memory if max_memory is None else max_memory, 'max_memory')
    frozen, dim = adc_ee._reference(mf, False, frozen, False)
    cvs._partition(mf.mo_energy, frozen or (), ())
    point = ops._origin(mf.mol, origin, False, False, 110)
    no = mf.mol.nelec[0]-sum(i < mf.mol.nelec[0] for i in (frozen or ()))
    nv = len(mf.mo_occ)-len(frozen or ())-no
    n = no*nv
    # Include metric-weighted and bare rows, complex shifted blocks,
    # ground-state sources and simultaneous small host results.
    tile = min(nv, block_size)*nv
    outputs = nshift if noutput is None else max(nshift, noutput)
    mb = 8.e-6*(26*n*n+3*nv**3+12*tile*(n+3)+8*batch_size*(n+3)**2+160*outputs)
    mb += extra_mb+8.e-6*extra_vectors*n*(n+1)
    if mb > max_memory:
        raise MemoryError(f'ADC response workspace {mb:.1f} MB exceeds max_memory')
    if gpu:
        import cupy as cp
        pool = cp.get_default_memory_pool()
        available = cp.cuda.runtime.memGetInfo()[0]+pool.free_bytes()
        if pool.get_limit():
            available = min(available, pool.get_limit()-pool.used_bytes())
        if 1.e6*mb > available:
            raise MemoryError('ADC response exceeds available device memory')
    es, eris = _prepare(mf, frozen, auxbasis, gpu, max_memory)
    a = es.get_imds(eris)
    f, d = _dipoles(es, point)
    info = dict(method='EE-ADC(2)', origin=point, frozen=frozen or (), dimension=dim,
                singles=n, fitted=es.with_df is not None, backend='gpu' if gpu else 'cpu',
                block_size=block_size, batch_size=batch_size, workspace_mb=mb)
    return _System(es, eris, a, f, d, block_size, batch_size, info)


@dataclass
class Response:
    """Electric-dipole tensors in a0^3 with a leading frequency axis.

    positive and negative contain the two time orderings. residual
    holds the maximum absolute Schur-equation error for each ordering.
    """
    freq: np.ndarray
    tensor: np.ndarray
    positive: np.ndarray
    negative: np.ndarray
    residual: np.ndarray
    metadata: dict

    @property
    def backend(self):
        return self.metadata['backend']

    @property
    def isotropic(self):
        """One third of the trace at each input frequency."""
        return np.trace(self.tensor, axis1=1, axis2=2)/3.

    def cross_section(self, polarization=None):
        """One-photon absorption in a0^2 at positively damped real driving energies.

        Average over orientations by default. A complex unit vector
        selects one incident polarization in the molecular frame.
        """
        if np.any(self.freq.real < 0.) or np.any(self.freq.imag <= 0.):
            raise ValueError('cross sections require nonnegative energies and positive damping')
        value = self.isotropic
        if polarization is not None:
            p = np.asarray(polarization)
            if (p.shape != (3,) or p.dtype.kind not in 'iufc' or not np.isfinite(p).all()
                    or abs(np.linalg.norm(p)-1.) > 1.e-9):
                raise ValueError('use one real or complex unit polarization vector')
            value = p.conj() @ self.tensor @ p
        return 4*np.pi*ALPHA*self.freq.real*value.imag


def run(mf, freq=0., *, frozen=None, auxbasis=None, gpu=False, origin='mass',
        block_size=16, batch_size=8, max_memory=None):
    """Full linear electric-dipole response of a canonical RHF reference.

    freq is a scalar or vector in hartree. For a damped response use
    omega + 1j*gamma, with gamma the half width. Pure imaginary and
    negative-real frequencies are supported. The tensor always has a
    leading frequency axis. No ADC roots or fitted linewidths are used.

    frozen selects a core count or original occupied and virtual MO
    indices. auxbasis chooses the ADC fit independently of the SCF.
    block_size tiles the first virtual index and batch_size limits
    simultaneous shifted systems. max_memory is in decimal MB.
    """
    z = _frequencies(freq)
    # R(-z) = R(-z*)* for this real representation. Use a single
    # solve for both orderings on the imaginary axis and at zero.
    shifts, indices = np.unique(np.r_[z, -z.conj()], return_inverse=True)
    system = _system(mf, len(shifts), frozen=frozen, auxbasis=auxbasis, gpu=gpu, origin=origin,
                     block_size=block_size, batch_size=batch_size, max_memory=max_memory,
                     noutput=len(z))
    # Reuse the inertia counts when differentiating an undamped response.
    system.info['pole_counts'] = system.check(shifts)
    result = np.empty((len(shifts), 3, 3), complex)
    residual = np.empty(len(shifts))
    for start, stop in lib.prange(0, len(shifts), system.batch_size):
        response, errors, _ = system.solve(shifts[start:stop])
        result[start:stop] = response[:, 0]
        residual[start:stop] = errors
    if not np.allclose(result, result.transpose(0, 2, 1), atol=1.e-9, rtol=1.e-9):
        raise ArithmeticError('non-symmetric electric-dipole response')
    pos, neg = indices.reshape(2, -1)
    plus, minus = result[pos], result[neg].conj().transpose(0, 2, 1)
    return Response(z, plus+minus, plus, minus, residual[indices].reshape(2, -1).T, system.info)


@dataclass
class Dispersion:
    """Isotropic C6 in Eh a0^6 and reproducible imaginary-axis quadrature."""
    coefficient: float
    omega: np.ndarray
    weights: np.ndarray
    first: Response
    second: Response


def c6(mf, partner=None, *, npoints=24, scale=.3, frozen=None, partner_frozen=None,
       auxbasis=None, partner_auxbasis=None, gpu=False, block_size=16, batch_size=8,
       max_memory=None):
    """Isotropic ground-state C6 for two independent RHF monomers.

    Omit partner to use the first system twice. Each monomer has its
    own frozen indices and optional correlation fit. npoints controls
    Gauss-Legendre quadrature and scale (Eh) maps it to [0, infinity).
    """
    npoints = _integer(npoints, 'npoints')
    scale = _positive(scale, 'scale')
    if partner is None and (partner_frozen is not None or partner_auxbasis is not None):
        raise ValueError('partner options require a second HF reference')
    budget = _positive(mf.max_memory if max_memory is None else max_memory, 'max_memory')
    if 8.e-6*(4*npoints*npoints+200*npoints) > budget:
        raise MemoryError('ADC dispersion quadrature exceeds max_memory')
    x, w = np.polynomial.legendre.leggauss(npoints)
    omega = scale*(1+x)/(1-x)
    weights = 2*scale*w/(1-x)**2
    options = dict(gpu=gpu, block_size=block_size, batch_size=batch_size, max_memory=max_memory)
    first = run(mf, 1j*omega, frozen=frozen, auxbasis=auxbasis, **options)
    second = (first if partner is None else
              run(partner, 1j*omega, frozen=partner_frozen, auxbasis=partner_auxbasis, **options))
    value = 3/np.pi * (weights @ (first.isotropic.real*second.isotropic.real))
    return Dispersion(float(value), omega, weights, first, second)
