"""Spin-adapted M_S=0 triplet EE-ADC(2) on a closed-shell RHF determinant.

The one- and two-hole ISR basis contains spins 0, 1 and 2. Rotation by
pi about y has eigenvalues (-1)**S at M_S=0. Its negative eigenspace
therefore contains just the triplets. Retain full spin-orbital vectors
for transitions, densities and derivatives after the projected solve.
"""
from numbers import Integral, Real
import warnings

import numpy as np
from pyscf import lib, scf
from pyscf.adc import uadc, uadc_ee

from . import _adc_symmetric, _uadc_ee


def _dimensions(no, nv):
    n = no * nv
    like = (no*(no-1)//2) * (nv*(nv-1)//2)
    return n, like, n*(n-1)//2


class _Space:
    """Pair distinct coordinates interchanged by alpha/beta exchange.

    UADC order is single alpha, single beta, aa, ab, bb. The ab block
    uses (i,j,a,b) and the partner of (i,j,a,b) is (j,i,b,a). The two
    fermionic transpositions cancel. Fixed points are spin even.
    """
    def __init__(self, no, nv, xp=np):
        self.blocks = n, like, mixed = _dimensions(no, nv)
        self.size = n + like + mixed
        self.full = 2*(n+like) + n*n
        dtype = np.int32 if self.full <= np.iinfo(np.int32).max else np.int64
        plus = np.empty(self.size, dtype=dtype)
        minus = np.empty_like(plus)
        plus[:n] = np.arange(n, dtype=dtype)
        minus[:n] = plus[:n] + n
        stop = n + like
        plus[n:stop] = 2*n + np.arange(like, dtype=dtype)
        minus[n:stop] = plus[n:stop] + like + n*n
        ab = np.arange(nv**2, dtype=dtype)
        ba = ab.reshape(nv, nv).T.ravel()
        triangle = ab[ab > ba]
        for i in range(no):
            for j in range(i+1):
                k = ab if i > j else triangle
                end = stop + len(k)
                plus[stop:end] = 2*n + like + (i*no+j)*nv**2 + k
                minus[stop:end] = 2*n + like + (j*no+i)*nv**2 + ba[k]
                stop = end
        self.plus, self.minus = xp.asarray(plus), xp.asarray(minus)
        self.xp = xp

    def expand(self, x):
        y = self.xp.zeros(self.full)
        t = x * np.sqrt(.5)
        y[self.plus], y[self.minus] = t, -t
        return y

    def reduce(self, x):
        return (x[self.plus] - x[self.minus]) * np.sqrt(.5)

    def diagonal(self, d, imds):
        # The two singles of an orbit couple. In the diagonal DD block
        # at second order no correction for the partner is needed.
        out = .5 * (d[self.plus] + d[self.minus])
        out[:self.blocks[0]] -= imds[2].diagonal()
        return out


def _eigenpairs(es, mod, eris, nroots, xp):
    no, nv = es._nocc[0], es._nvir[0]
    space = _Space(no, nv, xp)
    if not 1 <= nroots <= space.size:
        raise ValueError(f'nroots must be between 1 and {space.size}')
    imds = mod.get_imds(es, eris)
    diag = mod.get_diag(es, imds, eris)
    apply = (_uadc_ee.matvec(es, imds, eris) if xp is np else mod.matvec(es, imds, eris))
    if diag.shape != (space.full,) or not bool(xp.isfinite(diag).all()):
        raise ValueError('expected a finite closed-shell UADC diagonal')

    def reduced(x):
        return space.reduce(apply(space.expand(x)))

    count = min(space.size, nroots+1)
    w, y, conv, residual = _adc_symmetric.solve_block(
        es, reduced, space.diagonal(diag, imds), count, None, space.blocks,
        xp=xp, nsingles=space.blocks[0])
    _adc_symmetric.check_block('triplet', w, y, conv, residual, es.tol_residual, xp)
    # Test the unprojected equation as well. This catches broken spin
    # symmetry, including leakage into an even sector at a crossing.
    x = xp.stack([space.expand(v) for v in y])
    full_residual = xp.stack([xp.linalg.norm(apply(v.copy())-e*v) for e, v in zip(w, x)])
    _adc_symmetric.check_block('full triplet', w, x, conv, full_residual, es.tol_residual, xp)
    es.triplet_dimension = space.size
    es.next_energy = float(w[nroots]) if count > nroots else np.inf
    es.truncated_multiplet = es.next_energy - float(w[nroots-1]) <= 1.e-8
    if es.truncated_multiplet:
        warnings.warn('requested triplet window cuts a degenerate group. Increase nroots '
                      'before comparing transition vectors or densities', RuntimeWarning,
                      stacklevel=3)
    return w[:nroots], x[:nroots].T, conv[:nroots], full_residual[:nroots], ('triplet',)*nroots


def _device(es, mod, eris, nroots, guess, projection):
    import cupy as cp

    if guess is not None or projection is not None or es.method_type != 'ee':
        raise NotImplementedError('use a valence EE solve without a restart')
    return _eigenpairs(es, mod, eris, nroots, cp)


class _Triplet:
    """Keep the same spin sector and window diagnostics on repeat solves."""
    _keys = {'triplet_dimension', 'truncated_multiplet', 'next_energy',
             'spin_channels', 'conv', 'residual'}
    _secular = staticmethod(_device)

    def kernel(self, nroots=1, guess=None, eris=None):
        if (self.method != 'adc(2)' or self.method_type != 'ee' or
                self.ncvs is not None or guess is not None):
            raise NotImplementedError('use a valence triplet EE-ADC(2) solve without a restart')
        dim = sum(_dimensions(self._nocc[0], self._nvir[0]))
        if not _integer(nroots) or not 1 <= nroots <= dim:
            raise ValueError(f'nroots must be between 1 and {dim}')
        result = super().kernel(int(nroots), eris=eris)
        self.triplet_dimension = self._adc_es.triplet_dimension
        self.next_energy = self._adc_es.next_energy
        self.truncated_multiplet = self._adc_es.truncated_multiplet
        return result


class _TripletCPU(_Triplet, uadc.UADC):
    compute_amplitudes = _uadc_ee.amplitudes

    def ee_adc(self, nroots=1, guess=None, eris=None):
        if guess is not None:
            raise NotImplementedError('use a valence EE solve without a restart')
        es = uadc_ee.UADCEE(self)
        es.E, es.U, es.conv, es.residual, es.spin_channels = _eigenpairs(
            es, uadc_ee, eris, nroots, np)
        es.P, es.X = es.get_properties(nroots) if self.compute_properties else (None, None)
        self.E, self.U, self.P, self.X = es.E, es.U, es.P, es.X
        self.conv, self.residual, self.spin_channels = es.conv, es.residual, es.spin_channels
        return es.E, es.U, es.P, es.X, es


def _integer(k):
    return isinstance(k, Integral) and not isinstance(k, (bool, np.bool_))


def _active(mf, frozen):
    if not isinstance(mf, scf.hf.RHF) or mf.istype('KohnShamDFT') or mf.istype('ROHF'):
        raise TypeError('use a closed-shell RHF reference')
    if hasattr(mf.mol, 'lattice_vectors') or mf.mol.spin != 0:
        raise NotImplementedError('use molecular spin-zero RHF')
    if getattr(mf, 'with_solvent', None) is not None:
        raise NotImplementedError('triplet ADC requires a gas-phase RHF reference')
    if not mf.converged:
        raise RuntimeError('converge the RHF reference first')
    occ = np.asarray(mf.mo_occ)
    n = mf.mol.nelectron//2
    if (occ.ndim != 1 or len(occ) <= n or n < 1 or not np.all(occ[:n] == 2)
            or not np.all(occ[n:] == 0)):
        raise ValueError('expected occupied RHF orbitals followed by virtuals')
    c, e = np.asarray(mf.mo_coeff), np.asarray(mf.mo_energy)
    if (c.shape != (mf.mol.nao, len(occ)) or e.shape != occ.shape
            or c.dtype.kind != 'f' or e.dtype.kind != 'f'
            or not np.isfinite(c).all() or not np.isfinite(e).all()
            or not np.allclose(c.T @ mf.get_ovlp() @ c, np.eye(len(occ)), atol=1.e-7, rtol=0.)):
        raise ValueError('expected real orthonormal orbitals and finite energies')
    if frozen is None:
        frozen = 0
    if _integer(frozen):
        if not 0 <= frozen < n:
            raise ValueError('frozen must leave an occupied orbital')
        indices = list(range(frozen))
    elif (isinstance(frozen, (list, tuple, np.ndarray)) and np.ndim(frozen) == 1
          and all(_integer(i) and 0 <= i < len(occ) for i in frozen)
          and len(set(frozen)) == len(frozen)):
        indices = list(map(int, frozen))
    else:
        raise ValueError('frozen must be a core count or unique spatial MO indices')
    mask = np.ones(len(occ), dtype=bool)
    mask[indices] = False
    no, nv = int(mask[:n].sum()), int(mask[n:].sum())
    if no == 0 or nv == 0:
        raise ValueError('frozen must leave an occupied and a virtual orbital')
    if e[:n][mask[:n]].max() >= e[n:][mask[n:]].min():
        raise ValueError('expected a positive active orbital gap')
    return no, nv, [indices, indices.copy()] if indices else None


def solve(mf, nroots=1, *, frozen=None, gpu=False, tol_residual=1.e-8,
          max_cycle=100, max_space=48, compute_properties=True, auxbasis=None):
    """Return a completed spin-projected UADC(2) solver.

    Use canonical real RHF orbitals. A core count or a 0-based spatial
    frozen list applies identically to both spins. Request the fitted
    correlation integrals with auxbasis. A GPU solve uses the existing
    UADC device integral, amplitude and property equations. E and U
    contain the lowest triplet gaps in Eh and full column vectors.
    X holds two opposite spin transition blocks, P the spin-summed
    electric oscillator strengths. Each multiplet occurs just once.
    next_energy is the first unreturned triplet gap (infinity if all
    triplets were requested). A split spatial degeneracy emits a warning.
    """
    if not all(isinstance(x, (bool, np.bool_)) for x in (compute_properties, gpu)):
        raise TypeError('gpu and compute_properties must be booleans')
    if getattr(mf, 'device', None) == 'gpu':
        mf = mf.to_cpu()
    no, nv, frozen = _active(mf, frozen)
    dim = sum(_dimensions(no, nv))
    if not _integer(nroots) or not 1 <= nroots <= dim:
        raise ValueError(f'nroots must be between 1 and {dim}')
    if not all(_integer(i) and i > 0 for i in (max_cycle, max_space)):
        raise ValueError('max_cycle and max_space must be positive integers')
    if (not isinstance(tol_residual, Real) or isinstance(tol_residual, (bool, np.bool_))
            or not np.isfinite(tol_residual) or tol_residual <= 0.):
        raise ValueError('tol_residual must be positive and finite')
    uhf = mf.to_uhf()
    if gpu:
        from .uadc_gpu import UADC
        adc = UADC(uhf, frozen=frozen, method_type='ee', compute_properties=compute_properties)
        # Follow PySCF's mixin convention so importing this module on
        # CPU systems does not import CuPy or probe the CUDA runtime.
        lib.set_class(adc, (_Triplet, UADC), 'TripletGPU')
    else:
        adc = _TripletCPU(uhf, frozen=frozen)
        adc.method_type = 'ee'
        adc.compute_properties = compute_properties
    if auxbasis is not None:
        adc.density_fit(auxbasis=auxbasis)
    adc.max_cycle, adc.max_space = max_cycle, max_space
    adc.tol_residual = float(tol_residual)
    adc.conv_tol = min(1.e-10, adc.tol_residual)
    adc.kernel(nroots=int(nroots))
    return adc
