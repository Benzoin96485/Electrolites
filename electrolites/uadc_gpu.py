"""Spin-resolved IP, EA and spin-conserving EE ADC(2) for a UHF reference.

The PySCF 2.13 UADC tensor equations run in private CuPy namespaces, as in
adc_gpu.RADC. The compressed spin-orbital basis is orthonormal. The
solver separates charged spin sectors and uses direct diagonalization
or symmetric Davidson. The molecular integrals, amplitudes, sigma vectors, transition
moments and state density contractions stay on the device.

    from electrolites.adc_gpu import UADC
    a = UADC(uhf, method_type='ip', frozen=1, compute_properties=True)
    energy, vectors, strengths, (alpha, beta) = a.kernel(nroots=4)
    dyson_a, dyson_b = a.compute_dyson_mo()
"""
import functools
import os
from numbers import Integral
from types import SimpleNamespace

import cupy as cp
import numpy as np
from pyscf import df, lib, scf
from pyscf.lib import logger
from . import _adc_df

__all__ = ['UADC']


@functools.lru_cache(maxsize=1)
def _equations():
    """Do not mutate PySCF globals or open its disk cache."""
    from pyscf.adc import uadc_amplitudes, uadc_ea, uadc_ee, uadc_ip
    from .adc_gpu import _transplant, _A2M, _DictH5, _CuPyAsNumPy

    class Arrays(_CuPyAsNumPy):
        # EE spin diagnostics need Python dimensions from host occupations.
        count_nonzero = staticmethod(np.count_nonzero)

    opts = dict(uadc_ao2mo=_A2M, _create_t2_h5cache=_DictH5, np=Arrays())
    amp = _transplant(uadc_amplitudes, dict(opts, contract_ladder=_adc_df.contract_ladder))
    opts['uadc_amplitudes'] = amp
    return amp, {k: _transplant(m, opts) for k, m in
                 (('ip', uadc_ip), ('ea', uadc_ea), ('ee', uadc_ee))}


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, (bool, np.bool_))


def _masks(frozen, occ):
    if frozen is None or _integer(frozen):
        frozen = (frozen, frozen)
    if (not isinstance(frozen, (list, tuple, np.ndarray))
            or (isinstance(frozen, np.ndarray) and frozen.ndim == 0) or len(frozen) != 2):
        raise ValueError('frozen must be a core count or a pair of per-spin selections')
    masks = []
    for spec, n in zip(frozen, occ):
        mask = np.ones(len(n), dtype=bool)
        if spec is None:
            pass
        elif _integer(spec):
            if not 0 <= spec < int(n.sum()):
                raise ValueError('frozen core count must leave an occupied orbital of each spin')
            mask[:spec] = False
        elif isinstance(spec, (list, tuple, np.ndarray)) and np.ndim(spec) == 1:
            if not all(_integer(i) and 0 <= i < len(n) for i in spec) or len(set(spec)) != len(spec):
                raise ValueError('frozen orbital indices must be unique and in range')
            mask[list(spec)] = False
        else:
            raise ValueError('invalid per-spin frozen selection')
        if not np.any(n[mask] == 1) or not np.any(n[mask] == 0):
            raise ValueError('each spin needs active occupied and virtual orbitals')
        masks.append(mask)
    return tuple(masks)


def _blocks(kind, occ, vir):
    """PySCF vector order. IP/EA sectors are (a,aaa,bab), (b,aba,bbb)."""
    def pairs(n):
        return n*(n-1)//2

    if kind == 'ee':
        i, j = occ
        a, b = vir
        return i*a, j*b, pairs(i)*pairs(a), i*j*a*b, pairs(j)*pairs(b)
    (i, j), (a, b) = (occ, vir) if kind == 'ip' else (vir, occ)
    return i, j, pairs(i)*a, i*j*b, i*j*a, pairs(j)*b


def _device_transform(adc):
    """Conventional MO integrals with a shared optimizer and no host spill."""
    from gpu4pyscf.scf import int4c2e
    from . import fastmp2

    if os.environ.get('FASTMP2_HOST'):
        raise RuntimeError('ADC requires device integrals, unset FASTMP2_HOST')
    if max(adc.mol.bas_angular(i) for i in range(adc.mol.nbas)) > int4c2e.LMAX_ON_GPU:
        raise NotImplementedError('angular momentum exceeds the GPU integral limit')
    opt = int4c2e._VHFOpt(adc.mol, 'int2e').build(1e-13)

    def transform(*coeff):
        size = 8 * np.prod([c.shape[1] for c in coeff], dtype=np.int64)
        if size >= .45 * fastmp2._avail():
            raise MemoryError('ADC integral block exceeds device budget')
        block = fastmp2.get_int4c2e_ovpq(adc.mol, *coeff, vhfopt=opt)
        if not isinstance(block, cp.ndarray):
            raise MemoryError('ADC requires device-resident integral blocks')
        return block

    return transform


def _eris(adc):
    """Four unrestricted (om|nn) transforms, plus three ladders for full EE."""
    if adc.with_df is not None:
        return _adc_df.build(adc)
    transform = _device_transform(adc)
    eris = SimpleNamespace(vvvv_p=None, VVVV_p=None, vVvV_p=None, VvVv_p=None)
    coeff = [cp.asarray(c) for c in adc.mo_coeff]
    for p, q in ((0, 0), (1, 1), (0, 1), (1, 0)):
        c, d = coeff[p], coeff[q]
        i, j = adc._nocc[p], adc._nocc[q]
        o, v = ('O', 'V') if p else ('o', 'v')
        s, t = ('O', 'V') if q else ('o', 'v')
        # For IP without second-order singles amplitudes only the (om|on)
        # blocks enter. This saves the complete o*v**3 tensor.
        short = adc.method_type == 'ip' and adc.approx_trans_moments
        block = transform(c[:, :i], c, d[:, :j] if short else d, d)
        if p <= q:
            setattr(eris, o+o+s+s, cp.ascontiguousarray(block[:, :i, :j, :j]))
        setattr(eris, o+v+s+s, cp.ascontiguousarray(block[:, i:, :j, :j]))
        setattr(eris, o+o+t+t, None if short else cp.ascontiguousarray(block[:, :i, j:, j:]))
        setattr(eris, o+v+t+s, cp.ascontiguousarray(block[:, i:, :j, j:].swapaxes(2, 3)))
        setattr(eris, o+v+t+t, None if short else cp.ascontiguousarray(block[:, i:, j:, j:]))
        del block

    if adc.method_type == 'ee' and not adc.approx_trans_moments:
        va, vb = [c[:, i:] for c, i in zip(coeff, adc._nocc)]
        for name, v in (('vvvv_p', va), ('VVVV_p', vb)):
            # (ac|bd) - (ad|bc) on unique external pairs only.
            a, b = cp.tril_indices(v.shape[1], k=-1)
            raw = transform(v, v, v, v).transpose(0, 2, 1, 3)
            packed = raw[a, b]
            setattr(eris, name, packed[:, a, b] - packed[:, b, a])
            del raw, packed
        n = va.shape[1] * vb.shape[1]
        eris.vVvV_p = cp.ascontiguousarray(
            transform(va, va, vb, vb).transpose(0, 2, 1, 3)).reshape(n, n)
    return eris


def _orth(candidates, basis):
    """Two-pass orthogonalization, relative rank test after normalization."""
    new = []
    for v in candidates:
        norm = cp.linalg.norm(v)
        if norm == 0.:
            continue
        v = v / norm
        for _ in range(2):
            if basis is not None:
                v = v - basis.T @ (basis @ v)
            for w in new:
                v = v - w * (w @ v)
        norm = cp.linalg.norm(v)
        if norm > 1.e-8:
            new.append(v / norm)
    return new


_DENSE_LIMIT = 512


def _dense_block(sigma, diag, nroots, nsingles, tolerance):
    """Reconstruct a real ADC(2) block from only the singles columns.

    The doubles subblock is diagonal at this order.  The singles to
    doubles coupling follows from symmetry. Check returned vectors
    against the original action, including the reconstructed entries.
    """
    matrix = cp.diag(diag)
    unit = cp.zeros_like(diag)
    for i in range(nsingles):
        unit[i] = 1.
        matrix[:, i] = sigma(unit.copy())
        unit[i] = 0.
    matrix[:nsingles, nsingles:] = matrix[nsingles:, :nsingles].T
    if not bool(cp.isfinite(matrix).all()) or float(cp.max(abs(matrix-matrix.T))) > 1.e-8:
        raise ArithmeticError('nonfinite or nonsymmetric ADC matrix')
    if float(cp.max(abs(matrix.diagonal()-diag))) > 1.e-8:
        raise ArithmeticError('inconsistent ADC diagonal')
    w, u = cp.linalg.eigh(.5 * (matrix + matrix.T))
    w, x = w[:nroots].copy(), u[:, :nroots].T.copy()
    residual = cp.stack([cp.linalg.norm(sigma(v.copy()) - e*v) for v, e in zip(x, w)])
    return w, x, residual < tolerance, residual


def _seeds(diag, blocks, nroots):
    """Low diagonal entries globally and within every spin and rank."""
    parts = [cp.argsort(diag)[:nroots + max(3, nroots // 2)]]
    start = 0
    for n in blocks:
        if n:
            local = cp.argsort(diag[start:start+n])[:max(2, nroots)]
            parts.append(local + start)
        start += n
    return cp.unique(cp.concatenate(parts))


def _solve_block(adc, sigma, diag, nroots, guess, blocks=(), *, nsingles=None):
    """Lowest roots in one symmetric block. Rows hold trial vectors."""
    if blocks and len(diag) <= _DENSE_LIMIT:
        if nsingles is None:
            nsingles = sum(blocks[:2]) if adc.method_type == 'ee' else blocks[0]
        return _dense_block(sigma, diag, nroots, nsingles, adc.tol_residual)

    # A converged Ritz vector says nothing about an unrepresented symmetry.
    # In addition to low coordinate guesses, probe all configurations with
    # independent mixtures and expose their off-diagonal couplings directly.
    idx = _seeds(diag, blocks, nroots)
    nprobe = min(len(diag)-len(idx), max(3, nroots))
    nstart = min(len(diag), len(idx) + 2*nprobe + (0 if guess is None else len(guess)))
    free = cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()
    room = int(.4 * free // (16 * len(diag)))
    limit = min(len(diag), max(adc.max_space, 2*nstart), room)
    if limit < min(len(diag), 2*nstart):
        raise MemoryError('ADC Davidson subspace does not fit on this device')
    trial = cp.zeros((len(idx), len(diag)))
    trial[cp.arange(len(idx)), idx] = 1.
    if guess is not None:
        extra = _orth(guess, trial)
        if extra:
            trial = cp.vstack((trial, cp.stack(extra)))
        del extra
    nprobe = min(nprobe, len(diag)-len(trial))
    if nprobe:
        # A local generator leaves the caller's random state untouched.
        mixed = cp.random.RandomState(65).standard_normal((nprobe, len(diag)))
        probes = _orth(mixed, trial)
        del mixed
        nprobe = len(probes)
        if probes:
            trial = cp.vstack((trial, cp.stack(probes)))
        del probes
    images = cp.stack([sigma(v.copy()) for v in trial])
    if nprobe:
        extra = _orth(images[-nprobe:] - trial[-nprobe:] * diag, trial)
        if extra:
            trial = cp.vstack((trial, cp.stack(extra)))
            images = cp.vstack((images, cp.stack([sigma(v.copy()) for v in extra])))
        del extra
    nwant = min(len(trial), nroots + max(3, nroots // 2))
    previous = None
    for cycle in range(adc.max_cycle):
        sub = trial @ images.T
        if not bool(cp.isfinite(sub).all()) or float(cp.max(abs(sub-sub.T))) > 1.e-8:
            raise ArithmeticError('nonfinite or nonsymmetric ADC projected matrix')
        w, c = cp.linalg.eigh(.5*(sub + sub.T))
        w, c = w[:nwant], c[:, :nwant]
        x = c.T @ trial
        ax = c.T @ images
        r = ax[:nroots] - w[:nroots, None] * x[:nroots]
        residual = cp.linalg.norm(r, axis=1)
        converged = residual < adc.tol_residual
        if previous is not None:
            converged &= (abs(w[:nroots]-previous) < adc.conv_tol) | (residual < 1.e-12)
        else:
            converged &= residual < 1.e-12
        if bool(converged.all()) or cycle+1 == adc.max_cycle:
            break
        previous = w[:nroots]
        denom = previous[:, None] - diag
        correction = r / cp.where(abs(denom) < 1.e-8, 1.e-8, denom)
        if len(trial) + nroots > limit and len(trial) < len(diag):
            trial, images = x, ax
        new = _orth(correction[~converged], trial)
        if not new:
            # If a full space is reached, use the actual residual.
            converged = residual < adc.tol_residual
            break
        trial = cp.vstack((trial, cp.stack(new)))
        images = cp.vstack((images, cp.stack([sigma(v.copy()) for v in new])))
    return w[:nroots], x[:nroots], converged, residual


def _check_block(label, e, vectors, conv, residual, tolerance):
    """An unconverged high Ritz value cannot rule out a lower root."""
    if not bool(cp.isfinite(e).all() & cp.isfinite(vectors).all()
                & cp.isfinite(residual).all()):
        raise ArithmeticError(f'nonfinite UADC {label} eigenpair')
    if not bool(conv.all() & (residual < tolerance).all()):
        raise RuntimeError(f'UADC {label} did not converge. Residuals {cp.asnumpy(residual)}')


def _solve(adc, mod, eris, nroots, guess, projection=None):
    imds = mod.get_imds(adc, eris)
    diag = mod.get_diag(adc, imds, eris)
    sigma = mod.matvec(adc, imds, eris)
    if not isinstance(diag, cp.ndarray) or not bool(cp.isfinite(diag).all()):
        raise ArithmeticError('UADC requires a finite device diagonal')
    blocks = _blocks(adc.method_type, adc._nocc, adc._nvir)

    def subspace(label, idx, count, sizes):
        # Preserve full coordinates for sigma, properties and restarts.
        def apply(v):
            whole = cp.zeros_like(diag)
            whole[idx] = v
            return sigma(whole)[idx]

        trial = None if guess is None else guess[:, idx]
        e, vec, conv, res = _solve_block(adc, apply, diag[idx], count, trial, sizes)
        _check_block(label, e, vec, conv, res, adc.tol_residual)
        full = cp.zeros((count, len(diag)))
        full[:, idx] = vec
        return e, full, conv, res

    if adc.method_type == 'ee':
        if projection is None:
            e, x, conv, residual = _solve_block(adc, sigma, diag, nroots, guess, blocks)
            _check_block('ee', e, x, conv, residual, adc.tol_residual)
        else:
            idx = cp.asarray(np.concatenate(projection))
            e, x, conv, residual = subspace('cvs-ee', idx, nroots, tuple(map(len, projection)))
        return e, x.T, conv, residual, ('spin-conserving',)*nroots

    # Solve for sufficient roots of each spin before selecting the lowest
    # union. A global subspace could miss an entire sector or mix exactly
    # degenerate alpha/beta partners.
    if projection is None:
        edges = np.cumsum((0, *blocks))
    else:
        blocks = tuple(map(len, projection))
    results = []
    channels = []
    for label, sectors in (('alpha', (0, 2, 3)), ('beta', (1, 4, 5))):
        if projection is None:
            idx = cp.concatenate([cp.arange(edges[k], edges[k+1]) for k in sectors])
        else:
            idx = cp.asarray(np.concatenate([projection[k] for k in sectors]))

        count = min(nroots, len(idx))
        sizes = tuple(blocks[k] for k in sectors)
        results.append(subspace(f'{adc.method_type} {label}', idx, count, sizes))
        channels.extend([label]*count)
    e, x, conv, residual = [cp.concatenate(z) for z in zip(*results)]
    order = cp.argsort(e)[:nroots]
    return (e[order], x[order].T, conv[order], residual[order],
            tuple(channels[i] for i in cp.asnumpy(order)))


def _properties(adc, mod):
    """Transition amplitudes in the active MOs and spin-summed intensities."""
    if adc.method_type == 'ee':
        x = tuple(mod.get_trans_moments(adc))
        dipole = -cp.asarray(adc.mol.intor('int1e_r', comp=3))
        mu = sum(cp.einsum('xpq,npq->xn', c.T @ dipole @ c, d)
                 for c, d in zip(adc.mo_coeff, x))
        adc.transition_dipole = mu.T
        p = 2./3 * adc.E * cp.sum(mu**2, axis=0)
    else:
        # Avoid allocating n_mo complete transition vectors at once.
        x = tuple(cp.stack([mod.get_trans_moments_orbital(adc, i, spin) @ adc.U
                            for i in range(n)])
                  for spin, n in zip(('alpha', 'beta'), adc._nmo))
        p = sum(cp.sum(z*z, axis=0) for z in x)
    if not bool(cp.isfinite(p).all()):
        raise ArithmeticError('nonfinite UADC transition properties')
    return p, x


def _reference_density(adc):
    """Second-order unrelaxed UHF ground density on active orbitals."""
    aa, ab, bb = adc.t2[0]
    result = []
    for same, mixed, singles in ((aa, ab, adc.t1[0][0]),
                                 (bb, ab.transpose(1, 0, 3, 2), adc.t1[0][1])):
        i, _, a, _ = same.shape
        oo = cp.eye(i)
        vv = cp.zeros((a, a))
        for t, factor in ((same, .5), (mixed, 1.)):
            oo -= factor * cp.einsum('ijab,kjab->ik', t, t)
            vv += factor * cp.einsum('ijab,ijcb->ac', t, t)
        result.append(cp.vstack((cp.hstack((oo, singles)), cp.hstack((singles.T, vv)))))
    return tuple(result)


def _embed(adc, dm, with_frozen, ao_repr, transition=False):
    """Restore frozen MOs at their original indices, optionally convert to AO."""
    result = []
    for s, d in enumerate(dm):
        c = adc.mo_coeff[s]
        if with_frozen:
            c = adc.mo_coeff_hf[s]
            occ = adc.mo_occ[s]
            idx = cp.asarray(np.flatnonzero(adc.masks[s]))
            n = len(occ)
            full = cp.zeros((*d.shape[:-2], n, n))
            if not transition:
                full += cp.diag(cp.asarray(occ))
            full[..., idx[:, None], idx] = d
            d = full
        result.append(c @ d @ c.T if ao_repr else d)
    return tuple(result)


class UADC(lib.StreamObject):
    """GPU ADC(2) for canonical, real molecular UHF orbitals.

    Accept PySCF and GPU4PySCF UHF objects. An integer frozen core count
    applies to both spins. A pair of spin-specific counts or index lists
    can also freeze selected virtual orbitals. Properties are opt-in.
    IP/EA roots carry one spin component. Their pole strengths have no
    restricted factor of two. EE conserves M_s and includes both bright
    and dark states. Call density_fit(auxbasis) to fit just the correlation
    integrals. The HF reference may independently use exact or fitted J/K.
    """

    device = 'gpu'
    ncvs = None
    max_space = 64
    max_cycle = 60
    conv_tol = 1.e-9
    tol_residual = 1.e-7
    density_fit = _adc_df.density_fit

    def __init__(self, mf, frozen=None, method_type='ee', method='adc(2)',
                 compute_properties=False, approx_trans_moments=False):
        from ._population import real_array

        if getattr(mf, 'device', 'cpu') == 'gpu':
            mf = mf.to_cpu()
        if not isinstance(mf, scf.uhf.UHF) or mf.istype('KohnShamDFT'):
            raise TypeError('UADC requires a molecular UHF reference')
        if hasattr(mf.mol, 'lattice_vectors') or not isinstance(
                getattr(mf, 'with_df', None), (type(None), df.DF)):
            raise NotImplementedError('UADC requires a molecular UHF or DF-UHF reference')
        if not mf.converged:
            raise RuntimeError('converge the UHF reference before UADC')
        self._scf, self.mol = mf, mf.mol
        self.stdout, self.verbose = mf.stdout, mf.verbose
        self.scf_energy = float(mf.e_tot)
        if not np.isfinite(self.scf_energy):
            raise ValueError('UHF energy must be finite')
        self.method, self.method_type = method, method_type
        self.compute_properties = compute_properties
        self.approx_trans_moments = approx_trans_moments
        self.with_df = None
        self._options()

        def pair(value, name):
            if value is None or len(value) != 2:
                raise ValueError(f'expected alpha and beta {name}')
            return tuple(real_array(np, a, name).copy() for a in value)

        self.mo_occ = pair(mf.mo_occ, 'occupations')
        self.mo_coeff_hf = pair(mf.mo_coeff, 'MO coefficients')
        energies = pair(mf.mo_energy, 'MO energies')
        for n, c, eps, no in zip(self.mo_occ, self.mo_coeff_hf, energies, mf.nelec):
            if (n.ndim != 1 or c.shape != (self.mol.nao, len(n)) or eps.shape != n.shape
                    or not np.array_equal(n, np.arange(len(n)) < no)):
                raise ValueError('expected occupied-first canonical UHF orbitals with 0/1 occupations')

        self._masks = _masks(frozen, self.mo_occ)
        self._frozen = tuple(tuple(np.flatnonzero(~m)) for m in self._masks)
        self.mo_coeff = tuple(c[:, m] for c, m in zip(self.mo_coeff_hf, self._masks))
        self.mo_energy_a, self.mo_energy_b = (eps[m] for eps, m in zip(energies, self._masks))
        self._nocc = tuple(int(n[m].sum()) for n, m in zip(self.mo_occ, self._masks))
        self._nmo = tuple(c.shape[1] for c in self.mo_coeff)
        self._nvir = tuple(n-i for n, i in zip(self._nmo, self._nocc))
        for eps, i in zip((self.mo_energy_a, self.mo_energy_b), self._nocc):
            if eps[i:].min() - eps[:i].max() <= 1.e-12:
                raise ValueError('UADC requires a positive occupied-virtual gap in each spin')
        self._clear()

    def get_frozen_mask(self):
        return tuple(m.copy() for m in self._masks)

    @property
    def frozen(self):
        """Frozen MO indices per spin. Construct a new solver to change them."""
        return self._frozen

    def _amplitudes(self, amp, dev, eris):
        return amp.compute_amplitudes(dev, eris)

    def _projection(self):
        """Optional full ISR indices per configuration block."""
        if self.ncvs is not None:
            raise NotImplementedError('use CVSIP or CVSEE to select core orbitals')
        return None

    def _options(self):
        if str(self.method).lower() != 'adc(2)' or str(self.method_type).lower() not in ('ip', 'ea', 'ee'):
            raise NotImplementedError('UADC supports adc(2) for ip, ea and ee')
        _adc_df.check_fit(self)
        if not isinstance(self.compute_properties, (bool, np.bool_)) or (
                self.approx_trans_moments is not None
                and not isinstance(self.approx_trans_moments, (bool, np.bool_))):
            raise ValueError('set compute_properties and approx_trans_moments with booleans')
        if not all(_integer(n) and n > 0 for n in (self.max_cycle, self.max_space)):
            raise ValueError('max_cycle and max_space must be positive integers')
        if not all(np.isfinite(t) and t > 0 for t in (self.conv_tol, self.tol_residual)):
            raise ValueError('use finite, positive convergence tolerances')

    def _clear(self):
        self.E = self.U = self.P = self.X = self.conv = self.residual = None
        self.e_corr = self.t1 = self.t2 = self._adc_es = self.spin_channels = None
        self.reference_s2 = None

    def kernel(self, nroots=1, guess=None, eris=None):
        """Return host (energies, column eigenvectors, strengths, (Xa, Xb)).

        Xs has shape (nmo_s, nroots) for IP/EA and (nroots, nmo_s,
        nmo_s) for EE in the active spin MO space. Energies are in Eh.
        If properties are disabled P and X are both None. Guess vectors
        augment the iterative starting space. Small blocks use direct
        diagonalization independently of the supplied guesses. Guesses do not
        request targeted roots. Rows or columns are accepted, with columns
        taking precedence for square input.
        """
        self._clear()
        self._options()
        kind = self.method_type.lower()
        dim = sum(_blocks(kind, self._nocc, self._nvir))
        projection = self._projection()
        available = dim if projection is None else sum(map(len, projection))
        if not _integer(nroots) or not 1 <= nroots <= available:
            raise ValueError(f'nroots must be a positive integer no greater than {available}')
        if eris is not None:
            raise NotImplementedError('UADC builds its own device MO integrals')
        if not self._scf.converged:
            raise RuntimeError('converge the UHF reference before UADC')
        if guess is not None:
            guess = cp.asarray(guess)
            if guess.ndim == 1 and nroots == 1:
                guess = guess[None, :]
            if guess.shape == (dim, nroots):
                guess = guess.T
            if guess.shape != (nroots, dim) or guess.dtype.kind not in 'fiu':
                raise ValueError(f'guess needs {nroots} real vectors of length {dim}')
            guess = guess.astype(cp.float64, copy=False)
            trial = guess if projection is None else guess[:, cp.asarray(np.concatenate(projection))]
            if not bool(cp.isfinite(guess).all()) or len(_orth(trial, None)) != nroots:
                raise ValueError('trial vectors must be finite and linearly independent')
            del trial

        log = logger.new_logger(self)
        amp, modules = _equations()
        dev = SimpleNamespace(
            mol=self.mol, _scf=self._scf, stdout=self.stdout, verbose=self.verbose,
            method='adc(2)', method_type=kind, f_ov=None, with_df=self.with_df,
            approx_trans_moments=not self.compute_properties or bool(self.approx_trans_moments),
            _nocc=self._nocc, _nvir=self._nvir, _nmo=self._nmo,
            nocc_a=self._nocc[0], nocc_b=self._nocc[1], nvir_a=self._nvir[0],
            nvir_b=self._nvir[1], nmo_a=self._nmo[0], nmo_b=self._nmo[1],
            mo_energy_a=cp.asarray(self.mo_energy_a), mo_energy_b=cp.asarray(self.mo_energy_b),
            mo_coeff=tuple(map(cp.asarray, self.mo_coeff)),
            mo_coeff_hf=tuple(map(cp.asarray, self.mo_coeff_hf)),
            mo_occ=self.mo_occ, masks=self.get_frozen_mask(),
            max_cycle=self.max_cycle, max_space=self.max_space,
            conv_tol=self.conv_tol, tol_residual=self.tol_residual)
        dev.overlap = cp.asarray(self.mol.intor_symmetric('int1e_ovlp'))
        for c in dev.mo_coeff_hf:
            err = cp.max(abs(c.T @ dev.overlap @ c - cp.eye(c.shape[1])))
            if not float(err) < 1.e-7:
                raise ValueError('UHF orbitals must be orthonormal in the AO metric')
        # UHF allows mf.nelec to override mol.spin. Use the validated
        # full occupations here, including any frozen occupied orbitals.
        na, nb = (int(n.sum()) for n in self.mo_occ)
        ca, cb = dev.mo_coeff_hf
        ab = ca[:, :na].T @ dev.overlap @ cb[:, :nb]
        self.reference_s2 = .25*(na-nb)**2 + .5*(na+nb) - float(cp.sum(ab**2))
        eris = _eris(dev)
        dev.t1, dev.t2, _ = self._amplitudes(amp, dev, eris)
        dev.e_corr = float(amp.compute_energy(dev, dev.t1, dev.t2, eris))
        if not np.isfinite(dev.e_corr):
            raise ArithmeticError('nonfinite UADC reference energy')
        mod = modules[kind]
        dev.E, dev.U, conv, residual, labels = _solve(
            dev, mod, eris, int(nroots), guess, projection)
        del eris
        self.conv, self.residual = cp.asnumpy(conv), cp.asnumpy(residual)
        dev.conv, dev.residual, dev.spin_channels = conv, residual, labels
        dev.P = dev.X = None
        if self.compute_properties:
            dev.P, dev.X = _properties(dev, mod)
            self.P, self.X = cp.asnumpy(dev.P), tuple(map(cp.asnumpy, dev.X))
        self.E, self.U = cp.asnumpy(dev.E), cp.asnumpy(dev.U)
        self.e_corr, self.t1, self.t2 = dev.e_corr, dev.t1, dev.t2
        self.spin_channels = labels
        self._adc_es = dev
        for i, (e, label) in enumerate(zip(self.E, labels)):
            log.info('UADC(2)-%s root %d (%s)  %.10f Eh  |r|=%.3g',
                     kind.upper(), i, label, e, self.residual[i])
        return self.E, self.U, self.P, self.X

    def _state(self, density=False):
        if self._adc_es is None:
            raise RuntimeError('run the UADC kernel first')
        if density and self._adc_es.approx_trans_moments:
            raise ValueError('density needs compute_properties=True and approx_trans_moments=False')
        if self.X is None:
            raise ValueError('run with compute_properties=True')
        return self._adc_es

    def compute_dyson_mo(self):
        """Spin-resolved Dyson coefficients in the AO basis (IP/EA)."""
        dev = self._state()
        if dev.method_type == 'ee':
            raise ValueError('Dyson amplitudes require IP or EA')
        return tuple(cp.asnumpy(c @ x) for c, x in zip(dev.mo_coeff, dev.X))

    def transition_density(self, with_frozen=True, ao_repr=False):
        """EE spin transition densities with leading singles in the ov block."""
        dev = self._state()
        if dev.method_type != 'ee':
            raise ValueError('transition densities require EE')
        dm = _embed(dev, dev.X, with_frozen, ao_repr, True)
        return tuple(map(cp.asnumpy, dm))

    def make_ref_rdm1(self, with_frozen=True, ao_repr=False):
        """Fixed-orbital reference densities (alpha, beta)."""
        dev = self._state(density=True)
        dm = _embed(dev, _reference_density(dev), with_frozen, ao_repr)
        return tuple(map(cp.asnumpy, dm))

    def _state_density(self, with_frozen, ao_repr):
        dev = self._state(density=True)
        mod = _equations()[1][dev.method_type]
        parts = [mod.make_rdm1_eigenvectors(dev, u, u) for u in dev.U.T]
        return _embed(dev, tuple(map(cp.stack, zip(*parts))), with_frozen, ao_repr)

    def make_rdm1(self, with_frozen=True, ao_repr=False):
        """Unrelaxed state densities, one (nroots,nmo,nmo) array per spin."""
        return tuple(map(cp.asnumpy, self._state_density(with_frozen, ao_repr)))

    def get_spin_square(self):
        """EE state <S²> and (Nalpha,Nbeta) from the ADC effective operators."""
        dev = self._state(density=True)
        if dev.method_type != 'ee':
            raise NotImplementedError('state spin squares are available for EE only')
        ctx = SimpleNamespace(**vars(dev))
        ctx.frozen = self.frozen if any(not m.all() for m in dev.masks) else None
        ctx.get_frozen_mask = lambda: tuple(map(cp.asarray, dev.masks))
        ctx.make_rdm1 = lambda: self._state_density(True, False)
        ctx._scf = SimpleNamespace(mol=self.mol, get_ovlp=lambda m: dev.overlap)
        spin, count = _equations()[1]['ee'].get_spin_square(ctx)
        return cp.asnumpy(spin), tuple(map(cp.asnumpy, count))
