"""GPU ADC(2) excitation, ionisation and attachment energies.

``UADC`` is the spin-resolved UHF implementation in ``uadc_gpu``. See
``docs/M1_UADC_GPU.md`` for its transition properties and frozen-orbital
conventions. The following description applies to closed-shell ``RADC``.

GPU4PySCF has no ADC.  PySCF's restricted ADC (``pyscf.adc.radc*``) is a
few thousand lines of ``lib.einsum`` over NumPy arrays, on the host, after
an AO->MO transformation on the host.  Here its own source runs with CuPy
as the array module: ``radc_amplitudes``, ``radc_ee``, ``radc_ip`` and
``radc_ea`` are compiled again into private namespaces whose ``np`` is
CuPy, whose ``lib.einsum`` is ``cupy.einsum`` and whose ``unpack_eri_1`` is
the identity (``ovvv`` is kept unpacked).  The algebra is then PySCF's
term for term -- the same intermediates, the same M_ab, the same sigma
vector -- with every array on the device.  The eigensolver is a device
block Davidson with PySCF's convergence test and preconditioner: PySCF's
host ``davidson_nosym1`` on o^2 v^2-long vectors was 95 % of an ADC(2)-EE
run (alanine dipeptide: 400 of 425 s in its subspace projections). By
default MO integrals come from ``fastmp2``'s exact half transformation.
``.density_fit(auxbasis)`` selects the GPU correlation fit described in
``docs/M1_ADC_DF.md`` independently of SCF fitting.

ADC(2) for EE (singlets), IP and EA.  ADC(2)-x and ADC(3) need the vvvv
ladder in the ADC matrix and are not enabled here.

Transition properties (``compute_properties=True``; roadmap M1, first queue
item 7) are PySCF's, evaluated on the device after the Davidson:

* EE: ``P`` = oscillator strengths (length gauge, singlets,
  ``f = 2/3 * 2 * E |<0|r|n>|^2``) and ``X`` = the MO transition density
  matrices ``T_pq`` of each root (``P_n = 4/3 E_n |sum_pq r_qp T_pq|^2``);
* IP / EA: ``P`` = spectroscopic factors ``2 sum_p |X_pn|^2``, summed over
  the two spin components of the spin-adapted root (0 < P <= 2; the pole
  strength is ``P / 2``, 1 for a Koopmans ionisation), and ``X`` = the
  spectroscopic amplitudes ``X_pn`` (one per MO and root).

Order of the transition moments (PySCF's intermediate state
representation, ISR): ``approx_trans_moments=False`` uses the full
second-order ADC(2) ISR moments, with the second-order doubles amplitudes
``t2_2`` that need the vvvv ladder on the MP1 amplitudes. Fitting builds
this in virtual slabs. ``approx_trans_moments=True`` omits second-order
amplitudes. With conventional EE integrals the default (``None``) takes
the full moments when the vvvv block fits in 40 % of free device memory,
else the approximation, with a warning. Fitted EE defaults to full moments.
IP/EA moments need only the second-order singles ``t1_2`` (no vvvv) and are
always full by default.  Energies do not depend on this choice.

    from electrolites import adc_gpu
    e, v, p, x = adc_gpu.RADC(gpu_mf, method_type='ee').kernel(nroots=5)
    a = adc_gpu.RADC(gpu_mf, method_type='ip', compute_properties=True)
    e, v, spec_factors, amplitudes = a.kernel(nroots=5)
"""
import inspect
import types

import numpy
import cupy as cp

from pyscf import lib as _pylib
from pyscf.adc import radc as _radc
from pyscf.adc import radc_amplitudes as _amp
from pyscf.adc import radc_ee as _ee
from pyscf.adc import radc_ip as _ip
from pyscf.adc import radc_ea as _ea
from pyscf.lib import logger
from electrolites import _adc_df
from electrolites.uadc_gpu import UADC as UADC


class _CuPyAsNumPy(types.ModuleType):
    """``np`` for the transplanted modules: CuPy, with NumPy's dtypes and
    integer scalar types for ``isinstance`` checks."""

    def __init__(self):
        super().__init__('numpy_on_cupy')

    def __getattr__(self, name):
        if name in ('integer', 'floating', 'complexfloating', 'double',
                    'float64', 'int64', 'int32', 'bool_'):
            return getattr(numpy, name)
        return getattr(cp, name)


PROF = {}


def _einsum(subscripts, *ops, **kw):
    # The EE state density has four-factor terms. Contracting its two
    # doubles first can form a tensor with four free virtual indices.
    optimize = len(ops) >= 4 and kw.get('optimize', False)
    ops = [cp.asarray(o) for o in ops]
    if PROF.get('on'):
        import time
        cp.cuda.Stream.null.synchronize()
        t = time.perf_counter()
        out = cp.einsum(subscripts, *ops, optimize=optimize)
        cp.cuda.Stream.null.synchronize()
        key = (subscripts, tuple(o.shape for o in ops))
        PROF[key] = PROF.get(key, 0.) + time.perf_counter() - t
        return out
    return cp.einsum(subscripts, *ops, optimize=optimize)


def _direct_sum(subscripts, *ops):
    """``lib.direct_sum`` on device arrays ('-i+jab->ijab' & co.)."""
    import re
    lhs, rhs = subscripts.replace(' ', '').split('->')
    terms = re.findall(r'([+-]?)([A-Za-z]+)', lhs)
    out = 0
    for (sign, sub), op in zip(terms, ops):
        op = cp.asarray(op)
        order = ''.join(c for c in rhs if c in sub)
        arr = cp.einsum(sub + '->' + order, op)
        shape = [arr.shape[order.index(c)] if c in sub else 1 for c in rhs]
        arr = arr.reshape(shape)
        out = out - arr if sign == '-' else out + arr
    return out


class _DictH5(dict):
    """``lib.H5TmpFile`` stand-in holding device arrays."""

    def create_dataset(self, name, shape=None, dtype='d', data=None, **kw):
        arr = cp.zeros(shape, dtype) if data is None else cp.asarray(data)
        self[name] = arr
        return arr

    def flush(self):
        pass


class _Lib(types.ModuleType):
    def __init__(self):
        super().__init__('pyscf_lib_on_cupy')
        self.einsum = _einsum
        self.direct_sum = _direct_sum
        self.H5TmpFile = _DictH5

    def __getattr__(self, name):
        return getattr(_pylib, name)


class _AO2MO(types.ModuleType):
    calculate_chunk_size = staticmethod(_adc_df.calculate_chunk_size)

    def __init__(self):
        super().__init__('radc_ao2mo_on_cupy')

    @staticmethod
    def unpack_eri_1(eri, nvir):
        return eri

    def __getattr__(self, name):
        from pyscf.adc import radc_ao2mo
        return getattr(radc_ao2mo, name)


_NP, _LIB, _A2M = _CuPyAsNumPy(), _Lib(), _AO2MO()


def _transplant(mod, extra=None):
    src = inspect.getsource(mod)
    ns = {'__name__': 'electrolites.adc_gpu.' + mod.__name__.rsplit('.')[-1],
          '__file__': mod.__file__}
    exec(compile(src, mod.__file__, 'exec'), ns)
    ns.update(np=_NP, lib=_LIB, radc_ao2mo=_A2M, dfadc=_adc_df)
    if extra:
        ns.update(extra)
    return types.SimpleNamespace(**ns)


AMP = _transplant(_amp, dict(contract_ladder=_adc_df.contract_ladder,
                             _create_t2_h5cache=_DictH5))
_extra = {'radc_amplitudes': AMP}
EE = _transplant(_ee, _extra)
IP = _transplant(_ip, _extra)
EA = _transplant(_ea, _extra)


class _ERIs:
    """oooo, ovoo, oovv, ovvo, ovvv (unpacked) on the device; vvvv in
    PySCF's ``(ac, bd)`` layout when ``with_vvvv``."""

    def __init__(self, adc, with_vvvv=False, transform=None):
        from electrolites import fastmp2
        mo = cp.asarray(adc.mo_coeff)
        no = adc._nocc
        orbo, orbv = mo[:, :no], mo[:, no:]
        if transform is None:
            def transform(*coeff):
                return cp.asarray(fastmp2.get_int4c2e_ovpq(adc.mol, *coeff))

        self.ovvv = transform(orbo, orbv, orbv, orbv)
        ovon = transform(orbo, orbv, orbo, mo)
        self.ovoo = cp.ascontiguousarray(ovon[:, :, :, :no])
        self.ovvo = cp.ascontiguousarray(
            ovon[:, :, :, no:].transpose(0, 1, 3, 2))
        ovon = None
        oonn = transform(orbo, orbo, mo, mo)
        self.oooo = cp.ascontiguousarray(oonn[:, :, :no, :no])
        self.oovv = cp.ascontiguousarray(oonn[:, :, no:, no:])
        oonn = None
        self.vvvv = None
        if with_vvvv:
            nv = orbv.shape[1]
            vvvv = transform(orbv, orbv, orbv, orbv)
            self.vvvv = cp.ascontiguousarray(
                vvvv.reshape(nv, nv, nv, nv).transpose(0, 2, 1, 3)
            ).reshape(nv * nv, nv * nv)
            vvvv = None
        self.Lov = self.Lvv = None


def _es_class(kind):
    mod = {'ee': EE, 'ip': IP, 'ea': EA}[kind]
    base = getattr(mod, 'RADC' + kind.upper())

    class GPU(base):
        def kernel(self, nroots=1, guess=None, eris=None):
            return _es_kernel(self, nroots, guess, eris)

    GPU.__name__ = base.__name__
    return GPU


def _davidson(matvec, x0, diag, nroots, tol, tol_residual, max_cycle,
              max_space, log):
    """Block Davidson for the lowest roots of the ADC matrix on the device.
    PySCF's ADC matrix is not symmetric in its spin-adapted doubles basis,
    so, as ``davidson_nosym1``: the projected matrix is diagonalised as a
    general one (on the host: it is at most max_space wide), complex pairs
    are dropped, the right Ritz vectors are kept, PySCF's convergence test
    (energy change < tol and residual < tol_residual) and diagonal
    preconditioner."""
    def orth(vs, basis):
        # normalise first, so that the 1e-7 test below measures linear
        # dependence, not the size of the correction: an absolute test
        # dropped the corrections of roots with |r| ~ 1e-8 and the
        # residuals stalled there (glycine EE, all 50 cycles)
        out = []
        for v in vs:
            v = v / cp.linalg.norm(v)
            for _ in range(2):
                if basis is not None and len(basis):
                    v = v - basis.T @ (basis @ v)
                for u in out:
                    v = v - u * (u @ v)
            nrm = cp.linalg.norm(v)
            if nrm > 1e-7:
                out.append(v / nrm)
        return out

    nwant = len(x0)              # roots tracked (nroots + spare guesses)
    V = cp.stack(orth(list(x0), None))
    # PySCF's sigma functions may work in place on their argument: copies
    AV = cp.stack([matvec(v.copy()) for v in V])
    e_last = None
    conv = numpy.zeros(nroots, dtype=bool)
    X = V[:nroots]
    for it in range(max_cycle):
        H = cp.asnumpy(V @ AV.T)
        w, c = numpy.linalg.eig(H)
        real = numpy.where(abs(w.imag) < 1e-3)[0]
        w, c = w[real].real, c[:, real].real
        order = numpy.argsort(w)[:nwant]
        w, c = w[order], cp.asarray(c[:, order])
        X = c.T @ V
        AX = c.T @ AV
        nrm = cp.linalg.norm(X, axis=1)
        X /= nrm[:, None]
        AX /= nrm[:, None]
        wd = cp.asarray(w)
        R = AX - wd[:, None] * X
        rnorm = cp.asnumpy(cp.linalg.norm(R, axis=1))
        if e_last is not None and len(e_last) == len(w):
            de = abs(w - e_last)
        else:
            de = numpy.ones(len(w))
        # In a two-orbital problem the initial guesses already span the
        # full space. An exact eigenpair needs no second Ritz iteration.
        conv = ((de < tol) | (rnorm < 1.e-12)) & (rnorm < tol_residual)
        log.debug('ADC Davidson %d  space %d  |r| %s  dE %s', it, len(V),
                  rnorm, de)
        e_last = w
        if conv[:nroots].all():
            break
        new = []
        # corrections for the wanted roots only; the spare Ritz vectors stay
        # in the space (and survive restarts) so that a lower root missed
        # by the guess can still enter
        for k in numpy.where(~conv[:nroots])[0]:
            d = wd[k] - diag
            d = cp.where(abs(d) < 1e-8, 1e-8, d)
            new.append(R[k] / d)
        if len(V) + len(new) > max_space:
            # restart on the Ritz vectors, orthonormalised
            q, r_ = cp.linalg.qr(X.T)
            V = q.T
            AV = cp.linalg.solve(r_.T, AX)
        new = orth(new, V)
        if not new:
            break
        Vn = cp.stack(new)
        AVn = cp.stack([matvec(v.copy()) for v in Vn])
        V = cp.vstack([V, Vn])
        AV = cp.vstack([AV, AVn])
    return conv[:nroots], e_last[:nroots], cp.asnumpy(X[:nroots])


def _es_kernel(es, nroots, guess, eris):
    from electrolites.eom_gpu import _on_pool
    return _on_pool(_es_kernel_impl)(es, nroots, guess, eris)


def _es_kernel_impl(es, nroots, guess, eris):
    """``radc.kernel`` with the device Davidson (PySCF's host Davidson on
    o^2 v^2 vectors was 95 % of an ADC(2)-EE run)."""
    from pyscf.data.nist import HARTREE2EV
    log = logger.new_logger(es)
    imds = es.get_imds(eris)
    diag = cp.asarray(es.get_diag(imds, eris))
    sigma = es.matvec(imds, eris)
    # spare guesses: a nonsymmetric Davidson started on exactly nroots unit
    # vectors can converge onto a higher root (water EA, 4th root)
    nwant = min(len(diag), nroots + max(3, nroots // 2))
    if guess is None:
        idx = cp.argsort(diag)[:nwant]
        x0 = cp.zeros((nwant, len(diag)))
        x0[cp.arange(nwant), idx] = 1.
    else:
        x0 = cp.asarray(numpy.asarray(guess)).reshape(nroots, -1)
    # trial vectors and their products live on the device: cap the space
    # by the free memory (two arrays of max_space vectors)
    free = cp.cuda.runtime.memGetInfo()[0] + \
        cp.get_default_memory_pool().free_bytes()
    room = int(.5 * free // (2 * 8 * len(diag)))
    max_space = max(es.max_space, 4 * nroots) + nwant
    if room < max_space:
        if room < 2 * nwant:
            raise MemoryError(f'ADC Davidson: {room} trial vectors of '
                              f'{len(diag)} fit on the device')
        log.warn('ADC Davidson: subspace capped at %d vectors (memory)', room)
        max_space = room
    conv, e, U = _davidson(sigma, x0, diag, nroots, es.conv_tol,
                           es.tol_residual, es.max_cycle, max_space, log)
    es.E, es.U, es.conv = e, U.T.copy(), conv
    es.P = es.X = None
    if es.compute_properties:
        # PySCF's get_properties on device arrays (it renormalises U in
        # place in the spin-adapted doubles metric)
        es.U = cp.asarray(es.U)
        es.E = cp.asarray(e)
        P, X = es.get_properties(nroots)
        es.P, es.X = cp.asnumpy(P).real, cp.asnumpy(X)
        es.U, es.E = cp.asnumpy(es.U), e
    for n in range(nroots):
        extra = ''
        if es.P is not None:
            extra = ('  |  %s = %10.8f' % ('Osc. strength' if
                                           es.method_type == 'ee' else
                                           'Spec. factor', es.P[n]))
        log.info('%s root %d  |  Energy (Eh) = %14.10f  |  Energy (eV) = '
                 '%12.8f%s  |  conv = %s', es.method, n, e[n],
                 e[n] * HARTREE2EV, extra, conv[n])
    if not conv.all():
        log.warn('ADC Davidson: %d root(s) did not converge',
                 int((~conv).sum()))
    return es.E, es.U, es.P, es.X


class RADC(_radc.RADC):
    """PySCF's ``RADC`` (ADC(2): EE, IP, EA) with integrals, amplitudes and
    sigma vectors on the device. Call density_fit(auxbasis) to fit the
    correlation integrals independently of the HF reference."""

    compute_amplitudes = AMP.compute_amplitudes
    compute_energy = AMP.compute_energy
    density_fit = _adc_df.density_fit

    def __init__(self, mf, frozen=None, method_type='ee', method='adc(2)',
                 compute_properties=False, approx_trans_moments=None):
        if getattr(mf, 'device', 'cpu') == 'gpu':
            mf = mf.to_cpu()
        _radc.RADC.__init__(self, mf, frozen=frozen)
        self.method_type = method_type
        self.method = method
        self.compute_properties = compute_properties
        self.approx_trans_moments = approx_trans_moments
        self._clear()

    def _clear(self):
        self.e_corr = self.t1 = self.t2 = self._adc_es = None
        self.imds.t2_1_vvvv = None

    def _full_moments(self, log):
        """Default to full moments. Check dense vvvv memory for conventional EE."""
        if not self.compute_properties:
            return False
        if self.approx_trans_moments is not None:
            return not self.approx_trans_moments
        if self.method_type.lower() != 'ee' or self.with_df is not None:
            return True          # no dense vvvv required
        nv = self._nvir
        free = cp.cuda.runtime.memGetInfo()[0] + \
            cp.get_default_memory_pool().free_bytes()
        if 8. * nv**4 < .4 * free:
            return True
        log.warn('ADC(2) properties: the vvvv block (%.1f GB) does not fit; '
                 'transition moments without the second-order doubles '
                 '(approx_trans_moments=True)', 8. * nv**4 / 1e9)
        return False

    def transform_integrals(self):
        if self.with_df is not None:
            return _adc_df.build(self)
        return super().transform_integrals()

    def kernel_gs(self):
        """Compute the same device reference amplitudes as kernel()."""
        return self._kernel(1, None, None, ground_only=True)

    def kernel(self, nroots=1, guess=None, eris=None):
        return self._kernel(nroots, guess, eris)

    def ip_cvs_adc(self, *args, **kwargs):
        raise NotImplementedError('use electrolites.radc_cvs.CVSIP for core ionization')

    def compute_dyson_mo(self):
        """Return IP or EA Dyson orbitals as AO-by-root columns."""
        if self._adc_es is None:
            raise RuntimeError('run the RADC kernel first')
        if self._adc_es.method_type == 'ee':
            raise ValueError('Dyson amplitudes require IP or EA')
        if self._adc_es.X is None:
            raise ValueError('run with compute_properties=True')
        return cp.asnumpy(cp.asarray(self.mo_coeff) @ cp.asarray(self._adc_es.X))

    def _check_reference(self, nroots, eris):
        from pyscf import scf

        if (not isinstance(self._scf, scf.hf.RHF) or self._scf.istype('KohnShamDFT')
                or self._scf.istype('ROHF') or self.mol.spin
                or hasattr(self.mol, 'lattice_vectors')):
            raise NotImplementedError('RADC requires molecular closed-shell RHF')
        if not self._scf.converged:
            raise RuntimeError('converge the RHF reference before RADC')
        if not numpy.isrealobj(self.mo_coeff) or not numpy.isrealobj(self.mo_energy):
            raise NotImplementedError('RADC requires real RHF orbitals')
        no, nv = self._nocc, self._nvir
        occ = numpy.arange(len(self.mo_occ)) < self.mol.nelectron // 2
        if (not numpy.array_equal(self.mo_occ, 2 * occ)
                or self.mo_coeff.shape != (self.mol.nao, no + nv)
                or self.mo_energy.shape != (no + nv,)
                or not numpy.isfinite(self.mo_coeff).all() or not numpy.isfinite(self.mo_energy).all()
                or not numpy.isfinite(self.scf_energy)):
            raise ValueError('RADC requires finite occupied-first RHF orbitals with 0/2 occupations')
        if min(no, nv) < 1 or self.mo_energy[no:].min() - self.mo_energy[:no].max() <= 1.e-12:
            raise ValueError('RADC requires a positive occupied-virtual gap')
        if not isinstance(self.compute_properties, (bool, numpy.bool_)) or (
                self.approx_trans_moments is not None
                and not isinstance(self.approx_trans_moments, (bool, numpy.bool_))):
            raise ValueError('set compute_properties and approx_trans_moments with booleans')
        dim = {'ee': no*nv, 'ip': no, 'ea': nv}[self.method_type] * (1 + no*nv)
        if (not isinstance(nroots, (int, numpy.integer)) or isinstance(nroots, bool)
                or not 1 <= nroots <= dim):
            raise ValueError(f'nroots must be a positive integer no greater than {dim}')
        if eris is not None:
            raise NotImplementedError('RADC builds its own device MO integrals')

    def _check_options(self, nroots, eris):
        if self.ncvs is not None:
            raise NotImplementedError('use electrolites.radc_cvs.CVSIP or CVSEE to select core holes')
        if self.with_df is not None:
            self._check_reference(nroots, eris)

    def _conventional(self, with_vvvv):
        return _ERIs(self, with_vvvv=with_vvvv)

    def _solve_es(self, es, nroots, guess, eris):
        return es.kernel(nroots, guess, eris)

    def _kernel(self, nroots, guess, eris, *, ground_only=False):
        self._clear()
        self.method = self.method.lower()
        self.method_type = self.method_type.lower()
        if self.method != 'adc(2)' or self.method_type not in ('ee', 'ip', 'ea'):
            raise NotImplementedError('GPU RADC supports adc(2) for ee, ip and ea')
        _adc_df.check_fit(self)
        self._check_options(nroots, eris)
        log = logger.new_logger(self)
        user_approx = self.approx_trans_moments
        full = self._full_moments(log)
        self.approx_trans_moments = not full
        host_e = self.mo_energy
        try:
            if self.with_df is not None:
                eris = self.transform_integrals()
            elif eris is None:
                eris = self._conventional(full and self.method_type == 'ee')
            self.mo_energy = cp.asarray(host_e)
            self.e_corr, self.t1, self.t2 = AMP.compute_amplitudes_energy(
                self, eris=eris, verbose=self.verbose)
            self.e_corr = float(self.e_corr)
            log.note('MP2 correlation energy of reference state (a.u.) = '
                     '%.8f', self.e_corr)
            if ground_only:
                return self.e_corr, self.t1, self.t2
            es = _es_class(self.method_type)(self)
            es.compute_properties = self.compute_properties
            e, v, p, x = self._solve_es(es, nroots, guess, eris)
        finally:
            self.mo_energy = host_e
            # Preserve the requested automatic choice across changes of
            # sector, integral type, or compute_properties on the same solver.
            self.approx_trans_moments = user_approx
        self._adc_es = es
        return e, v, p, x
