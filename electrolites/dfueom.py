"""Open-shell EOM-CCSD on the GPU for ``DFUCCSD`` (UHF and semicanonical
high-spin ROHF references; roadmap M2 correlation track item 11,
`docs/M2_DFUEOM.md`).

PySCF's ``pyscf.cc.eom_uccsd`` and ``uintermediates`` run on the device:
their source is executed with NumPy and ``pyscf.lib`` replaced by CuPy
shims (``adc_gpu``'s ``_CuPyAsNumPy`` and ``_Lib``, plus the index and
packing helpers these modules use), so the equations, vector layouts,
guesses and diagonals are PySCF's term for term. What is ours:

- the integrals: item 7's fitted blocks (``_UEris``), the o v^3 slices
  ``get_ovvv`` & co. formed from B on request;
- the four-virtual contractions (``_contract_vvvv_t2`` and siblings) as
  fitted ladders in virtual blocks, never a v^4 array;
- the packed transposes for IP/EA (``_ueom_left``), spin-conserving EE
  (the homogeneous UCCSD Lambda equations) and spin-flip EE (``_ueom_sf_left``);
- the Davidson solver (``eom_gpu._davidson_nosym``) on the device.

    mycc = DFUCCSD(mf, frozen=ncore).run()
    e, v = mycc.ipccsd(nroots=4)          # EOM-IP (N-1)
    e, v = mycc.eaccsd(nroots=4)          # EOM-EA (N+1)
    e, lvec = mycc.eaccsd(nroots=4, left=True)
    e, v = mycc.eomee_ccsd(nroots=4)      # EOM-EE, spin-conserving
    e, v = mycc.eomsf_ccsd(nroots=4)      # EOM-EE, spin-flip (M_s +/- 1)
    el, lvec = mycc.eomsf_ccsd(nroots=4, guess=v, left=True)
    e, v = mycc.eeccsd(nroots=4)          # the lowest of both

The diagonal includes the fitted four-virtual terms even without stored
vvvv integrals. Koopmans and user guesses target roots by overlap.
"""
import inspect
import types

import numpy
import cupy as cp

from pyscf.lib import logger

from electrolites import _ueom_left, _ueom_sf_left, adc_gpu
from electrolites import dfuccsd as _du
from electrolites.eom_gpu import _on_pool, _davidson_nosym

STATS = {}


def _tic():
    import time
    cp.cuda.Stream.null.synchronize()
    return time.perf_counter()


# ---------------------------------------------------------------- shims
def _take_2d(a, idx, idy, out=None):
    r = cp.asarray(a)[cp.asarray(idx)[:, None], cp.asarray(idy)]
    if out is not None:
        out[...] = r.reshape(out.shape)
        return out
    return r


def _takebak_2d(out, a, idx, idy, thread_safe=True):
    # Multiple packed entries may contribute to the same matrix element.
    cp.add.at(out, (cp.asarray(idx)[:, None], cp.asarray(idy)), cp.asarray(a))
    return out


class _UNP(adc_gpu._CuPyAsNumPy):
    """``np`` for the transplanted modules; offsets and sizes computed from
    Python tuples stay on the host."""

    @staticmethod
    def einsum(subscripts, *ops, **kwargs):
        return _einsum(subscripts, *ops)

    @staticmethod
    def cumsum(a, *args, **kwargs):
        if isinstance(a, (list, tuple)):
            return numpy.cumsum(a, *args, **kwargs)
        return cp.cumsum(a, *args, **kwargs)

    @staticmethod
    def sum(a, *args, **kwargs):
        if isinstance(a, (list, tuple)):
            return numpy.sum(a, *args, **kwargs)
        return cp.sum(a, *args, **kwargs)

    @staticmethod
    def split(a, sections, axis=0):
        if not isinstance(sections, int):
            sections = [int(x) for x in sections]
        return cp.split(cp.asarray(a), sections, axis)


def _einsum(subscripts, *ops, **kwargs):
    """``lib.einsum``: CuPy's einsum, with a contraction path for three or
    more operands (without one CuPy forms the full outer product: 21 TB
    for 'menf,mnf,jibe->ijb' at [Fe(H2O)6]3+/def2-SVP)."""
    if len(ops) < 3:
        return adc_gpu._einsum(subscripts, *ops)
    ops = [cp.asarray(o) for o in ops]
    if adc_gpu.PROF.get('on'):
        import time
        cp.cuda.Stream.null.synchronize()
        t = time.perf_counter()
        out = cp.einsum(subscripts, *ops, optimize=True)
        cp.cuda.Stream.null.synchronize()
        key = (subscripts, tuple(o.shape for o in ops))
        adc_gpu.PROF[key] = adc_gpu.PROF.get(key, 0.) + \
            time.perf_counter() - t
        return out
    return cp.einsum(subscripts, *ops, optimize=True)


class _ULib(adc_gpu._Lib):
    def __init__(self):
        super().__init__()
        self.einsum = _einsum
        self.take_2d = _take_2d
        self.takebak_2d = _takebak_2d


def _vec_s4(t1, t2):
    no, nv = t1.shape
    oi, oj = cp.tril_indices(no, -1)
    vi, vj = cp.tril_indices(nv, -1)
    return cp.hstack([t1.ravel(), t2[oi, oj][:, vi, vj].ravel()])


def _amp_s4(vec, no, nv):
    oi, oj = cp.tril_indices(no, -1)
    vi, vj = cp.tril_indices(nv, -1)
    nov = no * nv
    t1 = vec[:nov].reshape(no, nv).copy()
    x = vec[nov:].reshape(len(oi), len(vi))
    t2 = cp.zeros((no, no, nv, nv), dtype=vec.dtype)
    for (a, b), sa in (((oi, oj), 1), ((oj, oi), -1)):
        t2[a[:, None], b[:, None], vi, vj] = sa * x
        t2[a[:, None], b[:, None], vj, vi] = -sa * x
    return t1, t2


def amplitudes_to_vector(t1, t2, out=None):
    """PySCF ``uccsd.amplitudes_to_vector`` on the device."""
    return cp.hstack([_vec_s4(t1[0], t2[0]), _vec_s4(t1[1], t2[2]),
                      t2[1].ravel()])


def vector_to_amplitudes(vector, nmo, nocc):
    """PySCF ``uccsd.vector_to_amplitudes`` on the device."""
    (na, nb), (ma, mb) = nocc, nmo
    va, vb = ma - na, mb - nb
    sa = na * va + na * (na - 1) // 2 * va * (va - 1) // 2
    sb = nb * vb + nb * (nb - 1) // 2 * vb * (vb - 1) // 2
    t1a, t2aa = _amp_s4(vector[:sa], na, va)
    t1b, t2bb = _amp_s4(vector[sa:sa + sb], nb, vb)
    t2ab = vector[sa + sb:].reshape(na, nb, va, vb).copy()
    return (t1a, t1b), (t2aa, t2ab, t2bb)


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass


_UCC = types.SimpleNamespace(
    make_tau=_du.make_tau, make_tau_aa=_du.make_tau_aa,
    make_tau_ab=_du.make_tau_ab, amplitudes_to_vector=amplitudes_to_vector,
    vector_to_amplitudes=vector_to_amplitudes, _ChemistsERIs=_Dummy,
    UCCSD=_Dummy)

_DROP = ('import numpy as np', 'from pyscf import lib',
         'from pyscf.cc import uccsd', 'from pyscf.cc import uintermediates')


def _transplant(mod, pre):
    """Execute ``mod``'s source with ``pre`` (np, lib, uccsd, ...) bound
    before the module body runs, so module-level aliases and class
    attributes take the shims; the lines that would rebind PySCF's own
    ``UCCSD.EOM*`` are dropped."""
    # dropped lines are blanked, not removed: tracebacks keep PySCF's
    # line numbers
    lines = ['' if ln.strip() in _DROP
             or ln.strip().startswith('uccsd.UCCSD.') else ln
             for ln in inspect.getsource(mod).splitlines()]
    ns = {'__name__': 'electrolites.dfueom.' + mod.__name__.rsplit('.')[-1],
          '__file__': mod.__file__}
    ns.update(pre)
    exec(compile('\n'.join(lines), mod.__file__, 'exec'), ns)
    out = types.SimpleNamespace(**ns)
    out._ns = ns            # the functions' globals
    return out


def _modules():
    from pyscf.cc import eom_uccsd, uintermediates
    pre = {'np': _UNP(), 'lib': _ULib(), 'uccsd': _UCC}
    ui = _transplant(uintermediates, pre)
    eu = _transplant(eom_uccsd, dict(pre, uintermediates=ui))
    # the EA ladder through the CC shim (batched Davidson ladders)
    eu._ns['_add_vvvv_ea'] = _add_vvvv_ea
    return eu


_EU = None


def _eu():
    global _EU
    if _EU is None:
        _EU = _modules()
    return _EU


# ------------------------------------------------------------ integrals
def _ladder_rows(ints, x, s1, s2, anti=False):
    """y[r, a, b] = sum_cd (a c|b d) x[r, c, d], a, c of spin s1 and b, d
    of s2, from (a c|b d) slabs of at most ~1.5 GB built from B. ``anti``
    (s1 == s2): x antisymmetric in (c, d), and then so is y in (a, b);
    only b < a1 is formed per block of a."""
    nr, nv1, nv2 = x.shape
    out = cp.zeros((nr, nv1, nv2), dtype=x.dtype)
    if nr == 0 or nv1 == 0 or nv2 == 0:
        return out
    naux = ints.naux
    xx = cp.ascontiguousarray(x).reshape(nr, nv1 * nv2)
    b1, b2 = ints.B[s1]['vv'], ints.B[s2]['vv']
    budget = min(1.5e9, .08 * _du._avail())
    blk = int(max(1, min(nv1, budget / (8 * nv1 * nv2 * nv2))))
    for a0 in range(0, nv1, blk):
        a1 = min(nv1, a0 + blk)
        nb = a1 if anti else nv2
        v = b1[a0:a1].reshape(-1, naux) @ b2[:nb].reshape(-1, naux).T
        v = v.reshape(a1 - a0, nv1, nb, nv2).transpose(0, 2, 1, 3)
        v = cp.ascontiguousarray(v).reshape((a1 - a0) * nb, nv1 * nv2)
        out[:, a0:a1, :nb] = (xx @ v.T).reshape(nr, a1 - a0, nb)
        v = None
    if anti:
        upper = cp.triu(cp.ones((nv1, nv1), dtype=bool), 1)    # b > a
        out = cp.where(upper, -out.transpose(0, 2, 1), out)
    return out


def _ladder(ints, x, s1, s2, anti=False, opair=False):
    """sum_cd (a c|b d) x[..., c, d] for any leading shape. ``opair``: x
    (n, n, v1, v2) antisymmetric in its two leading indices; only i > j
    rows are contracted."""
    *lead, nv1, nv2 = x.shape
    if opair:
        n = lead[0]
        ii, jj = cp.tril_indices(n, -1)
        y = _ladder_rows(ints, x[ii, jj], s1, s2, anti)
        out = cp.zeros(x.shape, dtype=x.dtype)
        out[ii, jj] = y
        out[jj, ii] = -y
        return out
    y = _ladder_rows(ints, x.reshape(-1, nv1, nv2), s1, s2, anti)
    return y.reshape(x.shape)


def _ladder_batch(ints, items):
    """The ladders of many inputs [(x, s1, s2, anti, opair), ...]: one
    slab pass per (s1, s2, anti) group for all of them."""
    groups = {}
    for k, (x, s1, s2, anti, opair) in enumerate(items):
        groups.setdefault((s1, s2, anti), []).append(k)
    out = [None] * len(items)
    for (s1, s2, anti), ks in groups.items():
        rows, meta = [], []
        for k in ks:
            x, _, _, _, opair = items[k]
            nv1, nv2 = x.shape[-2:]
            if opair:
                ii, jj = cp.tril_indices(x.shape[0], -1)
                r = x[ii, jj]
            else:
                ii = jj = None
                r = x.reshape(-1, nv1, nv2)
            meta.append((k, len(r), ii, jj))
            rows.append(r)
        y = _ladder_rows(ints, cp.concatenate(rows), s1, s2, anti)
        rows = None
        p0 = 0
        for k, n, ii, jj in meta:
            x = items[k][0]
            if ii is not None:
                o = cp.zeros(x.shape, dtype=x.dtype)
                o[ii, jj] = y[p0:p0 + n]
                o[jj, ii] = -y[p0:p0 + n]
            else:
                o = y[p0:p0 + n].reshape(x.shape)
            out[k] = o
            p0 += n
        y = None
    return out


class _Eris:
    """What ``eom_uccsd`` and ``uintermediates`` read from ``eris``: item
    7's fitted blocks by PySCF's names (``_UEris``), the o v^3 blocks in
    occupied slices, and the four-virtual contractions as fitted ladders
    (no ``vvvv``, as PySCF's DF eris)."""

    vvvv = VVVV = vvVV = None

    def __init__(self, ueris):
        self._u = ueris
        self.ints = ueris.ints
        self.mol = ueris.ints.mol
        self.focka, self.fockb = ueris.focka, ueris.fockb
        self.mo_energy = ueris.mo_energy
        self.nocc = ueris.nocc

    def __getattr__(self, name):
        return getattr(self.__dict__['_u'], name)

    def _ovvv(self, s1, s2, *slices):
        no = self.nocc[s1]
        sl = slices[0] if slices else slice(None)
        p0, p1, _ = sl.indices(no)
        return self.ints.ovvv(s1, s2, p0, p1)

    def get_ovvv(self, *s):
        return self._ovvv(0, 0, *s)

    def get_ovVV(self, *s):
        return self._ovvv(0, 1, *s)

    def get_OVvv(self, *s):
        return self._ovvv(1, 0, *s)

    def get_OVVV(self, *s):
        return self._ovvv(1, 1, *s)

    # the spin-flip matvec's same-spin ladders: tau2baaa, tau2abbb are
    # antisymmetric in the virtual pair
    def _contract_vvvv_t2(self, mycc, t2, direct=False, out=None,
                          verbose=None):
        if mycc.pending is not None:
            return mycc.pending.pop(0)
        return _ladder(self.ints, t2, 0, 0, anti=True)

    def _contract_VVVV_t2(self, mycc, t2, direct=False, out=None,
                          verbose=None):
        if mycc.pending is not None:
            return mycc.pending.pop(0)
        return _ladder(self.ints, t2, 1, 1, anti=True)

    def _contract_vvVV_t2(self, mycc, t2, direct=False, out=None,
                          verbose=None):
        if mycc.pending is not None:
            return mycc.pending.pop(0)
        return _ladder(self.ints, t2, 0, 1)


def _add_vvvv_ea(mycc, r2, eris):
    """``eom_uccsd._add_vvvv_ea`` (its DF branch) with fitted ladders."""
    if mycc.pending is not None:
        aaa, aab, bab, bbb = [mycc.pending.pop(0) for _ in range(4)]
    else:
        r2aaa, r2aba, r2bab, r2bbb = r2
        ints = eris.ints
        aaa = _ladder(ints, r2aaa, 0, 0, anti=True)
        aab = _ladder(ints, r2aba.transpose(0, 2, 1), 0, 1)
        bab = _ladder(ints, r2bab, 0, 1)
        bbb = _ladder(ints, r2bbb, 1, 1, anti=True)
    return aaa, cp.ascontiguousarray(aab.transpose(0, 2, 1)), bab, bbb


class _CC:
    """What the transplanted code reads from ``eom._cc``. With ``pending``
    set (the ladders of one trial vector, computed for the whole Davidson
    batch beforehand, in the order the matvec asks for them) a ladder is
    popped instead of computed."""

    direct = False

    def __init__(self, mycc):
        self.base = mycc
        self.mol = mycc.mol
        self.stdout, self.verbose = mycc.stdout, mycc.verbose
        self.conv_tol, self.max_cycle = mycc.conv_tol, mycc.max_cycle
        self.nocc, self.nmo = mycc.nocc, mycc.nmo
        self.t1 = tuple(cp.asarray(x) for x in mycc.t1)
        self.t2 = tuple(cp.asarray(x) for x in mycc.t2)
        self.frozen = mycc.frozen
        self.mo_coeff = mycc.mo_coeff
        self._eris = _Eris(mycc.ao2mo())
        self.pending = None

    @property
    def max_memory(self):
        # PySCF sizes its o v^3 slices against host memory; size them
        # against ~8% of the free device memory instead
        from pyscf import lib
        return lib.current_memory()[0] + .08 * _du._avail() / 1e6

    def get_nocc(self):
        return self.nocc

    def get_nmo(self):
        return self.nmo

    def get_frozen_mask(self):
        return self.base.get_frozen_mask()

    def ao2mo(self, mo_coeff=None):
        return self._eris

    def _add_vvvv(self, t1, t2, eris, out=None, with_ovvv=False,
                  t2sym=None):
        # the spin-conserving EE matvec: tau2 = make_tau(r2, r1, t1, 2)
        assert t1 is None and not with_ovvv
        if self.pending is not None:
            return tuple(self.pending.pop(0) for _ in range(3))
        ints = eris.ints
        return (_ladder(ints, t2[0], 0, 0, anti=True, opair=True),
                _ladder(ints, t2[1], 0, 1),
                _ladder(ints, t2[2], 1, 1, anti=True, opair=True))

    def _add_vvVV(self, t1, t2ab, eris, out=None):
        assert t1 is None
        if self.pending is not None:
            return self.pending.pop(0)
        return _ladder(eris.ints, t2ab, 0, 1)


def _ladder_inputs(kind, eom, v, t1, left=False):
    """The ladder inputs one trial vector's matvec asks for, built as the
    transplanted matvec builds them, in its call order, as (x, s1, s2,
    anti, opair)."""
    nmo, nocc = eom.nmo, eom.nocc
    if kind == 'EE':
        r1, r2 = vector_to_amplitudes(v, nmo, nocc)
        aa, ab, bb = r2 if left else _du.make_tau(r2, r1, t1, 2)
        return [(aa, 0, 0, True, True), (ab, 0, 1, False, False),
                (bb, 1, 1, True, True)]
    if kind == 'EA':
        (r1a, r1b), (r2aaa, r2aba, r2bab, r2bbb) = \
            eom.vector_to_amplitudes(v, nmo, nocc)
        if left:
            # H.T applies the ladder before transposing the T1 wedge.
            aaa, aba, bab, bbb = .5 * r2aaa, r2aba, r2bab, .5 * r2bbb
        else:
            t1a, t1b = t1
            aaa = (r2aaa + cp.einsum('c,jd->jcd', r1a, t1a)
                   - cp.einsum('d,jc->jcd', r1a, t1a))
            aba = r2aba + cp.einsum('c,jd->jcd', r1b, t1a)
            bab = r2bab + cp.einsum('c,jd->jcd', r1a, t1b)
            bbb = (r2bbb + cp.einsum('c,jd->jcd', r1b, t1b)
                   - cp.einsum('d,jc->jcd', r1b, t1b))
        return [(aaa, 0, 0, True, False),
                (cp.ascontiguousarray(aba.transpose(0, 2, 1)), 0, 1, False,
                 False),
                (bab, 0, 1, False, False), (bbb, 1, 1, True, False)]
    if kind == 'EE-SF':
        (r1ab, r1ba), (r2baaa, r2aaba, r2abbb, r2bbab) = \
            eom.vector_to_amplitudes(v, nmo, nocc)
        if left:
            # The bare ladders of the dual act on the doubles alone.
            baaa, aaba, abbb, bbab = r2baaa, r2aaba, r2abbb, r2bbab
        else:
            t1a, t1b = t1
            baaa = cp.einsum('ia,jb->ijab', r1ba, t1a)
            baaa = baaa - baaa.transpose(0, 1, 3, 2) + r2baaa
            abbb = cp.einsum('ia,jb->ijab', r1ab, t1b)
            abbb = abbb - abbb.transpose(0, 1, 3, 2) + r2abbb
            aaba = cp.einsum('ia,jb->ijab', r1ab, t1a)
            aaba = aaba - aaba.transpose(1, 0, 2, 3) + r2aaba
            bbab = cp.einsum('ia,jb->ijab', r1ba, t1b)
            bbab = bbab - bbab.transpose(1, 0, 2, 3) + r2bbab
        return [(baaa * .5, 0, 0, True, False),
                (abbb * .5, 1, 1, True, False),
                (bbab * .5, 0, 1, False, True),
                (cp.ascontiguousarray(aaba.transpose(0, 1, 3, 2)) * .5, 0,
                 1, False, True)]
    return []


# ------------------------------------------------------------------ EOM
def _vvvv_diag(ints):
    """The four-virtual terms of PySCF's EE and EA diagonals from the
    fitted B: W_ab = (aa|bb) - (ab|ba) for each spin and W_aB = (aa|BB).
    PySCF adds them only from a stored ``eris.vvvv``, so its DF diagonals
    (and the transplanted ones) lack them. For a d^n metal the missing
    (dd|dd) is ~0.65 Eh: the [Fe(H2O)6]3+ spin-flip doubles that move two
    electrons into the beta d shell sat at 0.03 Eh on the diagonal against
    <e|H|e> = 0.68 Eh, and the Davidson stalled (residuals ~0.2 after 50
    iterations)."""
    w, dg = [], []
    for s in (0, 1):
        b = ints.B[s]['vv']
        nv, naux = b.shape[0], b.shape[2]
        i = cp.arange(nv)
        d = b[i, i]
        k = cp.empty((nv, nv))
        step = max(1, int(1e8 // (nv * naux)))
        for p0 in range(0, nv, step):
            x = b[p0:p0 + step]
            k[p0:p0 + step] = (x * x).sum(axis=2)
        dg.append(d)
        w.append(d @ d.T - k)
    return w[0], w[1], dg[0] @ dg[1].T


def _with_vvvv_diag(kind, eom, d):
    """``d`` (PySCF's diagonal; for EE the (spin-keep, spin-flip) pair)
    with ``_vvvv_diag`` added where PySCF adds it from ``eris.vvvv``."""
    if kind == 'IP':
        return d
    waa, wbb, wab = _vvvv_diag(eom._cc._eris.ints)
    na, nb = eom.nocc
    nva, nvb = waa.shape[0], wbb.shape[0]
    z = cp.zeros

    def bc(w, *lead):
        return cp.ascontiguousarray(cp.broadcast_to(w, lead + w.shape))
    if kind == 'EA':
        return d + _eu().amplitudes_to_vector_ea(
            (z(nva), z(nvb)), (bc(waa, na), bc(wab.T, na), bc(wab, nb),
                               bc(wbb, nb)))
    dee, dsf = d
    dee = dee + amplitudes_to_vector(
        (z((na, nva)), z((nb, nvb))),
        (bc(waa, na, na), bc(wab, na, nb), bc(wbb, nb, nb)))
    dsf = dsf + _eu().amplitudes_to_vector_eomsf(
        (z((na, nvb)), z((nb, nva))),
        (bc(waa, nb, na), bc(wab.T, na, na), bc(wbb, na, nb),
         bc(wab, nb, nb)))
    return dee, dsf


def _spin_lowered(eom):
    """S_- |0> in the spin-flip space (r1_ab[i, a] = <a_beta|i_alpha>,
    active orbitals), normalised, or None on a closed shell. On a high-spin
    reference it is the M_s - 1 component of the reference multiplet, a
    root near 0 that the diagonal guesses (PySCF's) miss when the SOMO
    flips sit high on the diagonal ([Fe(H2O)6]3+: 3.4e-4 Eh, below the
    0.24 Eh found from the diagonal)."""
    mycc = eom._base_cc
    na, nb = eom.nocc
    ma, mb = mycc.get_frozen_mask()
    ca = cp.asarray(mycc.mo_coeff[0][:, ma])
    cb = cp.asarray(mycc.mo_coeff[1][:, mb])
    s = cp.asarray(mycc.mol.intor_symmetric('int1e_ovlp'))
    r1ab = ca[:, :na].T @ s @ cb[:, nb:]
    nrm = float(cp.linalg.norm(r1ab))
    if nrm < 1e-3:
        return None
    nva, nvb = ca.shape[1] - na, cb.shape[1] - nb
    z = cp.zeros
    v = _eu().amplitudes_to_vector_eomsf(
        (r1ab, z((nb, nva))),
        (z((nb, na, nva, nva)), z((na, na, nvb, nva)), z((na, nb, nvb, nvb)),
         z((nb, nb, nva, nvb))))
    return v / cp.linalg.norm(v)


def _sigma_batch(eom, imds, V, left=False):
    """Sigma vectors of the rows of V (device): the ladders of a batch of
    trial vectors in one slab pass per spin case (the slab build, v^4
    naux, is paid once per batch), then the transplanted matvec of each
    vector with its ladders popped from ``eom._cc.pending``. Returns
    (number of vectors, sigma rows)."""
    cc = eom._cc
    ints = cc._eris.ints
    kind = eom._kind

    def run(vs, items, counts):
        t = _tic()
        lad = _ladder_batch(ints, items) if items else []
        items[:] = []
        tl = _tic()
        out, q = [], 0
        try:
            for v, n in zip(vs, counts):
                cc.pending = lad[q:q + n] if n else None
                q += n
                out.append(eom._matvec(v, imds, left=left))
                assert not cc.pending, 'ladder inputs out of step'
        finally:
            cc.pending = None
        tm = _tic()
        STATS['ladder_s'] = STATS.get('ladder_s', 0.) + tl - t
        STATS['sigma_rest_s'] = STATS.get('sigma_rest_s', 0.) + tm - tl
        return out

    budget = .15 * _du._avail()
    out, vs, items, counts, nbytes = [], [], [], [], 0
    for v in V:
        it = _ladder_inputs(kind, eom, v, cc.t1, left=left)
        vs.append(v)
        items += it
        counts.append(len(it))
        nbytes += sum(2 * x[0].nbytes for x in it)
        if nbytes > budget:
            out += run(vs, items, counts)
            vs, counts, nbytes = [], [], 0
    if vs:
        out += run(vs, items, counts)
    return len(V), cp.stack(out)


def _complete_ties(x0, diag, nwant, tol=1e-6):
    """PySCF's diagonal guesses (unit vectors at the nwant lowest diagonal
    elements) with the degenerate group at the cut completed: a cut group
    starts the Davidson in a space that is not symmetry-complete, and the
    missing component of a degenerate state can then stay out of it
    ([Fe(H2O)6]3+ spin flip: the seventh guess cut a threefold group of
    the diagonal). Adds at most nwant vectors."""
    if len(diag) <= nwant:
        return x0
    # The initial sort can order tied entries differently from a host
    # argsort. Use the actual guesses and examine *both* sides of the cut.
    have = cp.argmax(x0, axis=1)
    cut = diag[have].max()
    tied = abs(diag - cut) < tol
    tied[have] = False
    extra = cp.flatnonzero(tied)[:nwant]
    if not len(extra):
        return x0
    add = cp.zeros((len(extra), x0.shape[1]), dtype=x0.dtype)
    add[cp.arange(len(extra)), extra] = 1
    return cp.vstack([x0, add])


def _check_eris(mycc, eris):
    if eris is not None and eris is not mycc._eris:
        raise NotImplementedError('DF-UEOM requires the reference DFUCCSD integrals')


def _check_nroots(nroots):
    if not isinstance(nroots, (int, numpy.integer)) or nroots < 1:
        raise ValueError('nroots must be a positive integer')


def _ee_left_imds(eom):
    from electrolites import dfuccsd_grad
    cc = eom._cc
    return dfuccsd_grad.make_intermediates(cc.base, cc.t1, cc.t2, cc._eris)


def _action_data(eom, imds, diag, left):
    """Use the same preconditioner on both sides of the eigenproblem."""
    if left and eom._kind == 'EE':
        # Drop a temporary right-hand W_vovv before allocating W_vvvo.
        if diag is None:
            diag = eom.get_diag(imds)
        return _ee_left_imds(eom), diag
    if imds is None:
        imds = eom.make_imds()
    if diag is None:
        diag = eom._diag(imds)
    return imds, diag


def _kernel(eom, kind, nroots, koopmans, guess, imds, diag=None, left=False):
    """PySCF's ``eom_rccsd.kernel`` with the device Davidson."""
    log = logger.new_logger(eom)
    t0 = log.init_timer()
    _check_nroots(nroots)
    if (eom.max_cycle < 1 or eom.max_space < 1 or eom.conv_tol <= 0
            or not numpy.isfinite(eom.conv_tol)):
        raise ValueError('positive max_cycle, max_space and conv_tol required')
    residual_tol = eom.conv_tol ** .5
    if eom.conv_tol_residual is not None:
        if eom.conv_tol_residual <= 0 or not numpy.isfinite(eom.conv_tol_residual):
            raise ValueError('conv_tol_residual must be finite and positive')
        residual_tol = min(residual_tol, eom.conv_tol_residual)
    imds, diag = _action_data(eom, imds, diag, left)
    t0 = log.timer('EOM-%s-CCSD intermediates' % kind, *t0)
    diag = cp.asarray(diag)
    size = eom.vector_size()
    if not size or diag.shape != (size,) or cp.iscomplexobj(diag):
        raise ValueError('expected a nonempty sector and a matching real diagonal')
    nroots = min(nroots, size)
    if guess is not None:
        x0 = cp.stack([cp.asarray(g) for g in guess])
        if x0.shape != (nroots, size) or cp.iscomplexobj(x0):
            raise ValueError(f'expected {nroots} real guesses of length {size}')
        x0 = x0.astype(cp.float64, copy=False)
        norms = cp.linalg.norm(x0, axis=1)
        if not bool(cp.all(cp.isfinite(norms) & (norms > 0))):
            raise ValueError('each guess must be finite and nonzero')
        x0 = x0 / norms[:, None]
        if numpy.linalg.matrix_rank(cp.asnumpy(x0 @ x0.T)) < nroots:
            raise ValueError('linearly dependent EOM guesses')
    else:
        # spare guess vectors, as eom_gpu: a root PySCF's nroots-vector
        # start can miss (a near-degenerate pair) is kept in the space
        nwant = nroots if koopmans else min(size, nroots + max(3, nroots // 2))
        x0 = cp.stack(eom.get_init_guess(nwant, koopmans, diag))
        if len(x0) < nroots:
            raise ValueError('too few singles for the requested Koopmans roots')
        if not koopmans:
            x0 = _complete_ties(x0, diag, nwant)
        if kind == 'EE-SF' and not koopmans:
            g = _spin_lowered(eom)
            if g is not None:
                x0 = cp.vstack([g[None], x0])
    nmv = [0]
    STATS['ladder_s'] = STATS['sigma_rest_s'] = 0.

    def matvec(V):
        n, out = _sigma_batch(eom, imds, V, left=left)
        nmv[0] += n
        return out

    conv, e, X = _davidson_nosym(matvec, x0, diag, nroots, eom.conv_tol,
                                 residual_tol, eom.max_cycle,
                                 eom.max_space + len(x0), log,
                                 target=guess is not None or koopmans)
    t0 = log.timer('EOM-%s-CCSD Davidson (%d sigma vectors)'
                   % (kind, nmv[0]), *t0)
    STATS['sigma_vectors_' + kind + ('_left' if left else '')] = nmv[0]
    log.info('EOM-%s-CCSD sigma: ladders %.1f s, rest %.1f s', kind,
             STATS['ladder_s'], STATS['sigma_rest_s'])
    eom.converged = bool(conv[0]) if nroots == 1 else conv
    eom.e = numpy.asarray(e)
    eom.v = list(cp.asnumpy(X))
    for n, (en, c) in enumerate(zip(eom.e, conv)):
        log.info('EOM-%s-CCSD root %d E = %.16g  conv = %s', kind, n, en, c)
    if nroots == 1:
        return eom.e[0], eom.v[0]
    return eom.e, eom.v


def _gpu_class(name, kind, matvec, diag, imds_maker, diag_index=None):
    base = getattr(_eu(), name)

    class GPU(base):
        __doc__ = ('PySCF %s (UHF) on the device for DFUCCSD.' % name)

        _kind = kind
        conv_tol_residual = None

        def __init__(self, mycc):
            if mycc.t1 is None or mycc.t2 is None:
                raise ValueError('run DFUCCSD before EOM-CCSD')
            if kind == 'EE-SF' and any(min(t.shape) < 1 for t in mycc.t1):
                raise ValueError('spin-flip EOM needs active occupied and virtual '
                                 'orbitals of each spin')
            base.__init__(self, _CC(mycc))
            self._base_cc = mycc

        def make_imds(self, eris=None):
            _check_eris(self._base_cc, eris)
            imds = _eu()._IMDS(self._cc, self._cc._eris)
            getattr(imds, imds_maker)()
            return imds

        def _diag(self, imds):
            d = _with_vvvv_diag(kind if diag_index is None else 'EE', self,
                                getattr(_eu(), diag)(self, imds))
            return d if diag_index is None else d[diag_index]

        def get_diag(self, imds=None):
            if imds is None:
                imds = self.make_imds()
            return self._diag(imds)

        def _matvec(self, v, imds, left=False):
            if left:
                if kind == 'IP':
                    return _ueom_left.ip(self, v, imds, _einsum)
                if kind == 'EA':
                    return _ueom_left.ea(self, v, imds, _einsum,
                                         _add_vvvv_ea, _du.make_tau)
                if kind == 'EE':
                    from electrolites import dfuccsd_grad
                    cc = self._cc
                    l1, l2 = self.vector_to_amplitudes(v)
                    ladders = cc._add_vvvv(None, l2, cc._eris)
                    y1, y2 = dfuccsd_grad.update_lambda(
                        cc.base, cc.t1, cc.t2, l1, l2, cc._eris, imds,
                        linear=True, ladders=ladders)
                    return amplitudes_to_vector(y1, y2)
                return _ueom_sf_left.sf(self, v, imds, _einsum,
                                        _du.make_tau, _du._oblk)
            return getattr(_eu(), matvec)(self, v, imds)

        def matvec(self, vector, imds=None, diag=None):
            if imds is None:
                imds = self.make_imds()
            return cp.asnumpy(self._matvec(cp.asarray(vector), imds))

        def gen_matvec(self, imds=None, diag=None, left=False, **kwargs):
            imds, diag = _action_data(self, imds, diag, left)

            def mv(xs):
                return [cp.asnumpy(self._matvec(cp.asarray(x), imds, left=left))
                        for x in xs]
            return mv, cp.asnumpy(diag)

        @_on_pool
        def _run(self, nroots, koopmans, guess, imds, diag=None, left=False):
            return _kernel(self, kind, nroots, koopmans, guess, imds, diag, left)

        def l_matvec(self, vector, imds=None, diag=None):
            """Apply the packed transpose. For repeated EE calls use gen_matvec."""
            if kind == 'EE':
                imds = _ee_left_imds(self)
            elif imds is None:
                imds = self.make_imds()
            return cp.asnumpy(self._matvec(cp.asarray(vector), imds, left=True))

    if kind in ('IP', 'EA'):
        def kernel(self, nroots=1, left=False, koopmans=False, guess=None,
                   partition=None, eris=None, imds=None):
            if partition is not None:
                raise NotImplementedError('DF-UEOM-CCSD: partition=None')
            _check_eris(self._base_cc, eris)
            return self._run(nroots, koopmans, guess, imds, left=left)
    else:
        def kernel(self, nroots=1, koopmans=False, guess=None, eris=None,
                   imds=None, diag=None, *, left=False):
            _check_eris(self._base_cc, eris)
            return self._run(nroots, koopmans, guess, imds, diag, left=left)
    GPU.kernel = kernel
    setattr(GPU, {'IP': 'ipccsd', 'EA': 'eaccsd', 'EE': 'eomee_ccsd',
                  'EE-SF': 'eomsf_ccsd'}[kind], kernel)

    GPU.__name__ = GPU.__qualname__ = name
    if name == 'EOMEESpinKeep':
        GPU.amplitudes_to_vector = staticmethod(amplitudes_to_vector)

        def unpack(self, v, nmo=None, nocc=None):
            return vector_to_amplitudes(cp.asarray(v), nmo or self.nmo,
                                        nocc or self.nocc)
        GPU.vector_to_amplitudes = unpack
    return GPU


_CLASSES = {}


def _cls(name):
    if name not in _CLASSES:
        spec = {'EOMIP': ('IP', 'ipccsd_matvec', 'ipccsd_diag', 'make_ip',
                          None),
                'EOMEA': ('EA', 'eaccsd_matvec', 'eaccsd_diag', 'make_ea',
                          None),
                'EOMEESpinKeep': ('EE', 'eomee_ccsd_matvec', 'eeccsd_diag',
                                  'make_ee', 0),
                'EOMEESpinFlip': ('EE-SF', 'eomsf_ccsd_matvec',
                                  'eeccsd_diag', 'make_ee', 1)}[name]
        _CLASSES[name] = _gpu_class(name, *spec)
    return _CLASSES[name]


def EOMIP(mycc):
    return _cls('EOMIP')(mycc)


def EOMEA(mycc):
    return _cls('EOMEA')(mycc)


def EOMEESpinKeep(mycc):
    return _cls('EOMEESpinKeep')(mycc)


def EOMEESpinFlip(mycc):
    return _cls('EOMEESpinFlip')(mycc)


class EOMEE:
    """Lowest EOM-EE-CCSD roots of the two spin blocks, sharing the
    intermediates. The approximate diagonal is not a bound on the roots."""

    def __init__(self, mycc):
        self._cc = mycc
        self.verbose, self.stdout = mycc.verbose, mycc.stdout
        self.conv_tol, self.max_cycle = mycc.conv_tol, mycc.max_cycle
        self.max_space = 20
        self.e = self.v = self.converged = None

    def make_imds(self, eris=None):
        return EOMEESpinKeep(self._cc).make_imds(eris)

    @_on_pool
    def kernel(self, nroots=1, koopmans=False, guess=None, eris=None,
               imds=None):
        _check_nroots(nroots)
        _check_eris(self._cc, eris)
        if guess is not None:
            raise NotImplementedError('DF-UEOM eeccsd: guess (use '
                                      'eomee_ccsd or eomsf_ccsd)')
        keep = EOMEESpinKeep(self._cc)
        flip = EOMEESpinFlip(self._cc)
        for obj in (keep, flip):
            obj.verbose, obj.conv_tol = self.verbose, self.conv_tol
            obj.max_cycle, obj.max_space = self.max_cycle, self.max_space
        if imds is None:
            log = logger.new_logger(keep)
            t0 = log.init_timer()
            imds = keep.make_imds()
            log.timer('EOM-EE-CCSD intermediates', *t0)
        dee, dsf = _with_vvvv_diag('EE', keep,
                                   _eu().eeccsd_diag(keep, imds))
        nroots = min(nroots, keep.vector_size() + flip.vector_size())
        es, vs, cs, sectors = [], [], [], []
        for obj, d in ((keep, dee), (flip, dsf)):
            n = min(nroots, obj.vector_size())
            if n == 0:
                continue
            e, v = obj._run(n, koopmans, None, imds, d)
            es += list(numpy.atleast_1d(e))
            vs += [v] if n == 1 else list(v)
            cs += list(numpy.atleast_1d(obj.converged))
            sectors += [obj._kind] * n
        order = numpy.argsort(es, kind='stable')[:nroots]
        self.sectors = [sectors[i] for i in order]
        self.block_converged = (keep.converged, flip.converged)
        self.e = numpy.asarray(es)[order]
        self.v = [vs[i] for i in order]
        self.converged = [bool(cs[i]) for i in order]
        if nroots == 1:
            self.converged = self.converged[0]
            return self.e[0], self.v[0]
        return self.e, self.v

    eeccsd = kernel


def eeccsd(mycc, nroots=1, koopmans=False, guess=None):
    """The lowest ``nroots`` EOM-EE-CCSD roots over both blocks."""
    return EOMEE(mycc).kernel(nroots, koopmans, guess)
