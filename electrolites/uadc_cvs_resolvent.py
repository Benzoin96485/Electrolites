"""Spin-conserving neutral UADC(2) XAS and RIXS over the complete CVS space.

See docs/M3_UADC_CVS_RESOLVENT.md for the spin-resolved amplitude,
damping convention, and independent doublet and closed-shell controls.
"""
from dataclasses import dataclass
from math import comb
from numbers import Integral

import numpy as np
from pyscf import scf
from pyscf.adc import radc, uadc_ao2mo, uadc_ee
from pyscf.data.nist import HARTREE2EV

from . import _adc_core_valence as cv
from . import _adc_esa as isr
from . import _uadc_response as spin
from . import adc_cvs_resolvent as common
from . import adc_ee, adc_ops, adc_rixs, radc_count, radc_triplet, uadc_count
from ._population import array_module

__all__ = ['run', 'analyze', 'Response']


@dataclass
class Response(common.Response):
    """Coherent UHF result and the four ordered dipole-spin components.

    spin_tensor[i, f, p, q, rho, lam] has outgoing spin p, incoming
    spin q, outgoing Cartesian index rho and incoming index lam.
    Sum the two spin axes before squaring. All outputs are host arrays.
    """
    spin_tensor: np.ndarray

    def spin_xas(self, polarization=None):
        """Real oscillator-density contributions [incident, outgoing, incoming].

        The two off-diagonal terms describe interference. Summing the
        four terms gives xas(polarization) in inverse eV.
        """
        return self._xas(self.spin_tensor[:, 0], polarization)


@dataclass(frozen=True)
class _Plan:
    incident: np.ndarray
    gamma_ev: float
    both: bool
    point: np.ndarray
    block_size: int
    max_memory: float
    occ: tuple
    vir: tuple
    sizes: tuple

    @property
    def singles(self):
        return sum(self.sizes[:2])

    def workspace(self, nfinal):
        n = sum(i*a for i, a in zip(self.occ, self.vir))
        v, ns, m = max(self.vir), self.singles, 6*nfinal
        tile = min(self.block_size, v)*v
        mb = 8.e-6*((12+2*m)*n*n + 4*v**3 + tile*(8*(ns+m)+12)
                     + 4*len(self.incident)*(ns+m)*(ns+6))
        if mb > self.max_memory:
            raise MemoryError(f'UADC resolvent workspace {mb:.1f} MB exceeds max_memory')
        return mb


def _uhf(mf):
    if not isinstance(mf, scf.uhf.UHF) or mf.istype('KohnShamDFT'):
        raise TypeError('require a canonical molecular UHF reference')
    if not mf.converged:
        raise RuntimeError('converge the UHF reference first')


def _cores(nelec, frozen, ncvs, core_orbitals, both):
    if core_orbitals is None:
        selections = (None, None)
    elif (ncvs is not None or not isinstance(core_orbitals, (list, tuple, np.ndarray))
          or (isinstance(core_orbitals, np.ndarray) and not core_orbitals.ndim)
          or len(core_orbitals) != 2):
        raise ValueError('provide alpha and beta occupied core index lists')
    else:
        selections = core_orbitals
    core = tuple(radc_triplet._core(n, (spec,), ncvs, selected, False, both)
                 for n, spec, selected in zip(nelec, frozen, selections, strict=True))
    if not all(core):
        raise ValueError('select core_orbitals for both spins or ncvs')
    return core


def _plan(mf, frozen, core, incident_ev, gamma_ev, both, origin, block_size, max_memory):
    opts = common._settings(mf, incident_ev, gamma_ev, both, origin, block_size, max_memory)
    occ, vir = [], []
    for n, e, excluded, selected in zip(mf.nelec, mf.mo_energy, frozen, core, strict=True):
        common._partition(e, excluded, selected)
        occ.append(n-sum(i < n for i in excluded))
        vir.append(len(e)-len(excluded)-occ[-1])
    # Distinct like-spin pairs and all unlike-spin pairs in the physical metric.
    h, k = map(len, core)
    i, j = occ[0]-h, occ[1]-k
    a, b = vir
    sizes = (h*a, k*b, (h*i+both*comb(h, 2))*comb(a, 2),
             (h*j+k*i+both*h*k)*a*b, (k*j+both*comb(k, 2))*comb(b, 2))
    return _Plan(*opts, tuple(occ), tuple(vir), tuple(map(int, sizes)))


def _amplitudes(es, eris, holes, xp):
    """Core-frozen MP1 doubles and MP2 singles for each spin."""
    e = es.mo_energy_a, es.mo_energy_b
    exclude = tuple(np.flatnonzero(h) for h in holes)
    t, g, _ = spin.amplitudes(eris, e, es._nocc, exclude, xp)
    es.e_corr = spin.correlation(t, g, xp)
    singles = []
    for p, no in enumerate(es._nocc):
        gap = e[p][:no, None]-e[p][None, no:]
        s = xp.zeros_like(gap)
        for q in (0, 1):
            # The like-spin block is already antisymmetric in both pairs.
            ovoo = xp.asarray(uadc_count._ovoo(eris, q, p)[:])
            s -= xp.einsum('lcki,klac->ia', ovoo, t[p, q])
            for j in np.flatnonzero(~holes[q]):
                ovvv = uadc_count._ovvv(es, eris, q, p, int(j), xp)
                s += xp.einsum('dac,icd->ia', ovvv, t[p, q][:, j])
        s[exclude[p]] = 0.
        singles.append(s/gap)
    es.t1 = (tuple(singles), None)
    es.t2 = (tuple(t[pair] for pair in spin._PAIRS), None)


def _system(mf, frozen, core, plan, gpu, auxbasis, valence):
    if gpu:
        import cupy as xp
        from . import _adc_df, uadc_gpu
        es = uadc_gpu.UADC(mf, frozen=frozen)
    else:
        xp = np
        es = adc_ee._UADC(mf, frozen=frozen)
    es.max_memory = min(mf.max_memory, plan.max_memory)
    es.method_type = 'ee'
    es.approx_trans_moments = True
    if valence is not None:
        es.with_df = valence.with_df
    elif auxbasis is not None:
        es.density_fit(auxbasis=auxbasis)
    if gpu:
        _adc_df.check_fit(es)
        es.nocc_a, es.nocc_b = es._nocc
        es.nvir_a, es.nvir_b = es._nvir
        es.nmo_a, es.nmo_b = es._nmo
        es.f_ov = None
        es.mo_energy_a = xp.asarray(es.mo_energy_a)
        es.mo_energy_b = xp.asarray(es.mo_energy_b)
        es.mo_coeff = tuple(map(xp.asarray, es.mo_coeff))
        eris = uadc_gpu._eris(es)
        module = uadc_gpu._equations()[1]['ee']
    else:
        eris = cv._integrals(es, uadc_ao2mo, False)
        module = uadc_ee
    holes = tuple(np.isin(np.flatnonzero(mask)[:n], ids)
                  for mask, n, ids in zip(es.get_frozen_mask(), es._nocc, core, strict=True))
    _amplitudes(es, eris, holes, xp)
    return es, eris, holes, module.get_imds(es, eris)


def _insert(valence, state, es, both, xp):
    """Retain PySCF's packed same-spin triangles in the common space."""
    i, j = es._nocc
    a, b = es._nvir
    n = i*a+j*b+comb(i, 2)*comb(a, 2)+i*j*a*b+comb(j, 2)*comb(b, 2)
    empty = xp.empty((0, n))
    if valence is None:
        return empty
    v, channels = state
    phases = cv._basis(v.es, es, channels)
    cv._check_amplitudes(v.es, es, channels, phases, xp)
    adc_ops._density(valence, v.es, xp, False, v.selected)
    rows = v.es.U[:, v.selected].T
    return cv._rows(rows, empty, channels, phases, both, xp)


@dataclass
class _Dipoles:
    singles: object
    r: tuple
    x: tuple
    d: dict
    slot: tuple
    occupied_density: tuple

    def doubles(self, s, u, i, j, a, b):
        """Coefficients in the same physical row order as uadc_count._neutral_rows."""
        if self.slot[s][i] < 0:
            # Joint interchange has positive sign, also in the mixed-spin block.
            s, u, i, j, a, b = u, s, j, i, b, a
        if self.slot[u][j] >= 0:
            return None  # Both holes are selected. Only the self-energy survives.
        xp = array_module(self.singles)
        n = self.x[s].shape[1]
        r = self.r[s][:, self.slot[s][i]]
        occ, vir = r[:, :n], r[:, n:]
        x = self.x[u][:, j]
        t = self.d[s, u][:, :, j]
        y = -xp.einsum('rk,lkz->zlr', occ, t[:, :, a, b])
        y += vir[:, a].T[:, None, :]*x[:, b].T[:, :, None]
        if s == u:
            # The two virtual orientations combine in the direct singles term.
            # In the doubles term antisymmetry cancels the ISR factor 1/2.
            y -= vir[:, b].T[:, None, :]*x[:, a].T[:, :, None]
        result = xp.zeros((len(a), len(x), 2, 3))
        result[:, :, s] = y
        return result.reshape(len(a), -1)


def _dipoles(es, xp, vectors, holes, point):
    coeff, t1, t2 = isr._reference(es, xp, False, vectors)
    metric = isr._doubles(t2, t2)
    shapes = tuple(x.shape for x in t1)
    with es.mol.with_common_orig(point):
        ao = xp.asarray(es.mol.intor_symmetric('int1e_r', comp=3))
    r, slot, x, d, f = [], [], [], {}, []
    for p, (c, selected) in enumerate(zip(coeff, holes)):
        ids = np.flatnonzero(selected)
        pos = np.full(len(selected), -1, dtype=int)
        pos[ids] = np.arange(len(ids))
        slot.append(pos)
        r.append(c[:, xp.asarray(ids)].T @ ao @ c)
        n = len(selected)
        ro, rv = r[p][:, :, :n], r[p][:, :, n:]
        f.append([rv-.5*(rv @ metric[p][1].T)-ro @ t1[p]])
        x.append([xp.zeros_like(t1[p])])
        for q in (0, 1):
            d[p, q] = [isr._block(t2, p, q)]
    for row in vectors:
        u, z = isr._unpack(row, shapes, False, xp)
        left = isr._root(u, z, t2, metric, xp)
        for p in (0, 1):
            n = len(holes[p])
            ro, rv = r[p][:, :, :n], r[p][:, :, n:]
            occ = u[p]+.5*(left.gram[p]+u[p] @ metric[p][1])
            vir = left.cross[p][1]+u[p].T @ t1[p]
            f[p].append(-ro @ occ-rv @ vir.T)
            x[p].append(u[p])
            for q in (0, 1):
                d[p, q].append(isr._block(z, p, q))
    nf = len(vectors)+1
    terms = []
    for p in (0, 1):
        block = xp.stack(f[p]).reshape(nf, 3, -1).transpose(2, 0, 1)
        rows = xp.zeros((len(block), nf, 2, 3))
        rows[:, :, p] = block
        terms.append(rows.reshape(len(block), -1))
    return _Dipoles(xp.concatenate(terms), tuple(r), tuple(map(xp.stack, x)),
                    {k: xp.stack(values) for k, values in d.items()}, tuple(slot),
                    tuple(block[0] for block in metric))


def _tiles(args, dipoles):
    for c, gaps, labels in uadc_count._neutral_rows(*args):
        d = dipoles.doubles(*labels)
        yield c, c, gaps, d, d


def _solve(mf, frozen, core, plan, gpu, auxbasis=None, valence=None, state=None):
    final, energies, groups = np.array([-1]), np.zeros(1), ((-1,),)
    if state is not None:
        v = state[0]
        final = np.r_[final, v.selected]
        energies = np.r_[energies, adc_rixs._energies(v)]
        groups += v.groups
    mb = plan.workspace(len(final))
    es, eris, holes, imds = _system(mf, frozen, core, plan, gpu, auxbasis, valence)
    xp = array_module(imds[0])
    vectors = _insert(valence, state, es, plan.both, xp)
    dipoles = _dipoles(es, xp, vectors, holes, plan.point)
    a = uadc_count._singles(imds, es._nvir, holes, False, xp)
    eps = es.mo_energy_a, es.mo_energy_b
    occ = tuple(e[:n] for e, n in zip(eps, es._nocc))
    vir = tuple(e[n:] for e, n in zip(eps, es._nocc))
    args = (es, eris, occ, vir, holes, plan.both, False, plan.block_size, xp)
    cuts = np.array([energies.max()+1.e-8])
    if radc_count._sweep(a, uadc_count._neutral(*args), cuts, 1.e-10)['count'][0]:
        raise ValueError('all CVS energies must exceed the selected final energies by >1e-8 Eh')
    shifts = (plan.incident+.5j*plan.gamma_ev)/HARTREE2EV
    data, residual = common._schur(a, dipoles.singles, _tiles(args, dipoles), shifts, 6)
    spin_tensor = data.reshape(len(shifts), len(final), 2, 3, 2, 3).swapaxes(3, 4)
    tensor = spin_tensor.sum(axis=(2, 3))
    info = dict(method='CVS-EE-UADC(2)', core_orbitals=core, frozen=frozen, origin=plan.point,
                dimension=sum(plan.sizes), singles=plan.singles, block_sizes=plan.sizes,
                include_double_core=plan.both, workspace_mb=mb, fitted=es.with_df is not None)
    return Response(plan.incident, plan.gamma_ev, tensor, energies*HARTREE2EV, final, groups,
                    residual, 'gpu' if gpu else 'cpu', info, spin_tensor)


def analyze(valence, core_orbitals, incident_ev, *, gamma_ev, valence_indices=None,
            include_double_core=False, origin='mass', degeneracy_tol=1.e-8,
            block_size=16, max_memory=None):
    """Propagate through all spin-conserving CVS states into selected UADC finals.

    The real canonical UHF valence calculation must freeze both lists
    of selected holes. The ADC fit and host or CUDA backend are inherited.
    """
    if isinstance(valence, radc.RADC) or not hasattr(valence, '_scf'):
        raise TypeError('require a spin-conserving UHF valence calculation')
    mf = valence._scf
    _uhf(mf)
    v = adc_ops._states(valence, valence_indices, True, degeneracy_tol)
    if ('CVS' in v.method or hasattr(v.es, 'triplet_dimension')
            or getattr(v.es, 'f_ov', None) is not None):
        raise ValueError('use canonical spin-conserving valence EE-UADC(2) states')
    channels = cv._channels(valence, core_orbitals, False)
    frozen = tuple(ch.frozen for ch in channels)
    core = tuple(ch.indices for ch in channels)
    adc_ee._reference(mf, True, frozen, False)
    plan = _plan(mf, frozen, core, incident_ev, gamma_ev, include_double_core,
                 origin, block_size, max_memory)
    return _solve(mf, frozen, core, plan, v.xp is not np, valence=valence, state=(v, channels))


def run(mf, incident_ev, *, gamma_ev, core_orbitals=None, ncvs=None, frozen=None,
        nvalence=0, include_double_core=False, gpu=False, auxbasis=None,
        origin='mass', block_size=16, max_memory=None):
    """Full CVS spin-conserving XAS and elastic or inelastic resonant RIXS.

    Use zero-based (alpha, beta) core lists or a common prefix count ncvs.
    nvalence=0 needs no ADC eigenvectors. Supply a common scalar core
    FWHM in eV. Valence and intermediate spins conserve M_S throughout.
    """
    if not all(isinstance(x, (bool, np.bool_)) for x in (gpu, include_double_core)):
        raise TypeError('gpu and include_double_core must be boolean')
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    _uhf(mf)
    if isinstance(nvalence, bool) or not isinstance(nvalence, Integral) or nvalence < 0:
        raise ValueError('nvalence must be a nonnegative integer')
    if auxbasis is not None and (not isinstance(auxbasis, (str, list, tuple, dict)) or not auxbasis):
        raise ValueError('use a nonempty ADC auxiliary basis specification')
    frozen, _ = adc_ee._reference(mf, True, frozen, False)
    core = _cores(mf.nelec, frozen, ncvs, core_orbitals, include_double_core)
    plan = _plan(mf, frozen, core, incident_ev, gamma_ev, include_double_core,
                 origin, block_size, max_memory)
    if not nvalence:
        return _solve(mf, frozen, core, plan, gpu, auxbasis=auxbasis)
    plan.workspace(1+nvalence)
    exclude = tuple(tuple(sorted(a+b)) for a, b in zip(frozen, core))
    v = adc_ee.solve(mf, nvalence, frozen=exclude, gpu=gpu, auxbasis=auxbasis)
    selection = adc_ops._states(v, None, True, 1.e-8)
    channels = cv._channels(v, core, False)
    return _solve(mf, frozen, core, plan, gpu, valence=v, state=(selection, channels))
