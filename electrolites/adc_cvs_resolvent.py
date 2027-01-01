"""Resonant neutral ADC(2) XAS and RIXS with a full projected CVS propagator.

See docs/M3_ADC_CVS_RESOLVENT.md for the complex Schur complement, spin
metric, frequency and linewidth conventions, and validation.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf import lib, scf
from pyscf.adc import radc, radc_ao2mo, radc_ee
from pyscf.data.nist import HARTREE2EV

from . import _adc_core_valence as cv
from . import _adc_esa as isr
from . import adc_ee, adc_ops, adc_rixs, ops, radc_count, radc_triplet, rocis_rixs
from ._population import array_module, host

__all__ = ['run', 'analyze', 'Response']


def _amplitudes(adc, eris, holes, xp):
    """Core-frozen MP1 doubles and MP2 singles. No four-virtual ladder."""
    no = adc._nocc
    e = xp.asarray(adc.mo_energy)
    gap = e[:no, None]-e[no:]
    g = xp.asarray(eris.ovvo[:]).transpose(0, 3, 1, 2)
    t = g/(gap[:, None, :, None]+gap[None, :, None, :])
    selected = xp.asarray(holes)
    t[selected] = 0.
    t[:, selected] = 0.
    pair = 2*t-t.swapaxes(0, 1)
    corr = float(xp.sum(pair*g))
    s = -xp.einsum('lcki,klac->ia', xp.asarray(eris.ovoo[:]), pair)
    for k in np.flatnonzero(~holes):
        vk = radc_count._ovvv(adc, eris, int(k), xp)
        s += xp.einsum('dac,icd->ia', vk, pair[:, k])
    s[selected] = 0.
    adc.t1, adc.t2, adc.e_corr = (s/gap, None), (t, None), corr


@dataclass
class _Dipoles:
    """Physical dipoles for the ground then valence bras, three columns per bra."""
    singles: object
    r: object
    x: object
    d: object
    occupied_density: object

    def doubles(self, i, j):
        # i is the selected-hole ordinal and j is the partner occupied MO.
        # Use the (ij,ab) orientation. The spin metric supplies 2-P_ab.
        xp = array_module(self.r)
        no = self.x.shape[1]
        a = self.r[:, i]
        v = -xp.einsum('xk,lkab->lxab', a[:, :no], self.d[:, :, j])
        v += xp.einsum('xa,lb->lxab', a[:, no:], self.x[:, j])
        return np.sqrt(2.)*v.reshape(-1, *v.shape[-2:]).transpose(1, 2, 0)


def _dipoles(es, xp, vectors, holes, point):
    """Adjoint of the selected-hole contractions in adc_rixs._dipoles."""
    coeff, s, t = isr._reference(es, xp, True, vectors)
    metric = isr._doubles(t, t)
    m = metric[0][1]
    no, nv = s[0].shape
    c = coeff[0]
    with es.mol.with_common_orig(point):
        r = xp.asarray(es.mol.intor_symmetric('int1e_r', comp=3))
    r = c[:, xp.asarray(np.flatnonzero(holes))].T @ r @ c
    ro, rv = r[:, :, :no], r[:, :, no:]
    singles = [rv-.5*(rv @ m.T)-ro @ s[0]]
    x = [xp.zeros_like(s[0])]
    d = [t[1]]
    for row in vectors:
        u, z = isr._unpack(xp.asarray(row), ((no, nv),), True, xp)
        left = isr._root(u, z, t, metric, xp)
        occ = u[0]+.5*(left.gram[0]+u[0] @ m)
        vir = left.cross[0][1]+u[0].T @ s[0]
        singles.append(-ro @ occ-rv @ vir.T)
        x.append(u[0])
        d.append(z[1])
    f = np.sqrt(2.)*xp.concatenate(singles).reshape(3*len(singles), -1).T
    return _Dipoles(f, r, xp.stack(x), xp.stack(d), metric[0][0])


def _couplings(es, eris, holes, partners, size, xp):
    """Stream singles-to-doubles rows in one occupied-pair orientation."""
    no, nv = es._nocc, es._nvir
    selected = np.flatnonzero(holes)
    ids = xp.asarray(selected)
    eps = xp.asarray(es.mo_energy)
    ev = eps[no:]
    for index, i in enumerate(selected.tolist()):
        vi = radc_count._ovvv(es, eris, i, xp)
        for j in range(no):
            if not partners[j] or (holes[j] and j > i):
                continue
            vj = vi if i == j else radc_count._ovvv(es, eris, j, xp)
            for lo, hi in lib.prange(0, nv, size):
                c = radc_count._coupling(eris.ovoo, vi, vj, i, j, lo, hi, xp)
                c = c[:, :, ids, :].reshape((hi-lo)*nv, -1)
                if i == j:
                    gc = .5*c
                else:
                    other = radc_count._coupling(eris.ovoo, vj, vi, j, i, lo, hi, xp)
                    gc = 2*c-other[:, :, ids, :].reshape(c.shape)
                gaps = ev[lo:hi, None]+ev-eps[i]-eps[j]
                yield c, gc, gaps.ravel(), (index, j, lo, hi)


def _core_rows(es, eris, dipoles, holes, both, size):
    """Append both E1 vertices to each tile of projected core rows."""
    xp = array_module(dipoles.singles)
    partners = np.ones_like(holes) if both else ~holes
    for c, gc, gaps, labels in _couplings(es, eris, holes, partners, size, xp):
        index, j, lo, hi = labels
        # Only the self energy survives for a double core hole.
        if holes[j]:
            yield c, gc, gaps, None, None, labels
        else:
            if lo == 0:
                f = dipoles.doubles(index, j)
            a = f[lo:hi]
            ga = 2*a-f.swapaxes(0, 1)[lo:hi]
            yield c, gc, gaps, a.reshape(len(c), -1), ga.reshape(len(c), -1), labels


def _tiles(es, eris, dipoles, holes, both, size):
    for row in _core_rows(es, eris, dipoles, holes, both, size):
        yield row[:5]


def _propagate(es, eris, dipoles, holes, both, shifts, tile, imds):
    """Solve complex symmetric Schur systems and contract without core eigenvectors."""
    xp = array_module(dipoles.singles)
    ids = xp.asarray(np.flatnonzero(np.repeat(holes, es._nvir)))
    a = imds[ids[:, None], ids]
    tiles = _tiles(es, eris, dipoles, holes, both, tile)
    return _schur(a, dipoles.singles, tiles, shifts, 3)


def _schur(a, f, tiles, shifts, width):
    """Eliminate doubles and return only the source contractions and residuals."""
    result, residual, _ = _shifted(a, f, tiles, shifts, width)
    return result, residual


def _shifted(a, f, tiles, shifts, width, *, residual_block=None):
    """Solve for the first width columns and evaluate every bra, including complex ones."""
    xp = array_module(f)
    n, m = f.shape
    z = xp.asarray(shifts)
    # Conjugate the sources in the bra. The complex energy shift is
    # unchanged on both legs of the Schur complement.
    p = xp.zeros((len(z), n+m, n+width), dtype=complex)
    p[:, :n, :n] = a
    diagonal = xp.arange(n)
    p[:, diagonal, diagonal] -= z[:, None]
    p[:, :n, n:] = f[:, :width]
    p[:, n:, :n] = f.conj().T
    for c, gc, gaps, d, gd in tiles:
        left, right = gc, c
        if d is not None:
            left = xp.concatenate((gc, gd.conj()), axis=1)
            right = xp.concatenate((c, d[:, :width]), axis=1)
        target = p[:, :left.shape[1], :right.shape[1]]
        for k in range(len(z)):
            target[k] -= left.T @ (right/(gaps-z[k])[:, None])
    matrix, rhs = p[:, :n, :n], p[:, :n, n:]
    solution = xp.linalg.solve(matrix, rhs)
    errors = abs(matrix @ solution-rhs)
    if residual_block is None:
        residual = errors.max(axis=(1, 2))
    else:
        residual = errors.reshape(len(z), n, -1, residual_block).max(axis=(1, 3))
    result = p[:, n:, :n] @ solution-p[:, n:, n:]
    result = host(result.reshape(len(z), m//width, width, width))
    residual = host(residual)
    if not np.isfinite(result).all() or not np.max(residual) < 1.e-8:
        raise ArithmeticError('nonfinite or inaccurate complex ADC response')
    return result, residual, solution


def _intensity(t, xp, pol, angle_deg, orientational_average):
    """Polarization-resolved squared norms of ordered scattering tensors."""
    flat = t.reshape(*t.shape[:2], 9)
    if angle_deg is not None or (pol is not None and orientational_average):
        flat = flat @ xp.asarray(adc_rixs._average(pol, angle_deg)).T
    elif pol is not None:
        p = xp.asarray(pol)
        flat = (p[1].conj() @ t @ p[0])[:, :, None]
    return (abs(flat)**2).sum(axis=2)


@dataclass
class Response:
    """Host RIXS tensor [incident, final, outgoing, incoming] in atomic units.

    The first final state denotes elastic scattering. The remaining
    labels index the selected valence roots. All energy grids use eV.
    """
    incident_ev: np.ndarray
    gamma_ev: float
    tensor: np.ndarray
    final_ev: np.ndarray
    final: np.ndarray
    final_groups: tuple
    residual: np.ndarray
    backend: str
    metadata: dict

    def xas(self, polarization=None):
        """Lorentzian oscillator strength density per eV, with pole-energy weights."""
        return self._xas(self.tensor[:, 0], polarization)

    def _xas(self, elastic, polarization):
        """Contract the final two Cartesian axes, preserving any spin labels."""
        z = (self.incident_ev+.5j*self.gamma_ev)/HARTREE2EV
        strength = (z.reshape((-1,)+(1,)*(elastic.ndim-1))*elastic).imag
        if polarization is None:
            signal = np.trace(strength, axis1=-2, axis2=-1)/3.
        else:
            p = host(polarization)
            if (p.shape != (3,) or p.dtype.kind not in 'fiuc' or not np.isfinite(p).all()
                    or not abs(np.linalg.norm(p)-1.) < 1.e-9):
                raise ValueError('use a finite Cartesian unit polarization')
            signal = (p.conj() @ strength @ p).real
        return 2*signal/(np.pi*HARTREE2EV)

    def spectrum(self, loss_ev=None, *, emission_ev=None, fwhm_ev, elastic=False,
                 polarization=None, orientational_average=False, angle_deg=None,
                 block_size=32, device='auto'):
        """Coherent photon map with adc_rixs conventions and no pole decomposition."""
        opts = rocis_rixs._options(self.incident_ev, loss_ev, emission_ev, elastic,
                                   'level', polarization, block_size)
        if not elastic and len(self.final) == 1:
            raise ValueError('select valence states or request elastic scattering')
        pol, angle_deg = adc_rixs._analyzer(opts, orientational_average, angle_deg)
        backend, xp = rocis_rixs._module(device, self.backend)
        k = int(not elastic)
        sizes = np.array(list(map(len, self.final_groups[k:])))
        widths = adc_rixs._width(fwhm_ev, np.cumsum(sizes)-sizes, sizes, 'fwhm_ev')
        t = xp.asarray(self.tensor[:, k:])
        intensity = _intensity(t, xp, pol, angle_deg, orientational_average)
        x, y = xp.asarray(opts['x']), xp.asarray(opts['y'])
        out = xp.zeros((len(x), len(y)))
        for i in range(0, len(widths), block_size):
            sl = slice(i, i+block_size)
            rocis_rixs._broaden([out], [intensity[:, sl].T], x, y,
                                xp.asarray(self.final_ev[k:][sl]), xp.asarray(widths[sl]),
                                opts['emission'], block_size)
        integrated = pol is None and angle_deg is None
        factor = adc_rixs._phase_space(xp, x, y, opts['emission'], integrated)
        total = host(out*factor)
        if not np.isfinite(total).all():
            raise FloatingPointError('nonfinite resonant cross section')
        return dict(backend=backend, incident_ev=opts['x'], **{opts['axis']: opts['y']},
                    final=self.final[k:], final_ev=self.final_ev[k:],
                    final_groups=self.final_groups[k:], gamma_ev=self.gamma_ev,
                    fwhm_ev=widths, total=total, elastic=elastic, polarization=pol,
                    angle_deg=angle_deg, orientational_average=orientational_average or pol is None,
                    units='a0^2/eV' if integrated else 'a0^2/sr/eV')


def _rhf(mf):
    if (not isinstance(mf, scf.hf.RHF) or mf.istype('ROHF') or mf.istype('KohnShamDFT')):
        raise TypeError('require a canonical RHF reference')
    if not mf.converged:
        raise RuntimeError('converge the HF reference first')


def _molecule(mf):
    mol = mf.mol
    if (mol.cart or mol.has_ecp() or getattr(mol, 'pseudo', None)
            or np.any(mol.atom_charges() == 0) or getattr(mf, 'with_x2c', None) is not None
            or getattr(mf, 'mm_mol', None) is not None):
        raise NotImplementedError('requires nonrelativistic spherical all-electron ADC in vacuum')


def _partition(eps, frozen, core):
    labels = np.zeros(len(eps), dtype=int)
    labels[list(frozen)] = 1
    labels[list(core)] = 2
    if np.any((labels[:, None] != labels) & (abs(eps[:, None]-eps) < 1.e-7)):
        raise ValueError('a core or spectator boundary cuts a degenerate orbital group')


def _system(mf, frozen, core, gpu, auxbasis, valence, max_memory):
    if gpu:
        import cupy as xp
        from . import adc_gpu
        adc = adc_gpu.RADC(mf, frozen=frozen or None)
    else:
        xp = np
        adc = adc_ee._RADC(mf, frozen=frozen or None)
    adc.max_memory = min(adc.max_memory, max_memory)
    adc.method_type = 'ee'
    adc.approx_trans_moments = True
    if valence is not None:
        adc.with_df = valence.with_df
    elif auxbasis is not None:
        adc.density_fit(auxbasis=auxbasis)
    if gpu:
        adc_gpu._adc_df.check_fit(adc)
        eris = adc.transform_integrals() if adc.with_df is not None else adc._conventional(False)
        adc.mo_energy = xp.asarray(adc.mo_energy)
        factory = adc_gpu._es_class('ee')
    else:
        eris = cv._integrals(adc, radc_ao2mo, True)
        factory = radc_ee.RADCEE
    active = np.flatnonzero(adc.get_frozen_mask())
    holes = np.isin(active[:adc._nocc], core)
    _amplitudes(adc, eris, holes, xp)
    return factory(adc), eris, holes


def _insert(valence, state, es, both, xp):
    n = es._nocc*es._nvir
    empty = np.empty((0, n*(1+n)))
    if valence is None:
        return empty
    v, channels = state
    phases = cv._basis(v.es, es, channels)
    cv._check_amplitudes(v.es, es, channels, phases, xp)
    adc_ops._density(valence, v.es, xp, True, v.selected)
    vectors = v.es.U[:, v.selected].T.copy()
    adc_ops._restricted_metric(v.es, v.groups, v.slices, vectors, np)
    return cv._rows(vectors, empty, channels, phases, both, np)


@dataclass(frozen=True)
class _Plan:
    incident: np.ndarray
    gamma_ev: float
    both: bool
    point: np.ndarray
    block_size: int
    max_memory: float
    no: int
    nv: int
    singles: int
    dimension: int

    def workspace(self, nfinal):
        no, nv, ns = self.no, self.nv, self.singles
        m = 3*nfinal
        tile = min(nv, self.block_size)*nv
        mb = 8.e-6*((12+4*m)*(no*nv)**2+2*nv**3+tile*(2*no*nv+8*(ns+m))
                     + 4*len(self.incident)*(ns+m)*(ns+3))
        if mb > self.max_memory:
            raise MemoryError(f'ADC resolvent workspace {mb:.1f} MB exceeds max_memory')
        return mb


def _settings(mf, incident_ev, gamma_ev, both, origin, block_size, max_memory):
    incident = rocis_rixs._grid(incident_ev, 'incident', True)
    if max_memory is None:
        max_memory = mf.max_memory
    if any(isinstance(q, bool) or not isinstance(q, Real) or not np.isfinite(q) or q <= 0.
           for q in (gamma_ev, max_memory)):
        raise ValueError('use a positive finite scalar gamma_ev and memory budget')
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    if not isinstance(both, (bool, np.bool_)):
        raise TypeError('include_double_core must be boolean')
    _molecule(mf)
    point = ops._origin(mf.mol, origin, False, False, 110)
    return incident, float(gamma_ev), bool(both), point, int(block_size), float(max_memory)


def _plan(mf, frozen, core, incident_ev, gamma_ev, both, origin, block_size, max_memory):
    opts = _settings(mf, incident_ev, gamma_ev, both, origin, block_size, max_memory)
    adc_ee._reference(mf, False, frozen, False)
    _partition(mf.mo_energy, frozen, core)
    no = mf.mol.nelec[0]-sum(i < mf.mol.nelec[0] for i in frozen)
    nv = len(mf.mo_occ)-len(frozen)-no
    ns = len(core)*nv
    dim = ns*(1+(no-len(core))*nv) + (ns*(ns+1)//2 if both else 0)
    return _Plan(*opts, no, nv, ns, dim)


def _solve(mf, frozen, core, plan, gpu, auxbasis=None, valence=None, state=None):
    final, energies, groups = np.array([-1]), np.zeros(1), ((-1,),)
    if state is not None:
        v = state[0]
        final = np.r_[final, v.selected]
        energies = np.r_[energies, adc_rixs._energies(v)]
        groups += v.groups
    mb = plan.workspace(len(final))
    es, eris, holes = _system(mf, frozen, core, gpu, auxbasis, valence, plan.max_memory)
    xp = array_module(es.t2[0])
    vectors = _insert(valence, state, es, plan.both, xp)
    dipoles = _dipoles(es, xp, vectors, holes, plan.point)
    imds = es.get_imds(eris)
    # Ensure the complete CVS window is physical and above every final
    # state, even though no selected core Ritz values are available.
    cuts = np.array([energies.max()+1.e-8])
    order = radc_count._inertia(es, eris, imds, cuts, 1.e-10, plan.block_size, holes, plan.both)
    if order['count'][0]:
        raise ValueError('all CVS energies must exceed the selected final energies by >1e-8 Eh')
    shifts = (plan.incident+.5j*plan.gamma_ev)/HARTREE2EV
    tensor, residual = _propagate(es, eris, dipoles, holes, plan.both, shifts, plan.block_size, imds)
    info = dict(method='CVS-EE-ADC(2)', core_orbitals=core, frozen=frozen, origin=plan.point,
                dimension=plan.dimension, singles=plan.singles, include_double_core=plan.both,
                workspace_mb=mb, fitted=es.with_df is not None)
    return Response(plan.incident, plan.gamma_ev, tensor, energies*HARTREE2EV, final, groups,
                    residual, 'gpu' if gpu else 'cpu', info)


def analyze(valence, core_orbitals, incident_ev, *, gamma_ev, valence_indices=None,
            include_double_core=False, origin='mass', degeneracy_tol=1.e-8,
            block_size=16, max_memory=None):
    """Full CVS propagation into selected previously solved singlet valence states.

    Freeze all selected core MOs in valence. The solver supplies the
    ADC fit, device and common spectator exclusions. No core solve
    is needed. Supply one scalar core FWHM in eV.
    """
    if not isinstance(valence, radc.RADC):
        raise TypeError('use restricted singlet EE-ADC(2) valence states')
    _rhf(valence._scf)
    state = adc_ops._states(valence, valence_indices, True, degeneracy_tol)
    if 'CVS' in state.method or getattr(state.es, 'f_ov', None) is not None:
        raise ValueError('use canonical valence EE-ADC(2) states')
    channels = cv._channels(valence, core_orbitals, True)
    ch = channels[0]
    plan = _plan(valence._scf, ch.frozen, ch.indices, incident_ev, gamma_ev,
                 include_double_core, origin, block_size, max_memory)
    return _solve(valence._scf, ch.frozen, ch.indices, plan, state.xp is not np,
                  valence=valence, state=(state, channels))


def run(mf, incident_ev, *, gamma_ev, core_orbitals=None, ncvs=None, frozen=None,
        nvalence=0, include_double_core=False, gpu=False, auxbasis=None,
        origin='mass', block_size=16, max_memory=None):
    """Compute XAS and the elastic amplitude, plus optional inelastic channels.

    nvalence selects the lowest complete singlet groups. With the
    default nvalence=0 the calculation needs no ADC eigenvectors.
    All incident energies and the scalar intermediate FWHM use eV.
    """
    if not all(isinstance(x, (bool, np.bool_)) for x in (gpu, include_double_core)):
        raise TypeError('gpu and include_double_core must be boolean')
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    _rhf(mf)
    if isinstance(nvalence, bool) or not isinstance(nvalence, Integral) or nvalence < 0:
        raise ValueError('nvalence must be a nonnegative integer')
    if auxbasis is not None and (not isinstance(auxbasis, (str, list, tuple, dict)) or not auxbasis):
        raise ValueError('use a nonempty ADC auxiliary basis specification')
    no = mf.mol.nelec[0]
    frozen = adc_ee._frozen(frozen, no, len(mf.mo_occ))
    core = radc_triplet._core(no, (frozen,), ncvs, core_orbitals, False, include_double_core)
    if core is None:
        raise ValueError('select core_orbitals or ncvs')
    plan = _plan(mf, frozen, core, incident_ev, gamma_ev, include_double_core,
                 origin, block_size, max_memory)
    if not nvalence:
        return _solve(mf, frozen, core, plan, gpu, auxbasis=auxbasis)
    # Reject impossible budgets before launching the valence eigensolver.
    # _solve repeats this check after completing any degenerate group.
    plan.workspace(1+nvalence)
    v = adc_ee.solve(mf, nvalence, frozen=tuple(sorted(frozen+core)), gpu=gpu, auxbasis=auxbasis)
    selection = adc_ops._states(v, None, True, 1.e-8)
    channels = cv._channels(v, core, True)
    return _solve(mf, frozen, core, plan, gpu, valence=v, state=(selection, channels))
