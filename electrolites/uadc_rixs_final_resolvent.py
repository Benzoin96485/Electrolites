"""Spin-conserving UHF RIXS through full CVS and valence UADC(2) spaces.

See docs/M3_UADC_RIXS_FINAL_RESOLVENT.md for the ordered spin pairs,
interference terms and the independent determinant and adcc checks.
"""
from dataclasses import dataclass
from functools import partial
from math import comb

import numpy as np
from pyscf import lib
from pyscf.data.nist import HARTREE2EV

from . import _adc_esa as isr
from . import adc_cvs_resolvent as common
from . import adc_rixs_final_resolvent as base
from . import uadc_cvs_resolvent as cvs
from . import adc_ee, adc_rixs, radc_count, rocis_rixs, uadc_count
from ._population import array_module, host

__all__ = ['run', 'Response']

_PAIRS = ((0, 0), (0, 1), (1, 0), (1, 1))


def _dimensions(plan, core):
    i, j = (n-len(c) for n, c in zip(plan.occ, core, strict=True))
    a, b = plan.vir
    return i*a, j*b, comb(i, 2)*comb(a, 2), i*j*a*b, comb(j, 2)*comb(b, 2)


def _slots(holes):
    """Map active occupied indices into the zero-core-hole sector."""
    slots = tuple(np.full(len(mask), -1, dtype=int) for mask in holes)
    for a, mask in zip(slots, holes):
        a[~mask] = np.arange((~mask).sum())
    return slots


def _recover(args, dipoles, slots, shifts, solution):
    """Restore emitting doubles with the selected hole in the first position."""
    es, eris, occ, vir, holes, _, _, size, xp = args
    z = xp.asarray(shifts)
    nx, v = len(z), es._nvir
    h = [int(mask.sum()) for mask in holes]
    o = [len(mask)-n for mask, n in zip(holes, h)]
    split = h[0]*v[0]
    y = tuple(u.transpose(0, 2, 1).reshape(nx, 2, 3, h[p], v[p])
              for p, u in enumerate((solution[:, :split], solution[:, split:])))
    d = {(p, q): xp.zeros((nx, 2, 3, h[p], o[q], v[p], v[q]), dtype=complex)
         for p, q in _PAIRS}
    # Two selected holes contribute to the core self-energy alone.
    for c, gap, labels in uadc_count._neutral_rows(es, eris, occ, vir, holes, False, False,
                                                   size, xp):
        f = dipoles.doubles(*labels)
        x = (f-c @ solution)/(gap[None, :, None]-z[:, None, None])
        p, q, i, j, a, b = labels
        if not holes[p][i]:
            p, q, i, j, a, b = q, p, j, i, b, a
        block = d[p, q][:, :, :, dipoles.slot[p][i], slots[q][j]]
        values = x.transpose(0, 2, 1).reshape(nx, 2, 3, len(a))
        block[..., a, b] = values
        if p == q:
            block[..., b, a] = -values
    return y, d


@dataclass
class _Operator:
    ro: tuple
    rv: tuple
    singles: tuple
    doubles: dict
    occupied: tuple
    removal: object


def _operator(es, dipoles, holes, xp):
    """Spin-resolved frozen MP amplitudes and the coupled removal map."""
    ids = tuple(xp.asarray(np.flatnonzero(~mask)) for mask in holes)
    ro, rv, s, occupied = [], [], [], []
    for p, a in enumerate(ids):
        ro.append(dipoles.r[p][:, :, a])
        rv.append(dipoles.r[p][:, :, es._nocc[p]:])
        s.append(es.t1[0][p][a])
        occupied.append(dipoles.occupied_density[p][a[:, None], a])
    t = {(p, q): isr._block(es.t2[0], p, q)[ids[p][:, None], ids[q]] for p, q in _PAIRS}
    k = xp.concatenate([xp.concatenate([t[p, q].transpose(0, 2, 1, 3).reshape(s[p].size, s[q].size)
                                        for q in (0, 1)], axis=1) for p in (0, 1)], axis=0)
    return _Operator(tuple(ro), tuple(rv), tuple(s), t, tuple(occupied), k)


def _emission(op, y, z):
    """Adjoint of the spin-resolved selected-hole ISR operator.

    Flattened columns order incident energy, outgoing spin, incoming
    spin, outgoing axis, incoming axis. Each doubles block stores only
    the outgoing spin that refills its first core hole.
    """
    xp = array_module(y[0])
    nx = len(y[0])
    m = 18*nx
    n = [a.size for a in op.singles]
    slices = (slice(0, n[0]), slice(n[0], None))
    single, double = [], {}
    for p in (0, 1):
        ro, rv = op.ro[p], op.rv[p]
        o, v = op.singles[p].shape
        b = -xp.einsum('xqlia,ric->xqrlac', y[p], rv).reshape(m, v, v)
        f = xp.zeros((m, sum(n)), dtype=complex)
        if o:
            w = -xp.einsum('rik,xqlia->xqrlka', ro, y[p]).reshape(m, o, v)
            f[:, slices[p]] = w.reshape(m, n[p])
            # The removal matrix couples both spin sectors even if
            # the outgoing spin is fixed. The virtual MP density cancels.
            f += .5*((f @ op.removal) @ op.removal)
            add = .5*(op.occupied[p].T @ w)+op.singles[p] @ b.swapaxes(1, 2)
            f[:, slices[p]] += add.reshape(m, n[p])
        for u in (0, 1):
            if not n[u]:
                continue
            a = xp.einsum('ria,xqlijab->xqrljb', rv, z[p, u])
            f[:, slices[u]] += a.reshape(m, n[u])
            if not o:
                continue
            d = xp.einsum('mac,kjcb->mkjab', b, op.doubles[p, u])
            g = xp.einsum('rik,xqlijab->xqrlkjab', ro, z[p, u]).reshape(d.shape)
            if p == u:
                # One antisymmetric pair already belongs to T or Z.
                # Complete the other exchange before taking the triangles.
                d -= d.swapaxes(3, 4).copy()
                g -= g.swapaxes(1, 2).copy()
            double[p, u] = d-g
        single.append(f.reshape(nx, 18, sum(n)))
    return xp.stack(single, axis=1).reshape(36*nx, sum(n)).T, double


def _tiles(args, slots, doubles):
    """Both spin orders of unlike-spin doubles share one orthonormal row."""
    xp = args[-1]
    for c, gap, labels in uadc_count._neutral_rows(*args, valence=True):
        p, q, i, j, a, b = labels
        k, l = slots[p][i], slots[q][j]
        first = doubles[p, q][:, k, l][:, a, b]
        d = xp.zeros((len(a), len(first)//18, 2, 18), dtype=complex)
        d[:, :, p] = first.T.reshape(len(a), -1, 18)
        if p != q:
            other = doubles[q, p][:, l, k][:, b, a]
            d[:, :, q] = other.T.reshape(len(a), -1, 18)
        d = d.reshape(len(a), -1)
        yield c, c, gap, d, d


def _coherent(a):
    """Sum both ordered spin-pair axes before a polarization measurement."""
    return a.reshape(*a.shape[:-2], 4, 9, 4, 9).sum(axis=(-4, -2))


@dataclass
class Response(base.Response):
    """Total and spin-resolved polarization matrices before photon factors.

    The last two axes of each spin matrix index the same 36 channels
    9*(2*out_spin+in_spin) + 3*out_axis + in_axis. Axis one of this
    pair is conjugated. Spin 0 denotes alpha and spin 1 denotes beta.
    """
    spin_density: np.ndarray
    spin_zeroth_moment: np.ndarray
    spin_first_moment_ev: np.ndarray
    spin_elastic_tensor: np.ndarray

    def spin_xas(self, polarization=None):
        """Signed core oscillator-strength densities per eV. Sum both spin axes."""
        return common.Response._xas(self, self.spin_elastic_tensor, polarization)

    def spin_spectrum(self, *, elastic=False, polarization=None, orientational_average=False,
                      angle_deg=None, device='auto'):
        """Contract polarization while retaining the four ordered spin pairs.

        spin[i,j] is a complex Hermitian four-by-four photon map. Its
        real sum is total. The trace is diagonal and the real sum of
        off-diagonal terms is interference, which may have either sign.
        """
        result = self.spectrum(elastic=elastic, polarization=polarization,
                               orientational_average=orientational_average,
                               angle_deg=angle_deg, device=device)
        _, xp = rocis_rixs._module(device, self.backend)
        opts = dict(pol=result['polarization'])
        proj, pol, angle = base._projector(opts, orientational_average, angle_deg)
        p = xp.asarray(proj)
        emission = self.loss_ev is None
        x = xp.asarray(self.incident_ev)
        y = xp.asarray(self.emission_ev if emission else self.loss_ev)
        s = xp.asarray(self.spin_density).reshape(len(x), len(y), 4, 9, 4, 9)
        value = xp.einsum('ab,ijpbqa->ijpq', p, s)
        if elastic:
            t = xp.asarray(self.spin_elastic_tensor).reshape(len(x), 4, 9)
            strength = xp.einsum('ipb,ab,iqa->ipq', t.conj(), p, t)
            loss = x[:, None]-y if emission else y
            half = .5*self.fwhm_ev
            lor = (half/np.pi)/(loss**2+half**2)
            value += strength[:, None]*lor[..., None, None]
        factor = adc_rixs._phase_space(xp, x, y, emission, pol is None and angle is None)
        spin = host(2*np.pi*factor[:, :, None, None]*value)
        diagonal = np.trace(spin, axis1=2, axis2=3).real
        if not np.isfinite(spin).all():
            raise FloatingPointError('nonfinite spin-resolved cross section')
        result.update(spin=spin, spin_pairs=_PAIRS, diagonal=diagonal,
                      interference=spin.real.sum(axis=(2, 3))-diagonal)
        return result


def _workspace(plan, nx, ny, n, ib, ob):
    m = 36*min(ib, nx)
    v = max(plan.vir)
    t = min(v, plan.block_size)*v
    mb = plan.workspace(1)+16.e-6*((36**2+9**2)*nx*(ny+2)+5*m*n*n+2*m*n*plan.singles
                                   + 6*t*(m+n)+3*min(ob, ny)*(m+n)**2)
    if mb > plan.max_memory:
        raise MemoryError(f'full UADC RIXS response workspace {mb:.1f} MB exceeds max_memory')
    return mb


def run(mf, incident_ev, loss_ev=None, *, emission_ev=None, gamma_ev, fwhm_ev,
        core_orbitals=None, ncvs=None, frozen=None, include_double_core=False,
        gpu=False, auxbasis=None, origin='mass', block_size=16,
        incident_block_size=2, frequency_block_size=16, max_memory=None):
    """Complete spin-conserving UADC(2) resonant RIXS for canonical UHF.

    Provide either the loss or emitted photon grid. Energies and positive
    scalar FWHMs use eV. Select the occupied core space with two original
    MO index lists (alpha, beta) or a common prefix count ncvs.
    """
    opts, ib, ob = base._grid(incident_ev, loss_ev, emission_ev, fwhm_ev, gpu, include_double_core,
                              incident_block_size, frequency_block_size, auxbasis)
    x, y = opts['x'], opts['y']
    nx, ny = len(x), len(y)
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    cvs._uhf(mf)
    frozen, _ = adc_ee._reference(mf, True, frozen, False)
    core = cvs._cores(mf.nelec, frozen, ncvs, core_orbitals, include_double_core)
    plan = cvs._plan(mf, frozen, core, x, gamma_ev, include_double_core, origin, block_size, max_memory)
    sizes = _dimensions(plan, core)
    n = sum(sizes[:2])
    mb = _workspace(plan, nx, ny, n, ib, ob)
    es, eris, holes, imds = cvs._system(mf, frozen, core, plan, gpu, auxbasis, None)
    xp = array_module(imds[0])
    vectors = cvs._insert(None, None, es, plan.both, xp)
    dipoles = cvs._dipoles(es, xp, vectors, holes, plan.point)
    a = uadc_count._singles(imds, es._nvir, holes, False, xp)
    v = uadc_count._singles(imds, es._nvir, tuple(~h for h in holes), False, xp)
    eps = es.mo_energy_a, es.mo_energy_b
    occ = tuple(e[:i] for e, i in zip(eps, es._nocc))
    vir = tuple(e[i:] for e, i in zip(eps, es._nocc))
    args = (es, eris, occ, vir, holes, plan.both, False, plan.block_size, xp)
    cuts = np.array([1.e-8])
    if radc_count._sweep(a, uadc_count._neutral(*args), cuts, 1.e-10)['count'][0]:
        raise ValueError('the projected CVS spectrum must be positive')
    if n and radc_count._sweep(v, uadc_count._neutral(*args, valence=True), cuts, 1.e-10)['count'][0]:
        raise ValueError('the projected valence spectrum must be positive')
    z = (x+.5j*plan.gamma_ev)/HARTREE2EV
    elastic, core_residual, solved = common._shifted(a, dipoles.singles, cvs._tiles(args, dipoles), z, 6)
    elastic = elastic.reshape(nx, 2, 3, 2, 3).swapaxes(2, 3)
    density = np.zeros((nx, ny, 36, 36), dtype=complex)
    zeroth = np.zeros((nx, 36, 36), dtype=complex)
    first = np.zeros_like(zeroth)
    residual = np.zeros((nx, ny))
    if n:
        slots = _slots(holes)
        operator = _operator(es, dipoles, holes, xp)
        for i, j in lib.prange(0, nx, ib):
            u, d = _recover(args, dipoles, slots, z[i:j], solved[i:j])
            f, g = _emission(operator, u, d)
            del u, d
            losses = x[i]-y if opts['emission'] else y
            rows = partial(_tiles, args, slots, g)
            zeroth[i:j], first[i:j] = base._final(v, f, rows, losses, fwhm_ev, ob,
                                                  density[i:j], residual[i:j])
            del f, g, rows
        base._validate_density(zeroth)
        base._validate_density(first)
    info = dict(method='CVS-EE/EE-UADC(2)', core_orbitals=core, frozen=frozen, origin=plan.point,
                core_singles=plan.singles, core_dimension=sum(plan.sizes), core_sizes=plan.sizes,
                final_singles=n, final_dimension=sum(sizes), final_sizes=sizes,
                include_double_core=plan.both, workspace_mb=mb, fitted=es.with_df is not None)
    return Response(x, None if opts['emission'] else y, y if opts['emission'] else None,
                    plan.gamma_ev, float(fwhm_ev), _coherent(density), _coherent(zeroth),
                    _coherent(first), elastic.sum(axis=(1, 2)), core_residual, residual,
                    'gpu' if gpu else 'cpu', info, density, zeroth, first, elastic)
