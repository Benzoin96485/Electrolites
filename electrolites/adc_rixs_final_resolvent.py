"""RHF resonant RIXS with full CVS and full frozen-core valence propagators.

See docs/M3_ADC_RIXS_FINAL_RESOLVENT.md for the two shifted systems,
the outgoing ISR operator and the final-state completeness checks.
"""
from dataclasses import dataclass
from functools import partial
from numbers import Integral, Real

import numpy as np
from pyscf import lib
from pyscf.data.nist import HARTREE2EV

from . import adc_cvs_resolvent as cvs
from . import adc_ee, adc_rixs, radc_count, radc_triplet, rocis_rixs
from ._population import array_module, host

__all__ = ['run', 'Response']


def _block(imds, orbitals, nv, xp):
    indices = xp.asarray(np.flatnonzero(np.repeat(orbitals, nv)))
    return imds[indices[:, None], indices]


def _recover(es, eris, dipoles, holes, plan, shifts, solution):
    """Recover only the core doubles to which the emission vertex couples."""
    xp = array_module(solution)
    h, v = int(holes.sum()), es._nvir
    active = np.flatnonzero(~holes)
    slot = np.full(len(holes), -1, dtype=int)
    slot[active] = np.arange(len(active))
    z = xp.asarray(shifts)
    u = solution.transpose(0, 2, 1).reshape(len(z), 3, h, v)
    d = xp.empty((len(z), 3, h, len(active), v, v), dtype=complex)
    # Double core holes affect the solved singles but have zero direct emission.
    for c, _, gap, f, _, labels in cvs._core_rows(es, eris, dipoles, holes, False, plan.block_size):
        i, j, lo, hi = labels
        rhs = f-c @ solution
        x = rhs/(gap[None, :, None]-z[:, None, None])
        d[:, :, i, slot[j], lo:hi] = x.transpose(0, 2, 1).reshape(len(z), 3, hi-lo, v)
    return u, d


def _operator(es, dipoles, holes, xp):
    """Prepare the real emission operator once for all incident batches."""
    ids = xp.asarray(np.flatnonzero(~holes))
    o, v = len(ids), es._nvir
    ro, rv = dipoles.r[:, :, ids], dipoles.r[:, :, es._nocc:]
    t = es.t2[0][ids[:, None], ids]
    s = es.t1[0][ids]
    occ = dipoles.occupied_density[ids[:, None], ids]
    k = (2*t-t.swapaxes(2, 3)).transpose(0, 2, 1, 3).reshape(o*v, o*v)
    return ro, rv, t, s, occ, k


def _emission(operator, y, z):
    """Apply the mixed ISR operator to the complex core response.

    Physical valence rows use the restricted metric I-P_ab/2 and
    simultaneous pair symmetry. Channels order outgoing, then incoming.
    """
    xp = array_module(y)
    ro, rv, t, s, occ, k = operator
    o, v = s.shape
    m = 9*len(y)
    w = -xp.einsum('rik,xlia->xrlka', ro, y).reshape(m, o, v)
    b = -xp.einsum('xlia,rib->xrlab', y, rv).reshape(m, v, v)
    # The virtual MP density cancels in G(X) + X V(T,T).
    f = w+.5*(occ.T @ w+((w.reshape(m, -1) @ k.T) @ k.T).reshape(w.shape))
    f += s @ b.swapaxes(1, 2)
    f += xp.einsum('rib,xlikba->xrlka', rv, 2*z-z.swapaxes(4, 5)).reshape(w.shape)
    # Symmetrizing the two simultaneous pair orders cancels the
    # inverse valence metric against the folded core metric.
    d = xp.einsum('mac,kjcb->mkjab', b, t)
    d -= xp.einsum('rik,xlijab->xrlkjab', ro, z).reshape(d.shape)
    d = d+d.transpose(0, 2, 1, 4, 3)
    return f.reshape(m, -1).T, d


def _valence_rows(es, eris, holes, size, xp):
    """Use only noncore holes in both occupied positions."""
    ids = np.flatnonzero(~holes)
    slot = np.full(len(holes), -1, dtype=int)
    slot[ids] = np.arange(len(ids))
    for c, gc, gaps, (i, j, lo, hi) in cvs._couplings(es, eris, ~holes, ~holes, size, xp):
        yield c, gc, gaps, (i, slot[j], lo, hi)


def _tiles(args, doubles):
    for c, gc, gap, (i, j, lo, hi) in _valence_rows(*args):
        a = doubles[:, i, j]
        d = a[:, lo:hi]
        gd = .5*d if i == j else 2*d-a.swapaxes(1, 2)[:, lo:hi]
        yield c, gc, gap, d.reshape(len(d), -1).T, gd.reshape(len(d), -1).T


def _count_rows(args):
    xp = args[-1]
    for c, gc, gap, (i, j, lo, hi) in _valence_rows(*args):
        unique = None
        if i == j:
            unique = (xp.arange(lo, hi)[:, None] >= xp.arange(args[0]._nvir)).ravel()
        yield c, gc, gap, unique


def _diagonal(a, width):
    """Keep the polarization block of each incident frequency."""
    return np.stack([a[..., j:j+width, j:j+width] for j in range(0, a.shape[-1], width)])


def _moments(a, f, tiles, width):
    """Direct F†WF and F†WMF sums, independent of any loss grid or damping."""
    m0 = f.conj().T @ f
    m1 = f.conj().T @ (a @ f)
    for c, gc, gap, d, gd in tiles:
        m0 += d.conj().T @ gd
        cross = (d.conj().T @ gc) @ f
        m1 += cross+cross.conj().T+d.conj().T @ (gap[:, None]*gd)
    return _diagonal(host(m0), width), HARTREE2EV*_diagonal(host(m1), width)


def _projector(options, orientational_average, angle_deg):
    pol, angle_deg = adc_rixs._analyzer(options, orientational_average, angle_deg)
    if angle_deg is not None or (pol is not None and orientational_average):
        root = adc_rixs._average(pol, angle_deg)
        return root.T @ root, pol, angle_deg
    if pol is not None:
        c = np.outer(pol[1].conj(), pol[0]).ravel()
        return np.outer(c, c.conj()), pol, angle_deg
    return np.eye(9), pol, angle_deg


@dataclass
class Response:
    """Host polarization density for the complete inelastic response.

    density[i, j, a, b] uses incident row i, loss or emission column j,
    and a,b = 3*out + in. It is conjugated in the first polarization
    index. zeroth_moment and first_moment_ev are unbroadened sums over
    final sticks before photon factors and exclude the elastic line.
    """
    incident_ev: np.ndarray
    loss_ev: object
    emission_ev: object
    gamma_ev: float
    fwhm_ev: float
    density: np.ndarray
    zeroth_moment: np.ndarray
    first_moment_ev: np.ndarray
    elastic_tensor: np.ndarray
    core_residual: np.ndarray
    final_residual: np.ndarray
    backend: str
    metadata: dict

    def xas(self, polarization=None):
        """Core oscillator strength density per eV from the same elastic response."""
        return cvs.Response._xas(self, self.elastic_tensor, polarization)

    def spectrum(self, *, elastic=False, polarization=None, orientational_average=False,
                 angle_deg=None, device='auto'):
        """Apply the analyzer and positive emitted-photon phase space to the map.

        The integrated map is in a0^2/eV. A complex polarization pair
        or an angle selects a directional result in a0^2/sr/eV. An
        optional elastic line has the same final FWHM.
        """
        opts = rocis_rixs._options(self.incident_ev, self.loss_ev, self.emission_ev, elastic,
                                   'level', polarization, 1)
        weight, pol, angle = _projector(opts, orientational_average, angle_deg)
        backend, xp = rocis_rixs._module(device, self.backend)
        x, y = xp.asarray(opts['x']), xp.asarray(opts['y'])
        p = xp.asarray(weight)
        value = xp.einsum('ab,ijba->ij', p, xp.asarray(self.density)).real
        if elastic:
            t = xp.asarray(self.elastic_tensor).reshape(len(x), 9)
            strength = xp.einsum('ib,ab,ia->i', t.conj(), p, t).real
            loss = x[:, None]-y if opts['emission'] else y
            half = .5*self.fwhm_ev
            value = value+strength[:, None]*(half/np.pi)/(loss**2+half**2)
        integrated = pol is None and angle is None
        factor = adc_rixs._phase_space(xp, x, y, opts['emission'], integrated)
        # The resolvent already includes the unit-area Lorentzian per eV.
        total = host(2*np.pi*factor*xp.maximum(value, 0.))
        if not np.isfinite(total).all():
            raise FloatingPointError('nonfinite resonant cross section')
        return dict(backend=backend, incident_ev=opts['x'], **{opts['axis']: opts['y']},
                    gamma_ev=self.gamma_ev, fwhm_ev=self.fwhm_ev, elastic=elastic,
                    total=total, polarization=pol, angle_deg=angle,
                    orientational_average=orientational_average or pol is None,
                    units='a0^2/eV' if integrated else 'a0^2/sr/eV')


def _workspace(plan, nx, ny, n, ib, ob):
    m = 9*min(ib, nx)
    t = min(plan.nv, plan.block_size)*plan.nv
    # Include the full polarization output and a bounded number of
    # incident sources, double-excitation blocks and final shifted systems.
    mb = plan.workspace(1)+16.e-6*(81*nx*(ny+2)+6*m*n*n+2*m*n*plan.singles
                                   + 6*t*(m+n)+3*min(ob, ny)*(m+n)**2)
    if mb > plan.max_memory:
        raise MemoryError(f'full RIXS response workspace {mb:.1f} MB exceeds max_memory')
    return mb


def _validate_density(value):
    """Allow roundoff in null channels of the real-frequency spectral measure."""
    if not np.isfinite(value).all():
        raise ArithmeticError('nonfinite ADC spectral density')
    scale = np.maximum(1., abs(value).max(axis=(-1, -2)))
    if np.any(np.linalg.eigvalsh(value)[..., 0] < -1.e-9*scale):
        raise ArithmeticError('nonpositive ADC spectral density')


def _grid(incident_ev, loss_ev, emission_ev, fwhm_ev, gpu, include_double_core,
          incident_block_size, frequency_block_size, auxbasis):
    """Validate the spin-independent map choices before building either propagator."""
    if not all(isinstance(a, (bool, np.bool_)) for a in (gpu, include_double_core)):
        raise TypeError('gpu and include_double_core must be boolean')
    if any(not isinstance(q, Integral) or isinstance(q, bool) or q < 1
           for q in (incident_block_size, frequency_block_size)):
        raise ValueError('incident and frequency block sizes must be positive integers')
    if (not isinstance(fwhm_ev, Real) or isinstance(fwhm_ev, bool)
            or not np.isfinite(fwhm_ev) or fwhm_ev <= 0.):
        raise ValueError('use a positive finite scalar fwhm_ev')
    if auxbasis is not None and (not isinstance(auxbasis, (str, list, tuple, dict)) or not auxbasis):
        raise ValueError('use a nonempty ADC auxiliary basis specification')
    opts = rocis_rixs._options(incident_ev, loss_ev, emission_ev, False, 'level', None, 1)
    ib = 1 if opts['emission'] else int(incident_block_size)
    return opts, ib, int(frequency_block_size)


def _final(a, f, rows, losses, fwhm_ev, ob, density, residual):
    """Accumulate polarization matrices for incident energies on a common loss axis."""
    width = density.shape[-1]
    moments = _moments(a, f, rows(), width)
    for lo, hi in lib.prange(0, len(losses), ob):
        shifts = (losses[lo:hi]+.5j*fwhm_ev)/HARTREE2EV
        raw, err, _ = cvs._shifted(a, f, rows(), shifts, f.shape[1], residual_block=width)
        b = _diagonal(raw[:, 0], width)
        spectral = (b-b.conj().swapaxes(-1, -2))/(2j*np.pi*HARTREE2EV)
        _validate_density(spectral)
        density[:, lo:hi] = spectral
        residual[:, lo:hi] = err.T
    return moments


def run(mf, incident_ev, loss_ev=None, *, emission_ev=None, gamma_ev, fwhm_ev,
        core_orbitals=None, ncvs=None, frozen=None, include_double_core=False,
        gpu=False, auxbasis=None, origin='mass', block_size=16,
        incident_block_size=4, frequency_block_size=16, max_memory=None):
    """Two full singlet propagators with no ADC root selection.

    Use a canonical RHF reference, select core orbitals in the original
    MO order, and provide one of the loss or emission grids in eV. Both
    linewidths are scalar FWHMs in eV. The final space contains every
    frozen-core valence excitation, including its high-energy tails.
    The response retains the nine-by-nine polarization spectral density.
    """
    opts, ib, ob = _grid(incident_ev, loss_ev, emission_ev, fwhm_ev, gpu, include_double_core,
                         incident_block_size, frequency_block_size, auxbasis)
    x, y = opts['x'], opts['y']
    nx, ny = len(x), len(y)
    if getattr(mf, 'device', 'cpu') == 'gpu':
        mf = mf.to_cpu()
    cvs._rhf(mf)
    no = mf.mol.nelec[0]
    frozen = adc_ee._frozen(frozen, no, len(mf.mo_occ))
    core = radc_triplet._core(no, (frozen,), ncvs, core_orbitals, False, include_double_core)
    if core is None:
        raise ValueError('select core_orbitals or ncvs')
    plan = cvs._plan(mf, frozen, core, x, gamma_ev, include_double_core,
                     origin, block_size, max_memory)
    n = (plan.no-len(core))*plan.nv
    mb = _workspace(plan, nx, ny, n, ib, ob)
    es, eris, holes = cvs._system(mf, frozen, core, gpu, auxbasis, None, plan.max_memory)
    xp = array_module(es.t2[0])
    q = es._nocc*es._nvir
    dipoles = cvs._dipoles(es, xp, np.empty((0, q*(1+q))), holes, plan.point)
    imds = es.get_imds(eris)
    a = _block(imds, holes, es._nvir, xp)
    v = _block(imds, ~holes, es._nvir, xp)
    args = (es, eris, holes, plan.block_size, xp)
    cuts = np.array([1.e-8])
    if radc_count._inertia(es, eris, imds, cuts, 1.e-10, plan.block_size, holes, plan.both)['count'][0]:
        raise ValueError('the projected CVS spectrum must be positive')
    if n and radc_count._sweep(v, _count_rows(args), cuts, 1.e-10)['count'][0]:
        raise ValueError('the projected valence spectrum must be positive')
    z = (x+.5j*plan.gamma_ev)/HARTREE2EV
    tiles = cvs._tiles(es, eris, dipoles, holes, plan.both, plan.block_size)
    elastic, core_residual, solved = cvs._shifted(a, dipoles.singles, tiles, z, 3)
    density = np.zeros((nx, ny, 9, 9), dtype=complex)
    zeroth = np.zeros((nx, 9, 9), dtype=complex)
    first = np.zeros_like(zeroth)
    residual = np.zeros((nx, ny))
    if n:
        operator = _operator(es, dipoles, holes, xp)
        for i, j in lib.prange(0, nx, ib):
            # Incident frequencies on the same loss grid share the entire
            # valence elimination. Only diagonal incident blocks are measured.
            u, d = _recover(es, eris, dipoles, holes, plan, z[i:j], solved[i:j])
            f, g = _emission(operator, u, d)
            del u, d
            losses = x[i]-y if opts['emission'] else y
            zeroth[i:j], first[i:j] = _final(v, f, partial(_tiles, args, g), losses, fwhm_ev,
                                             ob, density[i:j], residual[i:j])
            del f, g
        _validate_density(zeroth)
        _validate_density(first)
    info = dict(method='CVS-EE/EE-ADC(2)', core_orbitals=core, frozen=frozen, origin=plan.point,
                core_singles=plan.singles, core_dimension=plan.dimension, final_singles=n,
                final_dimension=n+n*(n+1)//2, include_double_core=plan.both,
                workspace_mb=mb, fitted=es.with_df is not None)
    return Response(x, None if opts['emission'] else y, y if opts['emission'] else None,
                    plan.gamma_ev, float(fwhm_ev), density, zeroth, first, elastic[:, 0],
                    core_residual, residual, 'gpu' if gpu else 'cpu', info)
