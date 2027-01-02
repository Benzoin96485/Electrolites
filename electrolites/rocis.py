"""Spin-adapted ROCIS for molecular high-spin ROHF or ROKS determinants."""
from numbers import Integral

import numpy as np

from . import _rocis_dft, _rocis_pno, _rocis_projection, ops, rohf_cis
from ._population import array_module, host
from ._rocis_matrix import hamiltonian, interactions, transition_densities
from ._rocis_pno import CorePNO
from ._rocis_space import CONTRACTED, basis, space
from .ecd import gauge_origin

__all__ = ['analyze', 'matrices', 'spectrum', 'CorePNO']
spectrum = ops.spectrum


def _workspace(spec, nao, block):
    n = len(spec['active'])
    no = sum(k != 0 for k in spec['occupation'])
    count = spec['ndet']
    pairs = n*(n+1)//2
    rows = pairs-(n-no)*(n-no+1)//2
    return 8.e-6*(16*count**2+(rows+1)*pairs+(8*min(block, rows)+12)*nao**2
                  + 64*min(32768, count**2))


def _root_workspace(specs, interaction, counts=None):
    """Root-dependent part of the estimate, in MB. Counts exclude the reference."""
    if counts is None:
        counts = {k: spec['roots'] for k, spec in specs.items()}
    work = 8.e-6*sum(3*len(spec['active'])**2*counts[k] for k, spec in specs.items())
    if interaction:
        # All M, complex SOC and dipoles, transforms and host copies.
        # SCF and SOMF integral caches are separate.
        size = sum((spec['spin']+1)*(int(counts[k])+int(k == 0)) for k, spec in specs.items())
        work += 16.e-6*20*size**2
    return work


def _requests(nroots, higher, lower):
    requests = {0: nroots}
    if nroots is not None:
        rohf_cis._positive(nroots, 'nroots', True)
    for change, name, value in ((1, 'higher', higher), (-1, 'lower', lower)):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
        if value:
            requests[change] = int(value)
    return requests


def _focks(mf, xp, c, occ, tol, dftcis):
    f, spin, residual = rohf_cis._spin_focks(mf, xp, c, occ, tol)
    hf = f if dftcis is None else _rocis_dft.hf_focks(mf, c, spin)
    return f, hf, residual


def _prepare(mf, orbwin, classes, requests, block_size, stationarity_tol, max_memory, lower_space,
             *, interaction=False, dftcis=None, pno=None, lower_exchange='hf'):
    limit = mf.max_memory if max_memory is None else max_memory
    rohf_cis._positive(block_size, 'block_size', True)
    rohf_cis._positive(stationarity_tol, 'stationarity_tol')
    rohf_cis._positive(limit, 'max_memory')
    if lower_exchange not in ('published', 'hf'):
        raise ValueError("lower_exchange must be 'published' or 'hf'")
    if lower_exchange == 'published' and (dftcis is None or -1 not in requests):
        raise ValueError("lower_exchange='published' applies only to DFT/ROCIS with S-1")
    xp, c, occ = rohf_cis._reference(mf, roks=dftcis is not None)
    if dftcis is not None:
        params, hybrid = _rocis_dft.parameters(mf, dftcis)
        if -1 in requests and lower_space not in CONTRACTED:
            raise NotImplementedError('DFT/ROCIS supports S and S+1, with S-1 only for '
                                      f'lower_space in {CONTRACTED}')
    if getattr(mf, 'only_dfj', False):
        raise NotImplementedError('ROCIS requires consistent two-electron integrals for J and K')
    if lower_space not in ('singles', 'complete', 'core', *CONTRACTED):
        raise ValueError("lower_space must be 'singles', 'complete', 'core', 'contracted' "
                         "or 'contracted_external'")
    if len(requests) > 1 and classes is not None:
        raise ValueError('class selection requires a single reference-spin calculation')
    specs = {}
    checks = {}
    retained = None
    work = 0.
    if pno is not None:
        # Determine the common external rank before enumerating determinants.
        selection = _rocis_pno.indices(pno, mf, c, occ, orbwin, block_size, limit)
        if pno.project_dft and dftcis is None:
            raise ValueError('project_dft requires DFT/ROCIS')
        f, hf, residual = _focks(mf, xp, c, occ, stationarity_tol, dftcis)
        rotation, info = _rocis_pno.select(mf, pno, selection, c, f, hf)
        retained = info['retained']
        checks['pno'] = info
        work = info['workspace_mb']
    for change, count in requests.items():
        spec = space(occ, orbwin, classes, change, limit, lower_space, virtual_count=retained)
        if dftcis is not None and change < 0 and any(k == 'ss' for k, *_ in spec['records']):
            raise NotImplementedError(
                'no DFT/ROCIS parameterization of open-to-open spin flips is known, choose '
                "lower_space='contracted_external' to omit them, closed donors, or ROHF")
        available = spec['ncsf']-int(change == 0)
        if count is not None and count > available:
            raise ValueError(f'only {available} roots for multiplicity {spec["spin"]+1}')
        spec['roots'] = available if count is None else count
        work += _workspace(spec, mf.mol.nao, block_size)
        specs[change] = spec
    if pno is not None and pno.project_dft:
        count = len(next(iter(specs.values()))['active'])-retained
        work += 8.e-6*((4*count+20)*retained**2+6*min(block_size, count)*mf.mol.nao**2)
    work += _root_workspace(specs, interaction)
    if work > limit:
        raise MemoryError(f'ROCIS workspace estimate {work:.1f} MB exceeds max_memory')
    spec = next(iter(specs.values()))
    active = xp.asarray(spec['active'])
    if pno is None:
        f, hf, residual = _focks(mf, xp, c, occ, stationarity_tol, dftcis)
        c = c[:, active]
        if dftcis is not None:
            f = f[:, active[:, None], active]
        hf = hf[:, active[:, None], active]
    else:
        if pno.project_dft:
            terms = _rocis_projection.diagonals(mf, c, f, hf, active[:-retained],
                                                info['virtual'], rotation, block_size)
            for sector in specs.values():
                sector['pno_terms'] = terms
        c, f, hf = _rocis_pno.project(c, active, f, hf, rotation, info)
    checks.update(orbital_residual=residual, workspace_mb=work)
    if dftcis is not None:
        ks = xp.diagonal(f, axis1=1, axis2=2)
        for sector in specs.values():
            sector.update(dftcis=params, hybrid=hybrid, ks_diagonal=ks,
                          lower_exchange=lower_exchange)
        checks.update(dftcis=params, hybrid=hybrid, xc=mf.xc)
    no = sum(k > 0 for k in spec['occupation'])
    eri = interactions(mf, c, no, block_size)
    return c, hf, eri, specs, checks


def _project(f, eri, spec):
    dets, u, labels = spec['basis'] if 'basis' in spec else basis(spec)
    xp = array_module(f)
    u = xp.asarray(u)
    det_h, links = hamiltonian(f, eri, dets, spec['occupation'])
    h = u.T @ det_h @ u
    if 'dftcis' in spec:
        h = _rocis_dft.scale(h, spec, labels, dets, u, f, eri)
        if 'pno_terms' in spec:
            _rocis_projection.correct(h, spec, labels, dets, u)
    if not xp.isfinite(h).all() or not xp.allclose(h, h.T, rtol=0., atol=1.e-9):
        raise RuntimeError('asymmetric or nonfinite ROCIS Hamiltonian')
    info = dict(labels=labels, multiplicity=spec['spin']+1, active=spec['active'],
                dimension=spec['ncsf'], determinant_count=len(dets))
    if spec['change'] < 0:
        info['lower_space'] = spec['lower_space']
        if 'dftcis' in spec:
            info['lower_exchange'] = spec['lower_exchange']
    return .5*(h+h.T), u, dets, links, info


def matrices(mf, *, spin_change=0, lower_space='singles', orbwin=None, classes=None, block_size=32,
             stationarity_tol=1.e-6, max_memory=None, dftcis=None, pno=None,
             lower_exchange='hf'):
    """Return the reference-relative H and orthonormal determinant-by-CSF transform.

    On ROKS pass dftcis='default' or (c1, c2, c3) as in analyze.
    With a CorePNO selection the virtual labels denote rotated slots.
    The pno result supplies the corresponding MO rotation.

    Choose spin_change from -1, 0, 1. The columns of transform follow
    labels. The rows follow determinants, integer masks in active MO order
    with alpha bits first, followed by beta. Both matrices remain on the
    SCF device. See docs/M3_ROCIS.md for configuration and window rules.
    """
    if (not isinstance(spin_change, Integral) or isinstance(spin_change, bool)
            or spin_change not in (-1, 0, 1)):
        raise ValueError('spin_change must be -1, 0 or 1')
    _, f, eri, specs, checks = _prepare(mf, orbwin, classes, {int(spin_change): 0},
                                       block_size, stationarity_tol, max_memory, lower_space,
                                       dftcis=dftcis, pno=pno, lower_exchange=lower_exchange)
    h, u, dets, _, info = _project(f, eri, specs[spin_change])
    return dict(hamiltonian=h, transform=u, determinants=dets, **info, **checks)


def _root_boundary(energy, stop, spin, complete):
    """Include the whole connected group at the cutoff, or reject a split."""
    if stop < len(energy) and float(energy[stop]-energy[stop-1]) < 1.e-8:
        if not complete:
            raise ValueError(f'root selection splits a degenerate multiplet of spin {spin}')
        gaps = np.diff(host(energy[stop-1:]))
        end = np.flatnonzero(gaps >= 1.e-8)
        return stop+int(end[0]) if len(end) else len(energy)
    return stop


def _solve(f, eri, spec, *, interaction=False, complete_multiplets=False):
    xp = array_module(f)
    h, u, dets, links, info = _project(f, eri, spec)
    w, x = xp.linalg.eigh(h)
    n = spec['roots']+int(spec['change'] == 0)
    if interaction:
        n = _root_boundary(w, n, spec['spin']/2, complete_multiplets)
        info.update(requested_roots=spec['roots'], retained_roots=n-int(spec['change'] == 0))
        info['determinants'] = dets
    x, w = x[:, :n], w[:n]
    err = xp.linalg.norm(h @ x-x*w, axis=0)
    orth = float(abs(x.T @ x-xp.eye(n)).max())
    if (not xp.isfinite(err).all() or float(err.max()) > 1.e-8
            or not np.isfinite(orth) or orth > 1.e-9):
        raise RuntimeError('inconsistent ROCIS residual or metric')
    info.update(root_residual=host(err), metric_error=orth)
    return host(w), x, u, links, info


def _properties(mol, c, density, e, point, multipoles, semiclassical, angular_points):
    xp = array_module(c)

    def contract(integrals, odd):
        op = c.T @ xp.asarray(integrals) @ c
        return host(density.reshape(len(e), -1) @ op.reshape(len(op), -1).T)

    def ao(root):
        return c @ density[root] @ c.T

    return ops._properties(mol, e, point, xp, contract, ao, multipoles, semiclassical, angular_points)


def analyze(mf, nroots=None, *, higher=0, lower=0, lower_space='singles', orbwin=None, classes=None,
            block_size=32, stationarity_tol=1.e-6, max_memory=None, origin='charge', multipoles=False,
            semiclassical=False, angular_points=110, dftcis=None, pno=None,
            lower_exchange='hf'):
    """Diagonalize high-spin ROCIS and compute absorption from the mixed ground state.

    Default is ROHF. On ROKS explicitly select dftcis='default' for
    (.18, .20, .40) or pass three coefficients. This high-spin model
    supports S, S+1 and contracted S-1. See docs/M3_ROCIS_DFT.md.

    Supply pno=CorePNO(core=(0,)) for one core MO or use atoms=(0,)
    for a localized absorber. Selection acts within the virtual window.
    On ROKS, CorePNO(..., project_dft=True) keeps the original DFT/ROCIS
    operator in this subspace. See docs/M3_ROCIS_PROJECTION.md.
    See docs/M3_ROCIS_PNO.md for indices, normalization and diagnostics.

    nroots counts reference-spin excited states, excluding the ground
    state. By default return all of them. higher and lower request S+1
    and S-1 roots. For S-1, 'singles' uses all spin couplings of spatial
    singles and can depend on the choice of singly occupied orbitals.
    'complete' includes all occupations of those orbitals at fixed
    external hole and particle limits, restoring rotation invariance.
    'core' requires one hole in the closed donor window and all
    singly occupied orbitals as acceptors only. 'contracted' retains
    one projected spin flip per donor and acceptor pair, with all singly
    occupied orbitals as acceptors. The donors may be open on ROHF.
    'contracted_external' omits flips between open orbitals and is the
    choice for open donors on ROKS, which accepts no other S-1 space.
    On ROKS the exchange weight of closed-to-virtual S-1 states follows
    the HF limit. lower_exchange='published' restores the weight of the
    original paper and ORCA, which contains a sign error.
    Spin-changing energies are signed relative to the
    lowest reference-spin CI root and have no spin-free intensity.

    orbwin is an inclusive zero-based donor and acceptor interval as in
    rohf_cis, or two donor intervals and a common acceptor interval as
    in rocis_rixs. classes optionally selects is, sa, ia, isa and ista for
    the reference-spin calculation. Arrays are returned on the host.
    See docs/M3_ROCIS.md for details, memory and validation limits.
    """
    requests = _requests(nroots, higher, lower)
    if not all(isinstance(k, (bool, np.bool_)) for k in (multipoles, semiclassical)):
        raise ValueError('multipoles and semiclassical must be booleans')
    if semiclassical:
        from pyscf.dft.LebedevGrid import LEBEDEV_NGRID
        rohf_cis._positive(angular_points, 'angular_points', True)
        if angular_points < 6 or angular_points not in LEBEDEV_NGRID:
            raise ValueError('choose a Lebedev angular grid with at least six points')
    point = gauge_origin(mf.mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    c, f, eri, specs, checks = _prepare(mf, orbwin, classes, requests, block_size,
                                       stationarity_tol, max_memory, lower_space, dftcis=dftcis,
                                       pno=pno, lower_exchange=lower_exchange)
    w, x, u, links, info = _solve(f, eri, specs[0])
    e = w[1:]-w[0]
    if min(e) < 1.e-8:
        raise ValueError('degenerate ROCIS initial state, use matrices for the full subspace')
    coeff = u @ x
    density = transition_densities(coeff[:, 0], coeff[:, 1:], links, c.shape[1])
    result = _properties(mf.mol, c, density, e, point, multipoles, semiclassical, angular_points)
    result.update(**info, **checks, ground_shift=w[0], ground_energy=float(mf.e_tot)+w[0],
                  reference_weight=float(x[0, 0]**2), ground_coeff=host(x[:, 0]),
                  coeff=host(x[:, 1:].T), transition_density=host(density))
    for change, name in ((1, 'higher'), (-1, 'lower')):
        if change in specs:
            energies, vectors, _, _, details = _solve(f, eri, specs[change])
            gap = energies-w[0]
            result[name] = dict(energy=gap, energy_ev=gap*ops.HARTREE2EV,
                                coeff=host(vectors.T), **details)
    return result
