"""Analytic gradients of the selected sTDA and sTD-DFT Hamiltonians.

The input is a converged RHF/RKS or UHF/UKS reference. Energies and
derivatives are in Hartree and Hartree/bohr. See docs/M6_STDA_GRAD.md.
"""
from numbers import Integral

import numpy as np

from . import _stda_adjoint, _td_response, _utd_response, stda, triplet_grad, utd_cpcm
from ._nuclear_response import _origin
from ._population import host

__all__ = ['analyze', 'kernel']


def _check_scf(mf, mol, xp, occ, energy, coeff, canonical_tol):
    if any(c.shape != (mol.nao, mol.nao) for c in coeff):
        raise NotImplementedError('the SCF orbital basis must be complete')
    if not np.isfinite(energy).all() or not np.isfinite(float(mf.e_tot)):
        raise ValueError('nonfinite reference energies')
    s = xp.asarray(mol.intor_symmetric('int1e_ovlp'))
    fock = xp.asarray(mf.get_fock()).reshape(len(occ), mol.nao, mol.nao)
    residual = []
    for c, f, e in zip(coeff, fock, energy):
        norm = float(abs(c.T @ s @ c-xp.eye(len(e))).max())
        if not np.isfinite(norm) or norm > 1.e-8:
            raise ValueError('reference orbitals must be orthonormal')
        residual.append(float(abs(c.T @ f @ c-xp.diag(xp.asarray(e))).max()))
    residual = float(np.max(residual))
    if not np.isfinite(residual) or residual > canonical_tol:
        raise ValueError(f'canonical SCF orbitals required (Fock residual {residual:.3g} Eh)')
    return s, residual


def _selection(record, occ, energy, pt_shift, selection_tol, denom_tol):
    """Distance in Hartree to each discrete decision in the forward solver."""
    xp = record['integrals'].xp
    window = record['window']
    lumo, homo = energy[occ == 0].min(), energy[occ > 0].max()
    dist = np.where(occ > 0, energy-lumo+window, homo+window-energy)
    margins = {'mo_window': float(np.min(abs(dist)))}
    diagonal = record['diagonal']
    for k in ('ethresh', 'ptlimit'):
        margins[k] = min(float(abs(d-record[k]).min()) for d in diagonal if d.size)
    candidates = record['candidates']
    scores = record['scores']
    margins['pthresh'] = float(abs(scores-record['pthresh']).min()) if scores.size else np.inf
    denom = np.inf
    if scores.size:
        dp = stda._concat(diagonal, record['primary'], xp)
        dr = stda._concat(diagonal, candidates, xp)
        denom = float(dr.min()-dp.max())
        if not np.isfinite(denom) or denom <= denom_tol:
            raise ValueError(f'PT2 denominator too small ({denom:.3g} Eh)')
    for name, margin in margins.items():
        if np.isnan(margin) or margin <= selection_tol:
            raise ValueError(f'configuration selection at the {name} boundary ({margin:.3g} Eh)')
    weak = []
    start = 0
    for i, a in candidates:
        mask = scores[start:start+len(i)] <= record['pthresh']
        weak.append((i[mask], a[mask]))
        start += len(i)
    count = sum(len(i) for i, a in weak)
    return (weak if pt_shift and count else None), dict(selection_margins=margins, min_denominator=denom,
                                                       nweak=count, ncandidates=len(scores))


def _state(a, b, state, min_gap, xp):
    """Resolve the next root too, even when the user requests only the first."""
    if state > len(a):
        raise ValueError(f'only {len(a)} configurations were selected')
    e, u, v = stda._diagonalize(a, b, b is None, min(state+1, len(a)), xp, 1.e-8)
    w = float(e[state-1])
    gap = min(w-float(e[state-2]) if state > 1 else w,
              float(e[state])-w if state < len(e) else np.inf)
    if gap <= min_gap:
        raise ValueError(f'isolated root required (gap {gap:.3g} Eh)')
    x = u[:, state-1]
    y = v[:, state-1] if v is not None else xp.zeros_like(x)
    norm = float(x @ x-y @ y)
    if not np.isfinite(norm) or abs(norm-1.) > 1.e-8:
        raise RuntimeError(f'invalid root norm {norm:.9g}')
    r = a @ x-w*x
    if b is not None:
        r = xp.concatenate((r+b @ y, b @ x+a @ y+w*y))
    return w, x, y, dict(root_residual=float(xp.linalg.norm(r)), root_gap=gap, root_norm=norm)


def _static_field(mf, xp, max_memory):
    """Differentiate only the self-consistent static surface polarization."""
    from . import _tda_cpcm

    if xp is np:
        from pyscf.solvent.pcm import PCM
    else:
        from gpu4pyscf.solvent.pcm import PCM
    pcm = mf.with_solvent
    if pcm.method.upper() == 'COSMO':
        # stda._solvent has checked geometry, SCF provenance, frozen flag
        # and the different (epsilon-1)/(epsilon+1/2) prefactor. COSMO
        # shares the conductor matrix and integral derivatives with C-PCM.
        method = pcm.surface_discretization_method.upper()
        if (type(pcm) is not PCM or method not in ('SWIG', 'ISWIG')
                or getattr(pcm, 'lowmem_intermediate_storage', False)):
            raise NotImplementedError('requires standard COSMO with a stored SWIG or ISWIG surface')
        if ('R_sw_J' in pcm.surface) != (method == 'SWIG'):
            raise ValueError('stale COSMO surface')
        scale = float(pcm._intermediates['f_epsilon'])
    else:
        scale = _tda_cpcm._check(pcm, mf.mol, PCM)
    # The simplified matrix has no transition reaction field.
    field = _tda_cpcm.Field(pcm, scale, 0., False)
    work = field.workspace(False)
    if work > (mf.max_memory if max_memory is None else max_memory):
        raise MemoryError('estimated surface derivative workspace exceeds max_memory')
    if xp is not np:
        from . import _tda_gpu
        _tda_gpu.check_memory(work)
    field.build()
    field.check_ground(mf)
    return field


def _relax(mf, xp, spins, s, metric, tol, max_cycle, solvent):
    """One coupled orbital adjoint on the complete reference, independent of spin of the root."""
    restricted = len(spins) == 1
    count = 2. if restricted else 1.
    ground = xp.stack([count*p.o @ p.o.T for p in spins])
    diff = xp.stack([p.difference for p in spins])
    if restricted:
        response = _td_response._charge_response(mf, solvent)
        field = response(diff[0])[None]
    else:
        bare = mf.gen_response(hermi=1)

        def response(dm):
            value = bare(dm)
            if solvent is not None:
                value = value+solvent.response(dm.sum(axis=0))
            return value

        field = response(diff)
    rhs = []
    for p, f in zip(spins, field):
        n = p.o.shape[1]
        rhs.append(p.t[n:, :n]-p.t[:n, n:].T + 2*count*p.v.T @ f @ p.o)
    if restricted:
        p = spins[0]
        z, vz, residual = _td_response._relax(response, p.o, p.v, p.gap, rhs[0], tol, max_cycle, xp)
        dz = p.v @ z @ p.o.T
        diff[0] += .5*(dz+dz.T)
        field[0] += .5*vz
    else:
        dz, residual = _utd_response._coupled(response, [p.o for p in spins], [p.v for p in spins],
                                               [p.gap for p in spins], rhs, xp, tol, max_cycle)
        diff += dz
        field += response(dz)
    # Explicit Loewdin response has the opposite sign to the Pulay density.
    w = -metric
    for p, f, d0, d in zip(spins, field, ground, diff):
        w += p.c @ (.5*p.t) @ p.c.T
        w += (p.c*p.e) @ p.c.T @ s @ (d0+d)
        w += p.c @ p.c.T @ f @ d0
    trace = float(abs((diff*s).sum(axis=(1, 2))).max())
    if not np.isfinite(trace) or trace > 1.e-7:
        raise RuntimeError('relaxed difference density changes electron count')
    if restricted:
        ground, diff = ground[0], diff[0]
    return ground, diff, .5*(w+w.T), residual


def analyze(mf, state=1, *, hardness=None, tda=True, singlet=True, ethresh=10., pthresh=1.e-4,
            ptlimit=None, pt_shift=True, mo_window=None, parameters=None, block_size=256,
            max_memory=None, solvent=None, grid_response=True, grid_block=512, tol=1.e-10, max_cycle=80,
            min_gap=1.e-6, gap_tol=1.e-7, selection_tol=1.e-9, denom_tol=1.e-7, canonical_tol=1.e-6):
    """Return the analytic gradient and force of an isolated, one-based root.

    Selection, hardness, parameters and energy units follow stda.matrices.
    Pass ethresh=np.inf for all singles. The state can be above ethresh.
    The gradient includes SCF and excitation contributions. The latter
    differentiates the locally fixed choice of primary and added pairs
    including the shifts from discarded pairs when pt_shift is true.
    For C-PCM or COSMO pass solvent='orbitals'. Differentiate the static
    SCF polarization with the moving cavity, without a transition field.

    min_gap protects the root, gap_tol protects inequivalent orbital
    rotations, selection_tol protects screening decisions, denom_tol
    protects PT2 and canonical_tol checks the SCF Fock matrix, all in Eh.
    grid_response=False fixes KS quadrature. Density and difference are
    AO matrices on the SCF device, spin summed for restricted references
    and stacked by spin otherwise. Nuclear quantities are NumPy arrays.
    """
    for name, value in (('state', state), ('grid_block', grid_block), ('max_cycle', max_cycle)):
        if not isinstance(value, Integral) or isinstance(value, bool) or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    for name, value in (('tol', tol), ('min_gap', min_gap), ('gap_tol', gap_tol),
                        ('selection_tol', selection_tol), ('denom_tol', denom_tol),
                        ('canonical_tol', canonical_tol)):
        if not np.isfinite(stda._positive(value, name)):
            raise ValueError(f'{name} must be finite')
    if not isinstance(grid_response, (bool, np.bool_)):
        raise ValueError('grid_response must be boolean')
    mol, xp, restricted, occ, energy, coeff = stda._reference(mf)
    # Check the cached SCF field before get_fock can update it.
    stda._solvent(mf, solvent)
    bare = mf.undo_solvent() if solvent is not None else mf
    td = bare.TDA()
    _td_response._check_environment(td)
    kind, exchange = _td_response._functional(mf)
    s, scf_res = _check_scf(mf, mol, xp, occ, energy, coeff, canonical_tol)
    record = {}
    a, b, _, index, info = stda._build(mf, hardness, tda, singlet, ethresh, pthresh, ptlimit,
                                       pt_shift, mo_window, parameters, block_size, max_memory,
                                       solvent, record=record)
    weak, selection = _selection(record, occ, energy, pt_shift, selection_tol, denom_tol)
    omega, x, y, root = _state(a, b, state, min_gap, xp)
    del a, b
    spins, metric, gamma, rotations = _stda_adjoint.build(
        mol, s, coeff, occ, energy, index, x, y, record, info['parameters'], weak, gap_tol)
    del record
    field = _static_field(mf, xp, max_memory) if solvent is not None else None
    d0, diff, w, res = _relax(bare, xp, spins, s, metric, tol, max_cycle, field)
    if len(mol._ecpbas):
        # Evaluate the conventional HF/KS terms with effective charges.
        # Keep both ground and total ECP derivatives on one contraction
        # convention across CPU and GPU. The input SCF remains intact.
        from pyscf import lib
        from ._scalar_ecp import _without_ecp, ecp_derivative_generator
        ecp = ecp_derivative_generator(mol)
        bare = lib.view(bare, type(bare))
        bare.mol = _without_ecp(mol)
        if kind and xp is not np:
            # GPU4PySCF caches the original Mole by identity. Build the
            # temporary view's AO evaluator without replacing the SCF cache.
            bare._numint = lib.view(bare._numint, type(bare._numint))
            bare._numint.build(bare.mol, bare.grids.coords)
        td = bare.TDA()
    # No exact TD transition-density term. The model's charge contractions
    # enter through the orbital source, metric and gamma derivatives.
    zero = xp.zeros_like(d0)
    if restricted:
        td.singlet = singlet
        r = _td_response.Response(d0, diff, zero, zero, w, res, root['root_residual'],
                                  kind, exchange, omega, tda)
        grad, grid = triplet_grad._contract(td, r, grid_block, grid_response)
    else:
        grad, grid = utd_cpcm._contract(td, d0, diff, zero, w, grid_block, grid_response)
    grad += gamma
    with _origin(mol):
        g = bare.nuc_grad_method()
        if kind:
            g.grid_response = grid_response
            if grid_response and xp is np and len(mol._ecpbas):
                from ._ecp_grid import response_grid
                g.grids = response_grid(mf.grids)
        ground = host(g.kernel())
    if len(mol._ecpbas):
        dms = np.stack((host(d0), host(d0+diff)))
        if not restricted:
            dms = dms.sum(axis=1)
        for i in range(mol.natm):
            g0, ge = np.einsum('xij,kji->kx', ecp(i), dms)
            ground[i] += g0
            grad[i] += ge
    if field is not None:
        d, r = (d0, diff) if restricted else (d0.sum(axis=0), diff.sum(axis=0))
        terms = field.first(d, r, xp.zeros_like(d), components=True, split=True)
        grad += terms['gradient']
        ground += terms['ground_gradient']
        terms.update(surface_method=field.method, point_potential=field.point, factor=field.static)
        info.update(surface=terms, surface_workspace_mb=field.workspace(False))
    if not (np.isfinite(grad).all() and np.isfinite(ground).all()):
        raise RuntimeError('nonfinite nuclear gradient')
    return dict(gradient=grad, force=-grad, ground_gradient=ground, excitation_gradient=grad-ground,
                gamma_gradient=gamma, grid_gradient=grid, state=int(state), tda=bool(tda),
                energy=float(mf.e_tot)+omega, excitation=omega, density=d0+diff, difference=diff,
                backend='cpu' if xp is np else 'gpu', orbital_residual=res, scf_residual=scf_res,
                **info, **root, **selection, **rotations)


def kernel(mf, state=1, **kwargs):
    """Return the total gradient in Eh/bohr, with shape (natm, 3)."""
    return analyze(mf, state, **kwargs)['gradient']
