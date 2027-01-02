"""TDA and TDHF/TDDFT populations for molecular SCF (G15).

Root numbers start at one. The default uses fixed orbitals. For conventional
RHF/RKS and UHF/UKS references relaxed=True adds the orbital Z-vector.
See docs/M3_EXCITED_POPULATION.md for conventions and independent checks.
"""
from numbers import Integral

import numpy as np

from ._population import array_module, host, real_array, spin_dm

__all__ = ['solve_window', 'densities', 'analyze']


def _scalar_ecp(td):
    mf = td._scf
    if not mf.mol.has_ecp():
        return False
    from .multipole import _check
    _check(mf, allow_ecp=True)
    if getattr(td, 'with_solvent', None) is not None:
        raise NotImplementedError('ECP populations require a vacuum TD reference')
    return True


def solve_window(td, *, occupied=None, virtual=None, pair_mask=None, orbwin=None,
                 solver='auto'):
    """Solve a canonical window for densities and populations.

    Pass a fresh TDA or full X,Y driver. Use zero-based absolute orbital
    lists, optionally permuted, or four inclusive OrbWin bounds. A boolean
    pair_mask selects pairs in list order. Ground orbitals remain complete.
    For UHF and UKS supply an (alpha, beta) pair of lists, masks or
    OrbWin bounds. None selects the full space of that spin.
    All-electron references support vacuum and LR-C-PCM. Scalar ECPs
    require vacuum and are available only for fixed-geometry properties.
    """
    if host(td._scf.mo_occ).ndim == 2:
        from . import _utd_population_window
        return _utd_population_window.solve(td, occupied, virtual, pair_mask, orbwin, solver,
                                             scalar_ecp=_scalar_ecp(td))
    from . import td_window_grad
    return td_window_grad._solve_window(td, occupied, virtual, pair_mask, orbwin, solver,
                                        scalar_ecp=_scalar_ecp(td))


def _window(td, state, relaxed, scalar_ecp):
    """Expand a projected root and retain the actual selection for its adjoint."""
    from ._doubles_window import _SelectedResponse
    from ._frozen_td import _SpinWindowResponse, _WindowResponse

    projected = isinstance(td, (_SelectedResponse, _WindowResponse, _SpinWindowResponse))
    frozen = getattr(td, 'frozen', None)
    # Native fixed-orbital analysis keeps accepting the explicit mask
    # even without a canonical reference or a full-response driver.
    if not projected and (not relaxed or frozen is None or
                          (isinstance(frozen, Integral) and frozen == 0)):
        return td, None, None
    if host(td._scf.mo_occ).ndim == 2:
        if projected:
            from . import _utd_population_window
            return _utd_population_window.lift(td, state, scalar_ecp=scalar_ecp)
        return td, None, None
    from . import td_window_grad
    full, active, w, mask = td_window_grad._lift(td, state, scalar_ecp=scalar_ecp)
    info = dict(occupied=w.occupied, virtual=w.virtual, pair_mask=mask,
                pair_count=int(active.sum()))
    return full, active, info


def _window_response(td, state, active, info, scalar_ecp):
    """Differentiate the parent energy at fixed pair membership."""
    from . import _td_reference, _td_response, td_window_grad

    bare, amps, solvent, _ = _td_reference.prepare(
        td, state, 512, 1.e-6, tda_only=False, fixed=True, scalar_ecp=scalar_ecp)
    info['canonical_residual'] = td_window_grad._canonical(bare._scf, solvent, 1.e-6)
    rotations = td_window_grad._Rotations(active, 1.e-7)
    r = _td_response.quadratic(bare, amps, block_size=512, solvent=solvent, window=rotations)
    info.update(rotations.info)
    return r, solvent


def _root(td, state):
    if not isinstance(state, Integral) or isinstance(state, bool) or state < 1:
        raise ValueError('select a positive, one-based state')
    if td.xy is None or state > len(td.xy):
        raise ValueError('compute the requested TD root first')
    if hasattr(td, '_check_point_reference'):
        td._check_point_reference()
    elif (hasattr(getattr(td, '_scf', None), '_point_model') or
          hasattr(getattr(td, 'with_solvent', None), '_check_point')):
        raise ValueError('use a matched point-potential SCF and TD solver')
    if any('SpinFlip' in c.__name__ or c.__name__.endswith('_SF')
           for c in type(td).__mro__):
        raise NotImplementedError('spin-flip amplitudes require a separate spin convention')
    converged = np.atleast_1d(host(td.converged))
    if (len(converged) not in (1, len(td.xy)) or
            not converged[0 if len(converged) == 1 else state-1]):
        raise ValueError('requested TD root did not converge')
    return td.xy[state-1]


def densities(td, state=1, *, relaxed=False):
    """Spin-resolved real AO densities, shape (2, nao, nao), on the SCF backend.

    'difference' = 'attachment' - 'detachment'. 'unrelaxed' = 'ground' +
    'difference'. 'transition' is the directed ground-to-state density,
    used here for real symmetric operators. The spin-summed transition
    vanishes for restricted M_S=0 triplets. The trace of each total
    attachment/detachment equals 'weight', including Y for full response.
    With relaxed=True, 'relaxed' adds 'orbital_response' to 'unrelaxed'.
    The transition, attachment, detachment and their difference are unchanged.
    LR-C-PCM relaxation uses the static ground-state field and
    the selected TD dielectric without evaluating any nuclear derivatives.
    Vacuum scalar ECPs act on the explicit electrons. No nuclear ECP
    derivatives, core restoration or spin-orbit terms are included.
    For projected roots, 'window' describes the selected
    pairs. Relaxation also differentiates the canonical selection.
    """
    if not isinstance(relaxed, (bool, np.bool_)):
        raise ValueError('relaxed must be boolean')
    scalar_ecp = _scalar_ecp(td)
    td, active, info = _window(td, state, relaxed, scalar_ecp)
    mf = td._scf
    result, c, occ, keep, amplitudes, tda = _fixed(td, state)
    if info is not None:
        result['window'] = info
    xp = array_module(c)
    restricted = len(c) == 1
    if relaxed:
        solvent = None
        if restricted:
            if active is not None:
                r, solvent = _window_response(td, state, active, info, scalar_ecp)
            elif getattr(mf, 'with_solvent', None) is not None:
                from . import _td_reference
                _, r, solvent, _ = _td_reference.solvated_response(td, state)
            else:
                from . import _td_response
                amps = _td_response._amplitudes(td, state, scalar_ecp=scalar_ecp)
                r = _td_response.quadratic(td, amps)
            # Spin-free probes of a singlet or an M_S=0 triplet produce
            # equal alpha and beta corrections.
            z = .5*(r.difference-result['difference'].sum(axis=0))
            correction = xp.stack((z, z))
            orbital_residual, root_residual = r.orbital_residual, r.root_residual
        else:
            from . import _utd_response
            bare, windows = td, None
            if active is not None:
                from . import td_window_grad
                bare, solvent, _ = _utd_response.prepare(td, c, occ, tda, fixed=True)
                info['canonical_residual'] = td_window_grad._canonical(bare._scf, solvent, 1.e-6)
                windows = [td_window_grad._Rotations(mask, 1.e-7) for mask in active]
            elif getattr(mf, 'with_solvent', None) is not None:
                bare, solvent, _ = _utd_response.prepare(td, c, occ, tda)
            correction, orbital_residual, root_residual = _utd_response.correction(
                bare, state, c, occ, keep, amplitudes, tda, result, solvent=solvent,
                scalar_ecp=scalar_ecp, windows=windows)
            if windows is not None:
                info['alpha'], info['beta'] = (w.info for w in windows)
                info['complement_residual'] = max(w.info['complement_residual'] for w in windows)
        if solvent is not None:
            result['cpcm'] = solvent.details(td, result['transition'].sum(axis=0))
        result.update(orbital_response=correction, relaxed=result['unrelaxed']+correction,
                      root_residual=root_residual, orbital_residual=orbital_residual)
    return result


def _fixed(td, state):
    """Fixed-orbital densities, active masks and real spin amplitudes."""
    x, y = _root(td, state)
    mf = td._scf
    xp, ground = spin_dm(mf, None)
    c = real_array(xp, mf.mo_coeff, 'MO coefficients')
    occ = host(mf.mo_occ)
    restricted = c.ndim == 2
    if (c.ndim not in (2, 3) or (not restricted and c.shape[0] != 2)
            or c.shape[-2] != mf.mol.nao or occ.shape != c.shape[:-2]+c.shape[-1:]
            or not np.isin(occ, (0, 2 if restricted else 1)).all()
            or occ.sum() != mf.mol.nelectron):
        raise NotImplementedError('expected integer RHF/RKS or UHF/UKS occupations')
    frozen = getattr(td, 'frozen', None)
    keep = np.ones(occ.shape, dtype=bool)
    if frozen is not None and not (isinstance(frozen, Integral) and frozen == 0):
        if not callable(getattr(td, 'get_frozen_mask', None)):
            raise NotImplementedError('frozen TD amplitudes require an explicit orbital mask')
        keep = host(td.get_frozen_mask())
        if keep.shape != occ.shape or keep.dtype.kind != 'b':
            raise ValueError('invalid frozen-orbital mask')
    if restricted:
        c, occ, keep, x, y = c[None], occ[None], keep[None], (x,), (y,)
    elif y is None or (np.isscalar(y) and y == 0):
        y = (None, None)
    if len(x) != len(c) or len(y) != len(c):
        raise ValueError('expected one amplitude block per spin')
    detach, attach, transition, amplitudes = [], [], [], []
    tda = True
    nx = ny = 0.
    for s in range(len(c)):
        o = c[s][:, (occ[s] > 0) & keep[s]]
        v = c[s][:, (occ[s] == 0) & keep[s]]
        a = real_array(xp, x[s], 'X')
        b = y[s]
        if b is None or (np.isscalar(b) and b == 0):
            b = xp.zeros_like(a)
        else:
            b = real_array(xp, b, 'Y')
            tda = False
        if a.shape != (o.shape[1], v.shape[1]) or b.shape != a.shape:
            raise ValueError('expected occupied-by-virtual X and Y amplitudes')
        nx += float(xp.sum(a*a))
        ny += float(xp.sum(b*b))
        amplitudes.append((a, b))
        detach.append(o @ (a @ a.T + b @ b.T) @ o.T)
        attach.append(v @ (a.T @ a + b.T @ b) @ v.T)
        transition.append(o @ a @ v.T + v @ b.T @ o.T)
    if restricted:
        nx, ny = 2*nx, 2*ny
        detach.append(detach[0])
        attach.append(attach[0])
        transition.append(transition[0] if td.singlet else -transition[0])
    if abs(nx-ny-1.) > 1e-6:
        raise ValueError(f'unexpected X/Y metric norm {nx-ny:.10g}, check TD normalization')
    attachment, detachment = xp.stack(attach), xp.stack(detach)
    difference = attachment-detachment
    result = dict(state=int(state), backend='cpu' if xp is np else 'gpu', weight=nx+ny,
                  ground=ground, transition=xp.stack(transition), difference=difference,
                  unrelaxed=ground+difference, attachment=attachment, detachment=detachment)
    return result, c, occ, keep, amplitudes, tda


def _real_space(mol, stack, xp, grids, level, block_size, proatoms, *, scalar_ecp=False):
    from . import stockholder
    stockholder._check_basis(mol, allow_ecp=scalar_ecp)
    coords, weights = stockholder._grid(mol, grids, level, xp, diffuse=scalar_ecp)
    model, partition = stockholder._hirshfeld_weights(mol, xp.asarray(mol.atom_coords()),
                                                     proatoms, xp)
    eval_ao = stockholder._ao_evaluator(xp)
    out = xp.zeros((len(stack), mol.natm))
    for b in stockholder._blocks(len(coords), block_size):
        ao = eval_ao(mol, coords[b])
        w = partition(ao, coords[b]) * weights[b]
        rho = xp.stack([xp.einsum('gi,gi->g', ao @ dm, ao) for dm in stack])
        out += rho @ w.T
    return out, model


def _methods(methods, block_size):
    methods = (methods,) if isinstance(methods, str) else tuple(methods)
    if not methods or not set(methods) <= {'mulliken', 'lowdin', 'hirshfeld'}:
        raise ValueError("choose 'mulliken', 'lowdin' and/or 'hirshfeld'")
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    return methods


def _partitions(mol, stack, xp, methods, overlap, grids, level, block_size, proatoms,
                root=None, *, scalar_ecp=False):
    """Apply identical atomic weights to a stack of symmetric AO densities."""
    if set(methods) & {'mulliken', 'lowdin'}:
        s = xp.asarray(overlap())
        slices = mol.aoslice_by_atom()
        atoms = np.repeat(np.arange(mol.natm), slices[:, 3]-slices[:, 2])
        by_atom = xp.asarray(atoms[:, None] == np.arange(mol.natm), dtype=xp.float64)
    for method in methods:
        model = None
        if method == 'mulliken':
            pops = xp.einsum('bij,ij->bi', stack, s) @ by_atom
        elif method == 'lowdin':
            if root is None:
                e, v = xp.linalg.eigh(s)
                if float(e.min()) <= 1e-12:
                    raise ValueError('linearly dependent AO basis')
                root = (v*xp.sqrt(e)) @ v.T
            pops = xp.einsum('bij,ij->bi', root @ stack, root) @ by_atom
        else:
            pops, model = _real_space(mol, stack, xp, grids, level, block_size, proatoms,
                                      scalar_ecp=scalar_ecp)
        yield method, host(pops), model


def analyze(td, state=1, *, methods=('mulliken', 'lowdin'), grids=None, level=3,
            proatoms='auto', block_size=32768, relaxed=False):
    """Atomic populations of a one-based root, returned as small NumPy arrays.

    With relaxed=True, charges and spin include orbital_response_charges
    and orbital_response_spin. The default uses the unrelaxed state.
    delta_charges and delta_spin are excited minus ground. Attachment,
    detachment and transition are electronic populations. Their signed
    spin partners use the alpha-minus-beta convention. Only the transition
    terms change sign on reversing the phase of a TD eigenvector.
    With a scalar ECP the charges use the effective nuclear charges.
    Hirshfeld populations can use 'orca7' or 'valence_hf' pro-atoms.
    """
    methods = _methods(methods, block_size)
    data = densities(td, state, relaxed=relaxed)
    if data['backend'] == 'gpu':
        import cupy as xp
    else:
        xp = np
    mol = td._scf.mol
    z = mol.atom_charges()
    # Symmetrize the transition operator for the Mulliken split. Its
    # antisymmetric part vanishes for any real local multiplicative probe.
    stack = xp.concatenate([data[k] for k in ('ground', 'attachment', 'detachment', 'transition')])
    stack[-2:] = (stack[-2:]+stack[-2:].transpose(0, 2, 1))*.5
    if relaxed:
        stack = xp.concatenate((stack, data['orbital_response']))
    out = dict(state=data['state'], backend=data['backend'], weight=data['weight'],
               density='relaxed' if relaxed else 'unrelaxed')
    if 'window' in data:
        out['window'] = data['window']
    if relaxed:
        out.update(root_residual=data['root_residual'], orbital_residual=data['orbital_residual'])
        if 'cpcm' in data:
            out['cpcm'] = data['cpcm']
    for method, pops, model in _partitions(mol, stack, xp, methods, td._scf.get_ovlp,
                                            grids, level, block_size, proatoms,
                                            scalar_ecp=mol.has_ecp()):
        p = pops.reshape(-1, 2, mol.natm)
        n, a, d, t = p[:4].sum(axis=1)
        spin, sa, sd, st = p[:4, 0]-p[:4, 1]
        out[method] = dict(charges=z-n+d-a, spin=spin+sa-sd,
                           ground_charges=z-n, ground_spin=spin,
                           delta_charges=d-a, delta_spin=sa-sd,
                           attachment=a, detachment=d, transition=t,
                           attachment_spin=sa, detachment_spin=sd, transition_spin=st)
        if relaxed:
            dq = -p[4].sum(axis=0)
            ds = p[4, 0]-p[4, 1]
            out[method]['orbital_response_charges'] = dq
            out[method]['orbital_response_spin'] = ds
            out[method]['charges'] += dq
            out[method]['delta_charges'] += dq
            out[method]['spin'] += ds
            out[method]['delta_spin'] += ds
        if method == 'hirshfeld':
            out[method]['proatoms'] = model
    return out
