"""State-checked central differences for molecular CSF-ROPT2 energies."""
from numbers import Integral
import warnings

import numpy as np
from pyscf import fci, gto

from . import csf_rohf
from ._population import array_module, host


def _cached_scf(mf, xp):
    """Use two exact Coulomb/exchange matrices only during SCF at one point."""
    mol = mf.mol
    if ('get_jk' in vars(mf)
            or not type(mf).__module__.startswith(('pyscf.scf.', 'gpu4pyscf.scf.'))
            or getattr(mf, 'with_df', None) is not None):
        raise ValueError('cache_jk requires a plain molecular HF reference')
    n = mol.nao
    m = n*(n+1)//2
    size = 16*m*m
    if size > 64*2**20 or 2*size > mf.max_memory*1.e6:
        raise MemoryError('cache_jk exceeds 64 MiB or max_memory, disable cache_jk')

    # Ordered lower AO pairs. For a real symmetric D, the effective K
    # kernel in this basis is [(pr|qs)+(ps|qr)]/2. Give diagonal pairs
    # weight one and off-diagonal pairs weight two for both J and K.
    p, q = np.tril_indices(n)
    pair = np.empty((n, n), dtype=np.int32)
    pair[p, q] = pair[q, p] = np.arange(m)
    jk = np.empty((2*m, m))
    jk[:m] = mol.intor('int2e', aosym='s4')
    for first in range(0, m, 32):
        rows = slice(first, first+32)
        r, s = p[rows, None], q[rows, None]
        jk[m+first:m+first+32] = .5*(jk[pair[r, p], pair[s, q]] + jk[pair[r, q], pair[s, p]])
    packed = xp.asarray(jk)
    weight = xp.asarray(np.where(p == q, 1., 2.))
    p, q = xp.asarray(p), xp.asarray(q)
    j, k = xp.asarray(pair), xp.asarray(pair+m)

    def get_jk(geometry, dm, hermi=1):
        if geometry is not mol or hermi != 1:
            raise ValueError('cached J/K requires symmetric densities at the same geometry')
        values = (dm[..., p, q]*weight) @ packed.T
        return values[..., j], values[..., k]

    cached = mf.copy()
    cached.get_jk = get_jk
    return cached


def _guess(c, cross, s):
    """Project the central orbitals into the displaced AO span, then Löwdin."""
    x = np.linalg.solve(s, cross.T @ c)
    eig, u = np.linalg.eigh(x.T @ s @ x)
    if eig[0] <= 1.e-12:
        raise ValueError('singular projected orbital overlap')
    return x @ ((u/np.sqrt(eig)) @ u.T)


def _align(c, trial, cross, shells, tol):
    """Orthogonal Procrustes within each equal-sign open shell only."""
    out = trial.copy()
    values = []
    for shell in shells:
        m = c[:, shell].T @ cross @ trial[:, shell]
        left, singular, right = np.linalg.svd(m)
        values.append(float(singular[-1]))
        if singular[-1] < tol:
            raise ValueError(f'open shell {len(values)} overlap {singular[-1]:.6g} below {tol}')
        out[:, shell] = trial[:, shell] @ (right.T @ left.T)
    return out, tuple(values)


def _overlap(m, closed, nelec, reference, trial):
    """Exact determinant overlap, factoring the doubly occupied rows twice."""
    cc = m[:closed, :closed]
    active = m[closed:, closed:]
    if closed:
        active = active-m[closed:, :closed] @ np.linalg.solve(cc, m[:closed, closed:])
    ci = fci.addons.overlap(reference, trial, len(active), nelec, s=active)
    return float(np.linalg.det(cc)**2*ci)


def _state(out, u):
    """Return a normalized CISD eigenstate or reference plus CEPA correction."""
    if out['internal'] == 'cisd':
        return out['cisd_ci']
    x = u+out['cepa0_first_order']
    return x/np.linalg.norm(x)


def _isolated(out, tol):
    """Reject near poles, ambiguous choices and non-isolated selected states."""
    if not np.isfinite(out['e_tot']):
        raise ValueError('nonfinite CSF-ROPT2 energy')
    if out['frozen_gap'] <= tol:
        raise ValueError('near-degenerate frozen/active closed-shell split')
    if min(out['abs_gaps'].values()) <= tol:
        raise ValueError('near-zero external denominator')
    if out['internal'] == 'cepa0':
        gap = out['cepa0_min_abs_gap']
        if gap <= tol:
            raise ValueError('near-zero CEPA(0) denominator')
        return gap
    root, energy = out['cisd_root'], out['cisd_energies']
    gap = float(np.abs(np.delete(energy, root)-energy[root]).min(initial=np.inf))
    if gap <= tol:
        raise ValueError('near-degenerate CISD root')
    if not (out['cisd_fallback_used'] or out.get('cisd_fixed')) and len(energy) > 1:
        other = np.delete(out['cisd_weights'], root).max()
        if out['cisd_weight']-other <= 1.e-10:
            raise ValueError('ambiguous CISD reference weight')
    return gap


def _same_branch(center, point):
    if point['negative_gaps'] != center['negative_gaps']:
        raise ValueError('external denominator sign count changed')
    if point['dimensions'] != center['dimensions']:
        raise ValueError('external projection rank changed')
    method = center['internal']
    if point[method+'_dimension'] != center[method+'_dimension']:
        raise ValueError('internal projection rank changed')
    if method == 'cepa0':
        if (np.count_nonzero(point['cepa0_denominators'] < 0.)
                != np.count_nonzero(center['cepa0_denominators'] < 0.)):
            raise ValueError('CEPA(0) denominator sign count changed')
    elif (point['cisd_root'] != center['cisd_root']
          or point['cisd_fallback_used'] != center['cisd_fallback_used']):
        raise ValueError('CISD root or fallback selection changed')


def numerical_gradient(mf, reference, *, step=.005, order=4, atmlst=None,
                       conv_tol_grad=1.e-10, max_cycle=500, min_overlap=.95,
                       root_gap_tol=1.e-6, cache_jk=False, return_info=False, **options):
    """Numerical derivative of a stationary CSF-ROPT2 energy in Eh/bohr.

    Each displaced CSF-ROHF is optimized from the projected central
    orbitals. ``step`` is in bohr. Central differences use ``order=2`` or
    ``4``. ``atmlst`` selects zero-based atoms, preserving the requested
    order. Remaining options are passed unchanged to ``csf_ropt2.kernel``.
    ``cisd_root`` fixes an energy-ordered root index on the entire stencil.
    The weight threshold, gap and many-electron overlap tests still apply.

    ``min_overlap`` applies to the singular values of matched orbital
    subspaces and the absolute many-electron overlap. ``root_gap_tol``
    in Eh guards selected CISD eigenvalues, frozen-core boundaries and
    perturbative poles. Rank changes, branch changes and unconverged
    points raise before any derivative is returned.

    ``cache_jk=True`` builds exact AO Coulomb and exchange matrices
    once per displaced SCF for small plain HF references. The cache is
    limited to 64 MiB. Each energy and stationary point is still checked
    with the original mean-field J/K implementation.

    ``return_info=True`` returns a dictionary containing ``gradient``,
    its reference, internal and external components, all eight class
    gradients, the central result and per-displacement diagnostics.
    """
    from .csf_ropt2 import kernel

    if not isinstance(cache_jk, bool):
        raise ValueError('cache_jk must be a boolean')
    if order not in (2, 4) or not 0. < step < np.inf:
        raise ValueError('expected order 2 or 4 and positive finite step in bohr')
    if not 0. < min_overlap <= 1. or not 0. < root_gap_tol < np.inf:
        raise ValueError('invalid min_overlap or root_gap_tol')
    if (not 0. < conv_tol_grad < np.inf or not isinstance(max_cycle, Integral)
            or isinstance(max_cycle, bool) or max_cycle < 1):
        raise ValueError('invalid SCF convergence controls')
    mol = mf.mol
    atoms = tuple(range(mol.natm) if atmlst is None else atmlst)
    invalid = any(not isinstance(i, Integral) or isinstance(i, bool)
                  or not 0 <= i < mol.natm for i in atoms)
    if not atoms or invalid or len(set(atoms)) != len(atoms):
        raise ValueError('atmlst must contain distinct atom indices')
    if getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('X2C CSF-ROPT2 numerical gradient')

    center = kernel(mf, reference, **options)
    _isolated(center, root_gap_tol)
    pattern = reference['csf']
    n = len(pattern)
    closed = (mol.nelectron-n)//2
    frozen = options.get('nfrozen', 0)
    nelec = (pattern.count('+'), pattern.count('-'))
    c = host(center['mo_coeff'])
    xp = array_module(center['mo_coeff'])
    edges = np.cumsum([closed, *(k for k, _ in csf_rohf.coupling(pattern)[0])])
    shells = [slice(i, j) for i, j in zip(edges, edges[1:])]
    u = csf_rohf.ci_vector(pattern)
    state = _state(center, u)
    xyz = mol.atom_coords()
    samples = []
    labels = tuple(center['e_class'])

    def energy(atom, axis, delta):
        coords = xyz.copy()
        coords[atom, axis] += delta
        moved = mol.set_geom_(coords, unit='Bohr', symmetry=False, inplace=False)
        moved.symmetry = False
        trial = mf.copy().reset(moved)
        trial.chkfile = None
        cross = gto.intor_cross('int1e_ovlp', mol, moved)
        guess = _guess(c, cross, host(trial.get_ovlp()))
        result = csf_rohf.scf(_cached_scf(trial, xp) if cache_jk else trial, pattern,
                              mo_coeff=xp.asarray(guess), update='rotate', conv_tol=1.e-12,
                              conv_tol_grad=conv_tol_grad, max_cycle=max_cycle)
        aligned, shell = _align(c, host(result['mo_coeff']), cross, shells, min_overlap)
        # Report a requested fallback at the center only. Any change
        # of the fallback flag on the stencil is an error below.
        with warnings.catch_warnings():
            if center.get('cisd_fallback_used'):
                warnings.filterwarnings('ignore', message='CISD reference weight .* below',
                                        category=RuntimeWarning)
            point = kernel(trial, dict(result, mo_coeff=xp.asarray(aligned)), **options)
        if cache_jk and point['residual'] > conv_tol_grad:
            raise ValueError('orbital residual exceeds conv_tol_grad with the original J/K')
        gap = _isolated(point, root_gap_tol)
        _same_branch(center, point)
        m = c[:, :closed+n].T @ cross @ host(point['mo_coeff'])[:, :closed+n]
        lowest = min(shell)
        for first, last in ((0, frozen), (frozen, closed)):
            if first < last:
                block = m[first:last, first:last]
                lowest = min(lowest, float(np.linalg.svd(block, compute_uv=False)[-1]))
        if lowest < min_overlap:
            raise ValueError(f'closed-shell overlap {lowest:.6g} below {min_overlap}')
        overlap = _overlap(m, closed, nelec, state, _state(point, u))
        if not abs(overlap) >= min_overlap:
            raise ValueError(f'many-electron overlap {overlap:.6g} below {min_overlap}')
        max_root = int(point['cisd_weights'].argmax()) if point['internal'] == 'cisd' else None
        samples.append(dict(atom=int(atom), axis=axis, delta=delta, cycles=result['cycles'],
                            residual=point['residual'], shell_overlaps=shell,
                            orbital_overlap=lowest, state_overlap=overlap, internal_gap=gap,
                            min_abs_gap=min(point['abs_gaps'].values()), e_tot=point['e_tot'],
                            root=point.get('cisd_root'), weight=point.get('cisd_weight'),
                            max_weight_root=max_root))
        return np.array([point['e_tot'], point['e_ref'], point['e_internal'], point['e_ext'],
                         *(point['e_class'][key] for key in labels)])

    def displaced(atom, axis, delta):
        try:
            return energy(atom, axis, delta)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as err:
            label = f'atom {atom}, axis {"xyz"[axis]}, displacement {delta:+.7g} bohr'
            raise RuntimeError(f'CSF-ROPT2 at {label}: {err}') from err

    result = np.empty((4+len(labels), len(atoms), 3))
    second = np.empty((len(atoms), 3))
    for i, atom in enumerate(atoms):
        for axis in range(3):
            d = (displaced(atom, axis, step)-displaced(atom, axis, -step))/(2*step)
            second[i, axis] = d[0]
            if order == 4:
                outer = (displaced(atom, axis, 2*step)-displaced(atom, axis, -2*step))/(4*step)
                d = (4*d-outer)/3
            result[:, i, axis] = d
    if not return_info:
        return result[0]
    return dict(gradient=result[0], reference_gradient=result[1], internal_gradient=result[2],
                external_gradient=result[3], class_gradients=dict(zip(labels, result[4:])),
                atoms=atoms, step=step, order=order, samples=samples, center=center,
                min_overlap=min(min(x['orbital_overlap'], abs(x['state_overlap']))
                                for x in samples),
                max_residual=max(x['residual'] for x in samples),
                second_order_gradient=second)
