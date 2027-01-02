"""Real-space Hirshfeld and MBIS populations and atom-centered moments.

The molecular AO density is evaluated once, on its native NumPy or CuPy
backend. Hirshfeld uses ORCA 7 calibrated radial profiles for H–Db and Mt–Cn
or explicit spherical HF atoms. MBIS fits normalized Slater shells to the total
density, with identical stockholder weights for the two spin channels.
See docs/M3_POPULATION.md for conventions and checks.
"""
from itertools import combinations_with_replacement, permutations
from numbers import Integral
import warnings

import numpy as np
from pyscf.data.elements import CONFIGURATION

from ._population import host, spin_dm

__all__ = ['analyze', 'hirshfeld', 'mbis']


def _check_basis(mol, *, allow_ecp=False):
    z = mol.atom_charges()
    if ((mol.has_ecp() and not allow_ecp) or mol.cart or getattr(mol, '_pseudo', None)
            or z.dtype.kind not in 'iu'
            or np.any(z <= 0) or np.any(z >= len(CONFIGURATION))):
        mode = 'molecular' if allow_ecp else 'all-electron'
        raise NotImplementedError(f'requires {mode} spherical bases without ghosts or GTH pseudopotentials')
    return z


def _ao_evaluator(xp):
    if xp is np:
        from pyscf.dft.numint import eval_ao
    else:
        from gpu4pyscf.dft.numint import eval_ao
    return eval_ao


def _grid(mol, grids, level, xp, *, diffuse=False):
    if grids is None:
        from pyscf.dft import radi
        from pyscf.dft.gen_grid import Grids
        grids = Grids(mol)
        grids.level = level
        # PySCF's tabulated Treutler scales stop before the end of period
        # seven. Use a single element-independent rule for the whole grid
        # in that case. Never modify a supplied grid or global parameters.
        scales = getattr(radi, '_treutler_ahlrichs_xi', None)
        if scales is not None and any(mol.atom_charge(i)+mol.atom_nelec_core(i) >= len(scales)
                                      for i in range(mol.natm)):
            # Resolving the overlap of a compact core and diffuse ligands
            # without tabulated radius corrections needs a finer product.
            grids.level = min(level+2, 9)
            grids.radi_method = radi.gauss_chebyshev
            grids.prune = grids.radii_adjust = None
        elif diffuse:
            # Charge derivatives multiplied by r and r² can carry more
            # weight than the ground state in the outer radial shells.
            grids.radi_method = radi.gauss_chebyshev
        grids.build(with_non0tab=False)
    if grids.coords is None or grids.weights is None:
        raise ValueError('build the supplied quadrature grid first')
    coords = xp.asarray(grids.coords, dtype=xp.float64)
    weights = xp.asarray(grids.weights, dtype=xp.float64)
    if (weights.ndim != 1 or not len(weights) or coords.shape != (len(weights), 3)
            or not bool(xp.isfinite(coords).all() & xp.isfinite(weights).all())):
        raise ValueError('expected finite grid coordinates (n,3) and weights (n,)')
    return coords, weights


def _hf_atoms(mol, xp):
    from pyscf import gto
    from pyscf.scf.atom_hf import AtomHF1e, AtomSphAverageRHF
    refs = {}
    atoms = []
    for i, (_, _, start, stop) in enumerate(mol.aoslice_by_atom()):
        symbol, element, z = mol.atom_symbol(i), mol.atom_pure_symbol(i), mol.atom_charge(i)
        key = symbol if symbol in mol._basis else element
        if key not in refs:
            atom = gto.M(atom=[(element, (0., 0., 0.))], basis=mol._basis[key],
                         spin=int(z % 2), verbose=0)
            solver = AtomHF1e(atom) if z == 1 else AtomSphAverageRHF(atom)
            # Use neutral ground-state occupations (e.g. Fe 3d6 4s2), not
            # the default restricted-atom configuration used for SAD guesses.
            solver.atomic_configuration = CONFIGURATION
            solver.kernel()
            if not solver.converged:
                raise RuntimeError(f'neutral atomic HF did not converge for {key}')
            c, occ = solver.mo_coeff, solver.mo_occ
            if len(c) != stop-start or not np.isclose(occ.sum(), z, atol=1e-8, rtol=0):
                raise ValueError(f'atomic basis cannot hold neutral atom {i}')
            refs[key] = xp.asarray((c * occ) @ c.T)
        atoms.append((slice(start, stop), refs[key]))
    return atoms


def _hirshfeld_weights(mol, centers, proatoms, xp, *, tail_bounds=False):
    """Select one common pro-atom convention for the entire molecule."""
    from ._hirshfeld import ELEMENTS, radial_weights

    # Calibrated profiles are indexed by the physical element even when
    # the Hamiltonian and charge bookkeeping use an effective charge.
    elements = mol.atom_charges()
    if mol.has_ecp():
        elements = elements + np.array([mol.atom_nelec_core(i) for i in range(mol.natm)])
    available = ELEMENTS.issuperset(elements)
    if proatoms == 'auto':
        proatoms = 'orca7' if available else ('valence_hf' if mol.has_ecp() else 'spherical_hf')
        if not available:
            warnings.warn('ORCA 7 profiles cover H–Db and Mt–Cn. Using '
                          f'{proatoms} pro-atoms for the entire molecule.',
                          RuntimeWarning, stacklevel=3)
    if proatoms == 'orca7':
        if not available:
            raise NotImplementedError('ORCA 7 Hirshfeld profiles cover H–Db and Mt–Cn')
        evaluate = radial_weights(elements, xp, tail_bounds=tail_bounds)

        def radial(ao, coords):
            return evaluate(_radii(centers, coords, xp))

        return proatoms, radial
    if proatoms == 'valence_hf':
        if tail_bounds:
            raise ValueError('tail_bounds requires calibrated radial pro-atoms')
        from ._hirshfeld_valence import ValenceHF
        return proatoms, ValenceHF(mol, xp)
    if proatoms != 'spherical_hf':
        raise ValueError("proatoms must be 'auto', 'orca7', 'spherical_hf' or 'valence_hf'")
    if mol.has_ecp():
        raise NotImplementedError('spherical HF pro-atoms require an all-electron basis')
    if tail_bounds:
        raise ValueError('tail_bounds requires calibrated radial pro-atoms')
    atoms = _hf_atoms(mol, xp)

    def spherical(ao, coords):
        ref = xp.stack([xp.einsum('gi,gi->g', ao[:, sl] @ p, ao[:, sl]) for sl, p in atoms])
        return _partition(ref, xp)

    return proatoms, spherical


def _initial_shells(charges):
    """Fill principal shells from neutral subshell occupations, including 3d."""
    owner, population, widths = [], [], []
    for i, z in enumerate(charges):
        shells = []
        for angular, n in enumerate(CONFIGURATION[z]):
            k = angular
            while n:
                if k >= len(shells):
                    shells.extend([0] * (k + 1 - len(shells)))
                filled = min(n, 4*angular + 2)
                shells[k] += filled
                n -= filled
                k += 1
        owner.extend([i] * len(shells))
        population.extend(shells)
        widths.extend(np.geomspace(.5/z, .5, len(shells)))
    return np.array(owner), np.array(population, dtype=float), np.array(widths)


def _mbis_shells(mol):
    """Remove ECP subshells from the neutral configuration at the real Z.

    Retain the starting widths of the occupied principal shells. With a
    small-core potential a single n can contain both frozen and explicit
    subshells, e.g. the 3s/3p core and explicit 3d electrons in Fe.
    """
    from pyscf.gto.ecp import core_configuration

    core = np.array([mol.atom_nelec_core(i) for i in range(mol.natm)])
    z = mol.atom_charges() + core
    if np.any(z >= len(CONFIGURATION)):
        raise NotImplementedError('no neutral electronic configuration for MBIS')
    owner, n, widths = _initial_shells(z)
    start = np.searchsorted(owner, np.arange(mol.natm))
    principal = np.arange(1, len(owner)+1) - start[owner]
    for i in np.flatnonzero(core):
        symbol = mol.atom_pure_symbol(i)
        try:
            frozen = core_configuration(int(core[i]), symbol)
        except RuntimeError as exc:
            raise NotImplementedError(f'unknown MBIS ECP core for {symbol} ({core[i]}e)') from exc
        # core_configuration counts subshells, including partially filled f
        # cores in some ECPs. Require a known set of completely filled ones.
        counts = [(4*ell+2)*count for ell, count in enumerate(frozen)]
        if sum(counts) != core[i] or any(x > y for x, y in zip(counts, CONFIGURATION[z[i]])):
            raise NotImplementedError(f'MBIS requires a closed-shell ECP core for {symbol} ({core[i]}e)')
        for angular, count in enumerate(frozen):
            first = start[i] + angular
            n[first:first+count] -= 4*angular+2
    keep = n > 0
    return owner[keep], n[keep], widths[keep], principal[keep]


def _blocks(size, step):
    for start in range(0, size, step):
        yield slice(start, min(size, start + step))


def _partition(pro, xp):
    # Zero pro-density is possible in underflow tails. Never renormalize the
    # integrated populations. The final sum check catches lost molecular mass.
    total = pro.sum(axis=0)
    pro /= xp.where(total > 0, total, 1.)
    return pro


def _radii(centers, points, xp):
    return xp.linalg.norm(centers[:, None, :] - points[None, :, :], axis=2)


def _slaters(r, populations, widths, xp, *, log_density=False):
    # Subtract the largest log density before exponentiating. Even very
    # remote grid points and narrow ECP shells have a defined partition.
    value = r * (-1./widths)[:, None]
    value += (xp.log(populations) - 3*xp.log(widths))[:, None]
    shift = value.max(axis=0)
    value -= shift
    xp.exp(value, out=value)
    total = value.sum(axis=0)
    value /= total
    if log_density:
        return value, shift + xp.log(total) - np.log(8*np.pi)
    return value


def _diffuse_start(n, width, last, xp):
    """Split the final pair, preserving its population and first radial moment."""
    outer = xp.asarray(last)
    inner = outer - 1
    total = n[inner] + n[outer]
    mean = (n[inner]*width[inner] + n[outer]*width[outer]) / total
    n, width = n.copy(), width.copy()
    # A small broad component can lower the objective even for positive
    # infinitesimal symmetric-split curvature. Preserve both constraints
    # when moving off the manifold of coincident Slaters.
    fraction, stretch = 2.**-12, 4.
    n[outer] = total*fraction
    n[inner] = total - n[outer]
    width[outer] = stretch*mean
    width[inner] = ((1-stretch*fraction)/(1-fraction))*mean
    return n, width


def _iterate(n, width, density, distances, tol, max_cycle, xp):
    """Self-consistent MBIS updates (Verstraelen et al., Eqs. 18 and 19)."""
    for iteration in range(1, max_cycle+1):
        new_n, moment = xp.zeros_like(n), xp.zeros_like(n)
        for b, r in distances():
            weight = _slaters(r, n, width, xp)
            weight *= density[b]
            new_n += weight.sum(axis=1)
            moment += (weight * r).sum(axis=1)
        new_width = moment / (3 * xp.where(new_n > 0, new_n, 1.))
        change = float(xp.maximum(abs(new_n-n).max(), abs(new_width-width).max()))
        if not np.isfinite(change) or bool(xp.any((new_n <= 0) | (new_width <= 0))):
            raise RuntimeError('invalid MBIS shell population or width, check the density and grid')
        n, width = new_n, new_width
        if change <= tol:
            break
    return n, width, iteration, change


def _fit(shells, eligible, centers, coords, density, block_size, tol, max_cycle, xp):
    owner, initial, widths, _ = shells
    index = xp.asarray(owner)
    # Share distances across starts. AO values are never stored across blocks.
    r_cache = None
    if len(coords)*len(owner)*8 <= 128*1024**2:
        r_cache = xp.empty((len(owner), len(coords)))
        for b in _blocks(len(coords), block_size):
            r_cache[:, b] = _radii(centers, coords[b], xp)[index]

    def distances():
        for b in _blocks(len(coords), block_size):
            yield b, r_cache[:, b] if r_cache is not None else _radii(centers, coords[b], xp)[index]

    best, scores, steps = None, {}, {}
    n, width = xp.asarray(initial), xp.asarray(widths)
    for name in ('neutral', 'diffuse'):
        if name == 'diffuse':
            if not len(eligible):
                break
            w = host(width)
            last = eligible[abs(w[eligible]-w[eligible-1]) <= 1e-5*w[eligible]]
            if not len(last):
                break
            n, width = _diffuse_start(n, width, last, xp)
        n, width, cycles, change = _iterate(n, width, density, distances, tol, max_cycle, xp)
        steps[name] = cycles
        if change > tol:
            scores[name] = None
            continue
        # Generalized KL objective up to a term independent of the fit.
        objective = n.sum()
        for b, r in distances():
            _, log_pro = _slaters(r, n, width, xp, log_density=True)
            objective -= density[b] @ log_pro
        score = scores[name] = float(objective)
        if not np.isfinite(score):
            raise RuntimeError('nonfinite MBIS objective, check the density and grid')
        # Equal-width components can redistribute electrons at fixed
        # promolecule. Keep the neutral start for a numerical tie.
        if best is None or score < scores[best[0]] - 1e-12*max(1., abs(score)):
            best = name, n, width, cycles, change
    if best is None:
        raise RuntimeError(f'MBIS did not converge in {max_cycle} iterations (change {change:.3g})')
    name, n, width, cycles, change = best
    for trial, value in scores.items():
        if value is None:
            warnings.warn(f'MBIS {trial} trial did not converge in {max_cycle} iterations. '
                          f'Returning the converged {name} trial.', RuntimeWarning, stacklevel=3)
    info = dict(mbis_start=name, mbis_objective=scores[name], trial_objectives=scores,
                trial_iterations=steps, iterations=cycles, change=change)
    return owner, n, width, info


class _Accumulator:
    """Integrals of the partitioned density. Results are small host arrays."""

    def __init__(self, xp, natm, moments):
        self.xp = xp
        self.population = xp.zeros(natm)
        self.spin = xp.zeros(natm)
        self.moments = {}
        if moments:
            for order in range(1, 4):
                self.moments[order] = xp.zeros((natm, 3**order))
            self.radial3 = xp.zeros(natm)

    def add(self, weights, rho, spin, centers, coords):
        xp = self.xp
        self.spin += weights @ spin
        weights *= rho
        self.population += weights.sum(axis=1)
        if self.moments:
            delta = coords[None, :, :] - centers[:, None, :]
            self.radial3 += (weights * xp.linalg.norm(delta, axis=2)**3).sum(axis=1)
            for order, out in self.moments.items():
                for axes in combinations_with_replacement(range(3), order):
                    term = weights
                    for axis in axes:
                        term = term * delta[:, :, axis]
                    value = -term.sum(axis=1)
                    out[:, np.ravel_multi_index(axes, (3,)*order)] += value

    def result(self, z, totals):
        p, s = host(self.population), host(self.spin)
        if not np.allclose([p.sum(), s.sum()], totals, rtol=1e-12, atol=1e-10):
            raise RuntimeError('stockholder partition lost molecular density')
        data = dict(population=p, charges=z-p, spin=s)
        if self.moments:
            data['radial3'] = host(self.radial3)
            for i, key in enumerate(('dipole', 'quadrupole', 'octupole'), start=1):
                tensor = host(self.moments[i]).reshape((len(z),) + (3,)*i)
                for axes in combinations_with_replacement(range(3), i):
                    for perm in set(permutations(axes)):
                        tensor[(slice(None), *perm)] = tensor[(slice(None), *axes)]
                data[key] = tensor
        return data


def analyze(mf, dm=None, *, methods=('hirshfeld', 'mbis'), grids=None, level=3,
            block_size=65536, tol=1e-8, max_cycle=5000, moments=True, proatoms='auto',
            tail_bounds=False, mbis_restart=True):
    """Partition a real molecular density on a common quadrature.

    Returns a dict keyed by method. Each entry gives atomic populations,
    charges, alpha-minus-beta spin, integrated electron and spin counts,
    quadrature errors relative to the AO traces, backend and grid size.
    Optional moments are raw Cartesian electronic charge tensors about each
    nucleus in atomic units, and the positive third radial density moment.
    MBIS also returns the fitted shell parameters in atom-major order and
    valence-shell data. Both shell populations and widths must converge.

    Supply a built grid in bohr or use a fresh PySCF grid at the given level.
    proatoms='auto' uses ORCA 7 calibrated weights for H–Db and Mt–Cn and
    warns before falling back to spherical atomic HF for other molecules.
    Use 'orca7' to require the profiles or 'spherical_hf' to reproduce
    the original all-electron convention. 'valence_hf' solves neutral
    spherical atoms in each site's basis with its scalar ECP, if present.
    Auto uses that model for an ECP molecule outside the calibrated set.
    It reports proatom_angular (s,p,d,f), proatom_electrons, proatom_energy
    (Eh) and proatom_residual (Eh). MBIS is independent of this.
    The AO density selects NumPy or CuPy. Use spherical bases and real
    restricted or spin-resolved densities. With molecular ECPs, charges
    use the effective nuclear charge and moments include explicit electrons
    only. MBIS removes filled core subshells from the neutral configuration.
    shell_principal labels the initial shells. If valence_coalesced is true
    the individual populations at this site are ambiguous. Use the sum
    valence_group_population for widths within 1e-5 relative to the outer
    shell. shell_split_curvature tests splitting each shell into equal parts
    at widths sigma*(1 ± epsilon), evaluated at zero epsilon.
    mbis_objective is the generalized KL objective up to a constant
    depending only on the input density and grid (smaller is better).

    If the last two widths on an atom coalesce, try an additional
    diffuse component in the same shell space. Set mbis_restart=False
    to use the neutral initialization alone. mbis_start names the winner.
    max_cycle applies to each trial. Each must converge to be considered.
    The selected fit sets iterations and change. trial_iterations and
    trial_objectives show both attempts (None for a missed tolerance).

    For calibrated Hirshfeld weights, tail_bounds=True adds charge_bounds
    and spin_bounds, each shaped (natm,2). They enclose the effects of
    continuing each radial profile beyond its outer endpoint with any
    density between zero and the last sample, on this same grid. Other
    sources of error, including the quadrature itself, are excluded.
    """
    methods = (methods,) if isinstance(methods, str) else tuple(methods)
    if not methods or not set(methods) <= {'hirshfeld', 'mbis'}:
        raise ValueError("choose 'hirshfeld' and/or 'mbis'")
    if not isinstance(tail_bounds, (bool, np.bool_)) or (tail_bounds and 'hirshfeld' not in methods):
        raise ValueError('tail_bounds is a boolean option for Hirshfeld analysis')
    for key, value in [('block_size', block_size), ('max_cycle', max_cycle)]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('tol must be positive and finite')
    mol = mf.mol
    z = _check_basis(mol, allow_ecp=True)
    if not isinstance(mbis_restart, (bool, np.bool_)) or (not mbis_restart and 'mbis' not in methods):
        raise ValueError('mbis_restart is a boolean option for MBIS analysis')
    if 'mbis' in methods:
        shells = _mbis_shells(mol)
        counts = np.bincount(shells[0])
        eligible = (np.cumsum(counts)-1)[(counts > 1) & mbis_restart]
    xp, d = spin_dm(mf, dm)
    centers = xp.asarray(mol.atom_coords())
    coords, weights = _grid(mol, grids, level, xp)
    eval_ao = _ao_evaluator(xp)
    ao_traces = host(xp.einsum('sij,ij->s', d, xp.asarray(mol.intor_symmetric('int1e_ovlp'))))
    accum = {key: _Accumulator(xp, mol.natm, moments) for key in methods}
    if 'hirshfeld' in accum:
        model, partition = _hirshfeld_weights(mol, centers, proatoms, xp, tail_bounds=tail_bounds)
        if tail_bounds:
            limits = xp.zeros((2, mol.natm, 2))
    rho, spin = xp.empty(len(coords)), xp.empty(len(coords))
    for b in _blocks(len(coords), block_size):
        ao = eval_ao(mol, coords[b])
        a, beta = [xp.einsum('gi,gi->g', ao @ matrix, ao) for matrix in d]
        rho[b], spin[b] = (a + beta) * weights[b], (a - beta) * weights[b]
        if 'hirshfeld' in accum:
            part = partition(ao, coords[b])
            if tail_bounds:
                part, lo, hi = part
                # Both spin density and quadrature weights can be signed.
                # Electronic charge contributes with the opposite sign.
                obs = xp.stack((-rho[b], spin[b]), axis=1)
                pos, neg = xp.maximum(obs, 0.), xp.minimum(obs, 0.)
                limits[0] += lo @ pos + hi @ neg
                limits[1] += hi @ pos + lo @ neg
            accum['hirshfeld'].add(part, rho[b], spin[b], centers, coords[b])
    totals = host(xp.stack([rho.sum(), spin.sum()]))
    diagnostics = dict(electrons=totals[0], total_spin=totals[1], ngrid=len(coords),
                       electron_error=totals[0]-ao_traces.sum(),
                       spin_error=totals[1]-(ao_traces[0]-ao_traces[1]),
                       backend='cpu' if xp is np else 'gpu')
    if 'mbis' in accum:
        owner, n, width, fit = _fit(shells, eligible, centers, coords, rho, block_size,
                                    tol, max_cycle, xp)
        curvature = xp.zeros_like(n)
        index = xp.asarray(owner)
        atom_map = xp.asarray(np.arange(mol.natm)[:, None] == owner, dtype=xp.float64)
        for b in _blocks(len(coords), block_size):
            r = _radii(centers, coords[b], xp)[index]
            fractions = _slaters(r, n, width, xp)
            # sigma**2 f''(sigma) / f(sigma) for a normalized Slater is
            # (r/sigma - 4)**2 - 4. The first derivative of the sum of
            # two equal shells under a symmetric split is zero.
            r /= width[:, None]
            r -= 4.
            r *= r
            r -= 4.
            curvature -= (fractions*r) @ rho[b]
            pro = atom_map @ fractions
            accum['mbis'].add(pro, rho[b], spin[b], centers, coords[b])
    result = {key: dict(value.result(z, totals), **diagnostics) for key, value in accum.items()}
    if 'hirshfeld' in result:
        result['hirshfeld']['proatoms'] = model
        if model == 'valence_hf':
            result['hirshfeld'].update(partition.diagnostics)
        if tail_bounds:
            lower, upper = host(limits)
            for j, key in enumerate(('charge', 'spin')):
                bounds = np.column_stack((lower[:, j], upper[:, j]))
                if key == 'charge':
                    bounds += z[:, None]
                result['hirshfeld'][key+'_bounds'] = bounds
    if 'mbis' in result:
        last = np.cumsum(np.bincount(owner)) - 1
        n, width = host(n), host(width)
        grouped = abs(width-width[last[owner]]) <= 1e-5*width[last[owner]]
        total = np.bincount(owner, weights=n*grouped)
        result['mbis'].update(shell_atom=owner, shell_population=n, shell_width=width,
                              shell_principal=shells[3],
                              shell_split_curvature=host(curvature),
                              valence_coalesced=np.bincount(owner[grouped]) > 1,
                              valence_group_population=total,
                              valence_population=n[last], valence_width=width[last],
                              **fit)
    return result


def hirshfeld(mf, dm=None, **kwargs):
    """Stockholder partition with calibrated or spherical HF references."""
    return analyze(mf, dm, methods=('hirshfeld',), **kwargs)['hirshfeld']


def mbis(mf, dm=None, **kwargs):
    """Minimal basis iterative stockholder partition with normalized Slater shells."""
    return analyze(mf, dm, methods=('mbis',), **kwargs)['mbis']
