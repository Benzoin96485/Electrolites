"""Three-shell AILFT in given orbitals of one center.

The real s, p and d shells have 45 one-electron and 17 radial parameters.
Spin-adapted matrix fits include the two distinct three-shell transfers
R1sppd and R2sdpp. Restricted spaces can hide individual parameters or
linear combinations. Optional spin-orbit fits are in ailft_three_soc.
See docs/M4_AILFT_THREE.md and docs/M4_AILFT_THREE_SOC.md.
"""
from dataclasses import dataclass, field
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
from pyscf import ao2mo

from electrolites import ailft, ailft_shells as sh, cas_xray, qdpt
from electrolites._population import host, real_array

if TYPE_CHECKING:
    from .ailft_three_soc import SOCFit

LABELS = ('1s', '2p', '3d')
_NORB = 9
_TRI = np.tril_indices(_NORB)
_V_NAMES = tuple(f'V[{p},{q}]' for p, q in zip(*_TRI))


def layout(labels=LABELS):
    """One complete shell of each angular momentum, in s, p, d order."""
    shells = sorted((sh.layout((x,))[0] for x in labels), key=lambda x: x.ell)
    if tuple(s.ell for s in shells) != (0, 1, 2):
        raise ValueError('expected one s, one p and one d shell')
    return tuple(sh.Shell(s.label, s.ell, s.ell**2) for s in shells)


def _backend(name):
    if name == 'cpu':
        return np
    if name == 'gpu':
        import cupy
        return cupy
    raise ValueError("backend must be 'cpu' or 'gpu'")


def _one(v):
    v = real_array(np, host(v), 'V')
    if v.shape != (_NORB, _NORB) or not np.allclose(v, v.T, atol=1.e-10, rtol=0.):
        raise ValueError('expected a symmetric 9x9 one-electron matrix')
    return .5*(v + v.T)


def _two(h2):
    g = ao2mo.restore(1, real_array(np, host(h2), 'h2'), _NORB)
    for order in ((1, 0, 2, 3), (2, 3, 0, 1)):
        if not np.allclose(g, g.transpose(order), atol=1.e-9, rtol=0.):
            raise ValueError('h2 must have real Coulomb integral symmetries')
    return g


def _matrix(x):
    v = np.zeros((_NORB, _NORB))
    v[_TRI] = v.T[_TRI] = x[:len(_V_NAMES)]
    return v


def _integrals(x, tensors):
    return _matrix(x), np.tensordot(x[len(_V_NAMES):], tensors, axes=1)


def model_integrals(v, slater, labels=LABELS):
    """(h1, h2) from the symmetric V and radial parameters in common units.

    Missing radial parameters are zero. Indices are s, px, py, pz, dxy,
    dyz, dz2, dxz, dx2-y2 in PySCF's real spherical order.
    """
    ops = sh.slater_operators(layout(labels))
    if not set(slater) <= set(ops):
        raise ValueError(f'unknown radial parameters, expected a subset of {tuple(ops)}')
    x = real_array(np, [slater.get(k, 0.) for k in ops], 'Slater parameters')
    if x.shape != (len(ops),):
        raise ValueError('each radial parameter must be a scalar')
    return _one(v), np.tensordot(x, np.array(list(ops.values())), axes=1)


def _blocks(shells, nelec, limits, core_holes):
    """Individual shell bounds, with a joint s+p hole limit at fixed N."""
    if (not isinstance(nelec, (int, np.integer)) or isinstance(nelec, bool)
            or not 1 <= nelec <= 17):
        raise ValueError('the three shells need 1 to 17 electrons')
    if core_holes is not None and (
            not isinstance(core_holes, (int, np.integer)) or isinstance(core_holes, bool)
            or not 0 <= core_holes <= 8):
        raise ValueError('core_holes must be an integer between 0 and 8')
    restrictions = [limits] if limits is None or isinstance(limits, dict) else list(limits)
    blocks, occupations, seen = [], [], set()
    for spec in restrictions:
        if spec is not None and not isinstance(spec, dict):
            raise ValueError('each block must map labels to (min, max) electrons')
        spec = spec or {}
        if not set(spec) <= {s.label for s in shells}:
            raise ValueError('unknown shell label in limits')
        block = []
        for s in shells:
            try:
                lo, hi = spec.get(s.label, (0, 2*s.size))
            except (TypeError, ValueError) as exc:
                raise ValueError(f'expected (min, max) for {s.label}') from exc
            if not (isinstance(lo, (int, np.integer)) and isinstance(hi, (int, np.integer))
                    and not isinstance(lo, bool) and not isinstance(hi, bool)
                    and 0 <= lo <= hi <= 2*s.size):
                raise ValueError(f'invalid occupation limits for {s.label}')
            if s.ell == 2 and core_holes is not None:
                # Number of holes in s+p = 8 - (N - N_d).
                hi = min(hi, nelec - 8 + core_holes)
            block.append((s.size, int(lo), int(hi)))
        occ = tuple(o for o in product(*(range(a, b+1) for _, a, b in block))
                    if sum(o) == nelec)
        if not occ:
            raise ValueError('no occupation in this block has the given electron count')
        if seen.intersection(occ):
            raise ValueError('the occupation blocks overlap')
        seen.update(occ)
        blocks.append(tuple(block))
        occupations.append(occ)
    if not blocks:
        raise ValueError('no block of configurations')
    return tuple(blocks), tuple(occupations)


class _Sector:
    """One coupled occupation block in a pure S basis at M=S."""

    def __init__(self, space, spin):
        self.space = space
        self.t = cas_xray._spin_basis(space, spin).T
        self.size = self.t.shape[0]
        self.tri = np.tril_indices(self.size)
        self.weight = np.where(self.tri[0] == self.tri[1], 1., np.sqrt(2.))

    def matrix(self, h, g):
        a = self.t @ sh._operator(self.space, h, g)
        return self.t @ a.T

    def entries(self, h, g):
        """Weighted triangle with the same inner product as the full matrix."""
        return self.matrix(h, g)[self.tri] * self.weight

    def eigenvalues(self, h, g, xp):
        return host(xp.linalg.eigvalsh(xp.asarray(self.matrix(h, g))))


def _sectors(shells, blocks, nelec, spins, dense_limit):
    if (not isinstance(dense_limit, (int, np.integer))
            or isinstance(dense_limit, bool) or dense_limit < 1):
        raise ValueError('dense_limit must be a positive determinant count')
    spins = sh._spins(shells, blocks, nelec, spins)
    result = {s: [] for s in spins}
    for s in spins:
        for i, b in enumerate(blocks):
            if sh._dimension(b, nelec, s):
                sp = sh._space(b, nelec, s, dense_limit)
                result[s].append((i, _Sector(sp, s)))
    return result


def spectrum(v, slater, nelec, *, labels=LABELS, spins=None, limits=None,
             core_holes=None, backend='cpu', dense_limit=2000):
    """Forward nonrelativistic multiplet energies by spin S, in input units.

    Returns one value per spin multiplet, without a frozen core or a
    subtraction of the lowest energy. See fit for occupation restrictions.
    """
    xp = _backend(backend)
    shells = layout(labels)
    h, g = model_integrals(v, slater, [s.label for s in shells])
    blocks, _ = _blocks(shells, nelec, limits, core_holes)
    sectors = _sectors(shells, blocks, nelec, spins, dense_limit)
    return {s: np.sort(np.concatenate([b.eigenvalues(h, g, xp) for _, b in parts]))
            for s, parts in sectors.items()}


@dataclass
class ThreeField(sh.ShellField):
    """Spin-resolved least-squares fit in hartree.

    nullspace holds orthonormal rows in parameter_order, with zero columns
    for fixed parameters. The representative retains the projection on the
    nullspace of the initial orbital integrals. Individual undetermined
    entries are NaN in v and slater.
    """
    occupations: tuple = ()
    dimensions: dict = field(default_factory=dict)
    parameter_order: tuple = ()
    representative: dict = field(default_factory=dict, repr=False)
    nullspace: np.ndarray = field(default=None, repr=False)
    singular_values: np.ndarray = field(default=None, repr=False)

    def representative_integrals(self):
        """One fitted (h1, h2). Only the fitted spin and occupation blocks
        have invariant matrices if the fit is rank deficient.
        """
        x = np.array([self.representative[k] for k in self.parameter_order])
        return _integrals(x, np.array(list(sh.slater_operators(self.shells).values())))

    def combination(self, weights):
        """A named linear combination of parameters, NaN if not identifiable."""
        if not set(weights) <= set(self.parameter_order):
            raise ValueError('unknown parameter name')
        w = real_array(np, [weights.get(k, 0.) for k in self.parameter_order], 'weights')
        if w.shape != (len(self.parameter_order),):
            raise ValueError('each weight must be a scalar')
        if np.linalg.norm(self.nullspace @ w) > 1.e-8*np.linalg.norm(w):
            return np.nan
        return float(w @ [self.representative[k] for k in self.parameter_order])


def _solve(rows, free):
    """SVD of the stacked triangular factors, including wide and null fits."""
    a = np.vstack(rows)
    n = int(free.sum())
    x = np.zeros(len(free))
    if n:
        # Full V is needed even when fewer matrix elements than parameters
        # survive projection. No squared normal equations are formed.
        u, w, vt = np.linalg.svd(a[:, :-1], full_matrices=len(a) < n)
        rank = int(np.count_nonzero(w > 1.e-11*max(1., w.max(initial=0.))))
        x[free] = vt[:rank].T @ ((u[:, :rank].T @ a[:, -1])/w[:rank])
        null = np.zeros((n-rank, len(free)))
        null[:, free] = vt[rank:]
        w = np.pad(w, (0, n-len(w)))
    else:
        rank, null, w = 0, np.empty((0, len(free))), np.empty(0)
    err = np.linalg.norm(a[:, :-1] @ x[free] - a[:, -1])
    return x, null, w, rank, err


def _spectra(sectors, reference, model, xp, corrections=None):
    actual, fitted = {}, {}
    for spin, parts in sectors.items():
        # Match states by increasing energy inside each uncoupled block.
        a, b = [], []
        for i, sector in parts:
            z = (corrections or {}).get((spin, i))
            if z is None:
                a.append(sector.eigenvalues(*reference, xp))
            else:
                h = sector.matrix(*reference) + z
                a.append(host(xp.linalg.eigvalsh(xp.asarray(h))))
            b.append(sector.eigenvalues(*model, xp))
        a, b = np.concatenate(a), np.concatenate(b)
        order = np.argsort(a, kind='stable')
        actual[spin], fitted[spin] = a[order], b[order]
    low, lowfit = (min(np.min(x) for x in es.values()) for es in (actual, fitted))
    shifts = np.concatenate([(actual[s] - low) - (fitted[s] - lowfit) for s in sectors])
    return actual, fitted, float(np.linalg.norm(shifts)/np.sqrt(max(1, len(shifts)-1)))


def fit(h1, h2, nelec, labels=LABELS, *, spins=None, limits=None, core_holes=None,
        fixed=None, energies=True, backend='cpu', dense_limit=2000, corrections=None):
    """Fit the spin-free three-shell CI Hamiltonian, without the core energy.

    h1 and h2 are in hartree, h2 in chemists' order or packed as in PySCF.
    Orbitals are always in s, p, d order. spins lists S, default all.
    limits maps shell labels to inclusive (min, max) occupations. A list
    defines uncoupled blocks. core_holes limits the combined holes in s+p.
    fixed is a sequence of parameter names held at their integral values
    or a mapping to explicit values. None fixes all six F0, () frees them.
    The fit weights each matrix entry once in each pure-spin block.
    dense_limit guards the determinant count per block and projection.
    corrections maps S to one symmetric determinant-space correction per
    block at M = S in ORMAS order, as in ailft_shells.fit.
    """
    xp = _backend(backend)
    shells = layout(labels)
    h, g = _one(h1), _two(h2)
    blocks, occupations = _blocks(shells, nelec, limits, core_holes)
    sectors = _sectors(shells, blocks, nelec, spins, dense_limit)
    delta = {}
    for spin, matrices in (corrections or {}).items():
        if spin not in sectors or len(matrices) != len(blocks):
            raise ValueError('corrections need one matrix per block of an included spin')
        for i, sector in sectors[spin]:
            z = real_array(np, host(matrices[i]), 'correction')
            n = sector.space.ndet
            if z.shape != (n, n) or not np.allclose(z, z.T, atol=1.e-9, rtol=0.):
                raise ValueError(f'correction for S={spin} must be a symmetric {n}x{n} matrix')
            delta[spin, i] = sector.t @ z @ sector.t.T
    ops = sh.slater_operators(shells)
    tensors = np.array(list(ops.values()))
    projected = sh.slater_integrals(g, shells)
    names = _V_NAMES + tuple(ops)
    start = dict(zip(_V_NAMES, h[_TRI])) | projected
    if fixed is None:
        fixed = sh._monopoles(shells)
    if not isinstance(fixed, dict):
        fixed = {k: start.get(k) for k in fixed}
    if not set(fixed) <= set(names):
        raise ValueError(f'fixed parameters must be among {names}')
    x0 = real_array(np, [fixed.get(k, start[k]) for k in names], 'fixed parameters')
    if x0.shape != (len(names),):
        raise ValueError('each fixed parameter must be a scalar')
    free = np.array([k not in fixed for k in names])
    m1, m2 = _integrals(x0, tensors)
    _, monopoles = _integrals(np.where([k.startswith('F0') for k in names], x0, 0.), tensors)
    units = [_integrals(e, tensors) for e in np.eye(len(names))[free]]

    # Remove the starting model before constructing a CI matrix. Core
    # orbital energies can exceed the multiplet splittings by many orders.
    rows, reference_norm, count = [], 0., 0
    dims = {}
    for spin, parts in sectors.items():
        dims[spin] = np.zeros(len(blocks), dtype=int)
        for index, sector in parts:
            dims[spin][index] = sector.size
            count += sector.size**2
            y = sector.entries(h, g - monopoles)
            z = delta.get((spin, index))
            if z is not None:
                z = z[sector.tri]*sector.weight
                y += z
            reference_norm += y @ y
            design = np.empty((len(y), len(units) + 1), order='F')
            for i, unit in enumerate(units):
                design[:, i] = sector.entries(*unit)
            design[:, -1] = sector.entries(h - m1, g - m2)
            if z is not None:
                design[:, -1] += z
            rows.append(host(xp.linalg.qr(xp.asarray(design), mode='r')))
            del design
    dx, null, w, rank, err = _solve(rows, free)
    x = x0 + dx
    value = np.where(np.linalg.norm(null, axis=0) < 1.e-8, x, np.nan)
    levels = {}
    for shell in shells:
        # A traceless block can be identifiable even when its center is not.
        def split(v):
            a = _matrix(v)[shell.cut, shell.cut]
            return a - (np.trace(a)/shell.size)*np.eye(shell.size)
        known = all(np.linalg.norm(split(direction)) < 1.e-8 for direction in null)
        levels[shell.label] = np.linalg.eigvalsh(split(x)) if known else np.full(shell.size, np.nan)
    result = _spectra(sectors, (h, g), _integrals(x, tensors), xp, delta) if energies else ({}, {}, np.nan)
    rel = err/np.sqrt(reference_norm) if reference_norm else (np.inf if err else 0.)
    return ThreeField(
        shells=shells, v=_matrix(value),
        slater=dict(zip(ops, map(float, value[len(_V_NAMES):]))),
        integrals=projected, levels=levels, energies=result[0], fitted_energies=result[1],
        residual=float(rel), matrix_rms=float(err/np.sqrt(count)), energy_rms=result[2],
        rank=rank, nparameter=len(units), undetermined=tuple(k for k, a in zip(names, value)
                                                            if np.isnan(a)),
        fixed=tuple(fixed), nelec=int(nelec), blocks=blocks, occupations=occupations,
        dimensions=dims, parameter_order=names, representative=dict(zip(names, map(float, x))),
        nullspace=null, singular_values=w)


@dataclass
class ThreeShell:
    """Three-shell CASCI fit and its aligned orbital and integral data."""
    casci: ThreeField
    active: np.ndarray
    core: np.ndarray
    metal_overlap: dict
    h1: np.ndarray
    h2: np.ndarray
    ecore: float
    somf: np.ndarray = field(default=None, repr=False)
    occupations: dict = None
    zeta: dict = None
    zeta_rms: dict = None
    soc: 'SOCFit' = None


def three_shell(mf, mo_coeff, columns, nelec, *, atom=0, spins=None, limits=None,
                core_holes=None, fixed=None, energies=True, backend='cpu',
                min_overlap=.5, dense_limit=2000, soc=None, occupations=None,
                soc_fixed=None, soc_max_memory=2000):
    """Fit a real s+p+d active space in supplied orbitals of one atom.

    columns gives the MO indices of each shell, e.g. {'1s': [0],
    '2p': [2,3,4], '3d': [9,10,11,12,13]}. Each shell is oriented against
    the AOs of atom. The remaining columns in order start with the closed
    inactive core. The orbitals are not optimized here.

    soc=None preserves the spin-free fit. With 'exact', 'ri1x' or '1e',
    zeta and zeta_rms report orbital fits and soc holds the separate
    many-electron SOC fit and, when energies=True, spin-mixed levels.
    occupations gives the SOMF shell populations, default an equal average
    of the included spins after averaging the multiplets within each.
    soc_fixed maps known SOC parameters to hartree, soc_max_memory limits
    the estimated dense SOC arrays in MB.
    """
    mol = mf.mol
    sh._check(mf, atom, backend, None, None, soc)
    if soc is None and (occupations is not None or soc_fixed is not None):
        raise ValueError('occupations and soc_fixed require soc')
    if (hasattr(mol, 'lattice_vectors') or mol.has_ecp()
            or getattr(mf, 'with_x2c', None) is not None):
        raise NotImplementedError('use an all-electron nonrelativistic molecular reference')
    if not np.isfinite(min_overlap) or not 0 < min_overlap <= 1:
        raise ValueError('min_overlap must be in (0, 1]')
    if not isinstance(columns, dict):
        raise ValueError('columns must map shell labels to MO column indices')
    shells = layout(columns)
    labels = [s.label for s in shells]
    if limits is not None and not isinstance(limits, dict):
        limits = tuple(limits)
    _blocks(shells, nelec, limits, core_holes)
    active, overlap, used = [], {}, []
    mo = real_array(np, host(mo_coeff), 'mo_coeff')
    if mo.ndim != 2 or mo.shape[0] != mol.nao:
        raise ValueError('mo_coeff must be a real matrix with one row per AO')
    for s in shells:
        c = np.asarray(columns[s.label])
        if (c.shape != (s.size,) or c.dtype.kind not in 'iu'
                or c.min() < 0 or c.max() >= mo.shape[1]):
            raise ValueError(f'{s.label} needs {s.size} orbital columns')
        used.extend(c)
    mo, ncore = sh._orbitals(mol, mo, nelec, used)
    core = mo[:, [i for i in range(mo.shape[1]) if i not in used][:ncore]]
    full = np.hstack([core, mo[:, used]])
    if not np.allclose(full.T @ mol.intor_symmetric('int1e_ovlp') @ full,
                       np.eye(full.shape[1]), rtol=0., atol=1.e-8):
        raise ValueError('core and active orbitals must be mutually S-orthonormal')
    for s in shells:
        x, sv = ailft.shell_orbitals(mol, mo[:, used[s.cut]], atom, s.ell)
        if sv[-1] < min_overlap:
            raise ValueError(f'{s.label} has insufficient overlap with atom {atom}')
        active.append(x)
        overlap[s.label] = sv
    act = np.hstack(active)
    ne = (nelec + 1)//2, nelec//2
    h, g, ecore, _ = qdpt._hamiltonian(mf, np.hstack([core, act]), ncore, _NORB, ne, backend,
                                      getattr(mf, 'with_df', None) is not None)
    h, g = _one(h), _two(g)
    result = fit(h, g, nelec, labels, spins=spins, limits=limits, core_holes=core_holes,
                 fixed=fixed, energies=energies, backend=backend, dense_limit=dense_limit)
    out = ThreeShell(result, act, core, overlap, h, g, float(ecore))
    if soc:
        from . import ailft_three_soc
        ailft_three_soc._attach(out, mol, soc, occupations, soc_fixed, backend, energies,
                                dense_limit, soc_max_memory)
    return out
