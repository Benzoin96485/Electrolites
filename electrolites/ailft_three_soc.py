"""Spin-orbit matrices and identifiable SOC parameters of an s+p+d space.

All operators and energies use the same units. See docs/M4_AILFT_THREE_SOC.md
for phases, the distinction between orbital and projected fits, and references.
"""
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from . import ailft, ailft_shells as sh, ailft_three as three, qdpt, somf
from ._population import host, real_array
from ._rocis_soc import _expand, _removed


def _reduced(z):
    a = real_array(np, host(z), 'reduced SOC matrices')
    if a.shape != (3, 9, 9) or not np.allclose(a, -a.transpose(0, 2, 1), rtol=0, atol=1.e-10):
        raise ValueError('expected three real antisymmetric 9x9 SOC matrices')
    return .5*(a - a.transpose(0, 2, 1))


def _constants(values, names):
    if not isinstance(values, dict) or not set(values) <= set(names):
        raise ValueError(f'SOC constants must map a subset of {names} to scalar values')
    x = real_array(np, [values.get(k, 0.) for k in names], 'SOC constants')
    if x.shape != (len(names),):
        raise ValueError('each SOC constant must be a scalar')
    return x


def _units(shells):
    # s has L = 0. Its inter-shell matrix elements in a general reference
    # need not vanish, but there is no adjustable zeta_s.
    units = np.zeros((2, 3, 9, 9))
    for a, s in zip(units, shells[1:]):
        a[:, s.cut, s.cut] = ailft.angular_momentum(s.ell)
    return units


def model_integrals(zeta, labels=three.LABELS):
    """Return real antisymmetric z in H_so = i z.s, in s,p,d order.

    zeta maps shell labels (default '2p', '3d') to constants. Absent
    constants are zero. The angular momentum is electronic, even for holes.
    """
    shells = three.layout(labels)
    x = _constants(zeta, tuple(s.label for s in shells[1:]))
    return np.tensordot(x, _units(shells), axes=1)


def spinor(z):
    """Hermitian 18x18 one-electron matrix, alpha orbitals before beta."""
    x, y, k = _reduced(z)
    return .5j*np.block([[k, x-1j*y], [x+1j*y, -k]])


@dataclass
class SOCBlock:
    """One coupled occupation block, in (S, CSF index, descending M) order.

    reference and fitted are the complex SOC operators only. If supplied
    with spin-free integrals, energies also include the spin-free part.
    These are absolute active-space energies, excluding the inactive core.
    highest_weights[S] gives (alpha strings, beta strings, CSR coefficient
    matrix), one row per CSF at M=S, in the PySCF determinant convention.
    Successive normalized applications of S_- define all other phases.
    """
    states: tuple = field(repr=False)
    reference: np.ndarray = field(repr=False)
    fitted: np.ndarray = field(repr=False)
    highest_weights: dict = field(repr=False)
    energies: np.ndarray = field(default=None, repr=False)
    fitted_energies: np.ndarray = field(default=None, repr=False)


@dataclass
class SOCFit:
    """Linear fit of the complete complex matrices, one weight per entry.

    zeta reports NaN for each unresolved constant. representative uses a
    minimum-norm choice. nullspace has orthonormal rows in parameter_order
    and zeros at the fixed parameters.
    """
    blocks: tuple
    zeta: dict
    representative: dict
    rank: int
    nparameter: int
    parameter_order: tuple
    fixed: tuple
    undetermined: tuple
    singular_values: np.ndarray
    nullspace: np.ndarray
    matrix_rms: float
    residual: float


def _basis(shells, blocks, nelec, spins, dense_limit, max_memory):
    """Check the all-M dimensions before constructing the CSFs or SOC arrays."""
    if (isinstance(max_memory, bool) or not isinstance(max_memory, (int, float, np.number))
            or np.iscomplexobj(max_memory) or not np.isfinite(max_memory) or max_memory <= 0):
        raise ValueError('max_memory must be a positive finite number of MB')
    spins = sh._spins(shells, blocks, nelec, spins)
    sizes = [sum(int(2*s+1)*sh._dimension(b, nelec, s) for s in spins) for b in blocks]
    # Complex target, model and two columns, real/imag QR + workspace,
    # spin-free addition and Hermitian eigensolver. Not an RSS limit.
    estimate = 16 * (5*sum(n*n for n in sizes) + 11*max(sizes)**2) / 1.e6
    if estimate > max_memory:
        raise MemoryError(f'all-M SOC dimensions {sizes} need about {estimate:.1f} MB '
                          'for the dense arrays; increase max_memory or restrict the space')
    parts = [dict() for _ in blocks]
    for s, sectors in three._sectors(shells, blocks, nelec, spins, dense_limit).items():
        for i, sector in sectors:
            parts[i][s] = sector
    return parts


def _states(parts):
    return tuple((s, i, s-k) for s, sec in parts.items() for i in range(sec.size)
                 for k in range(int(2*s+1)))


def _masks(sec):
    a, b = sec.space.strs(np.arange(sec.space.ndet))
    return (a | (b << 9)).tolist()


def _links(left, right, same):
    """Sparse a†a links, retaining only spectators common to the two spaces."""
    bra, ket = _masks(left), _masks(right)
    if same:
        # Twice the spin-z component, alpha minus beta.
        channels = [(0, 0, 1), (9, 9, -1)]
    else:
        # Highest-weight alpha <- beta. PySCF strings reverse occupied
        # indices inside each spin. Reversal changes parity by
        # N_alpha(high)-1-N_beta(high) = N-1 (mod 2) for this flip.
        channels = [(0, 9, (-1)**(bra[0].bit_count()-1))]
    for a, b, sign in channels:
        table = defaultdict(list)
        for mask, i, p, lsign in _removed(bra, a, 9):
            table[mask].append((i, p, lsign))
        for mask, j, q, rsign in _removed(ket, b, 9):
            for i, p, lsign in table.get(mask, ()):
                if p != q:  # z_qq = 0
                    yield i, j, p, q, sign*lsign*rsign


def _lift(parts, operators, xp):
    """Project one or several spatial operators and restore every M component."""
    cuts, n = {}, 0
    for s, sec in parts.items():
        cuts[s] = slice(n, n+sec.size*int(2*s+1))
        n = cuts[s].stop
    out = xp.zeros((len(operators), n, n), dtype=xp.complex128)
    for s, high in parts.items():
        for t in (s, s-1):
            if t not in parts or s == 0:
                continue
            low = parts[t]
            links = np.asarray(list(_links(high, low, s == t)), dtype=np.int32)
            if not links.size:
                continue
            i, j, p, q, sign = links.T
            shape = high.space.ndet, low.space.ndet
            tensor = (1j*qdpt._spin(s)/(2*s) if s == t else
                      np.array([qdpt._cross_spin(t, unit) for unit in np.eye(3)]))
            for a, z in zip(out, operators):
                xyz = []
                for row in z:
                    op = sparse.csr_matrix((row[p, q]*sign, (i, j)), shape=shape)
                    xyz.append((high.t @ op @ low.t.T).toarray())
                value = _expand(xp.asarray(np.stack(xyz)), tensor)
                a[cuts[s], cuts[t]] = value
                if t != s:
                    a[cuts[t], cuts[s]] = value.conj().T
    return out


def _energies(parts, op, h, g, xp):
    """Add a spin scalar in the same CSF basis without rotating degenerate roots."""
    a = op.copy()
    n = 0
    for s, sec in parts.items():
        mult = int(2*s+1)
        sub = slice(n, n+sec.size*mult)
        a[sub, sub] += xp.kron(xp.asarray(sec.matrix(h, g)), xp.eye(mult))
        n = sub.stop
    return host(xp.linalg.eigvalsh(a)) if n else np.empty(0)


def spectrum(v, slater, zeta, nelec, *, labels=three.LABELS, spins=None, limits=None,
             core_holes=None, backend='cpu', dense_limit=2000, max_memory=2000):
    """Sorted spin-mixed levels from V, Slater integrals and SOC constants.

    Each level includes all degeneracies. No frozen-core or ground-state
    offset is added. The restrictions are as in ailft_three.spectrum.
    """
    xp = three._backend(backend)
    shells = three.layout(labels)
    names = tuple(s.label for s in shells)
    blocks, _ = three._blocks(shells, nelec, limits, core_holes)
    basis = _basis(shells, blocks, nelec, spins, dense_limit, max_memory)
    z = model_integrals(zeta, names)
    h, g = three.model_integrals(v, slater, names)
    return np.sort(np.concatenate([_energies(b, _lift(b, [z], xp)[0], h, g, xp)
                                   for b in basis]))


def _reference(matrix, n, xp):
    a = xp.asarray(matrix, dtype=xp.complex128)
    if (a.shape != (n, n) or not bool(xp.isfinite(a).all())
            or not bool(xp.allclose(a, a.conj().T, atol=1.e-10, rtol=0))):
        raise ValueError(f'expected a finite Hermitian {n}x{n} SOC matrix')
    return .5*(a + a.conj().T)


def _run(shells, basis, z, matrices, fixed, spin_free, fitted_spin_free, xp):
    names = tuple(s.label for s in shells[1:])
    fixed = {} if fixed is None else fixed
    offset = _constants(fixed, names)
    free = np.array([k not in fixed for k in names])
    units = _units(shells)
    if spin_free is None and fitted_spin_free is not None:
        raise ValueError('fitted_spin_free requires a spin_free reference')
    if spin_free is not None:
        h, g = spin_free
        v, w = spin_free if fitted_spin_free is None else fitted_spin_free
        h, g = three._one(h), three._two(g)
        v, w = three._one(v), three._two(w)
    if matrices is not None:
        matrices = tuple(matrices)
        if len(matrices) != len(basis):
            raise ValueError('give one SOC matrix per occupation block')
    rows, projected, count, sqnorm = [], [], 0, 0.
    for i, parts in enumerate(basis):
        if matrices is None:
            p, d, target = _lift(parts, [*units, z], xp)
        else:
            p, d = _lift(parts, units, xp)
            target = _reference(matrices[i], len(p), xp)
        projected.append((p, d, target))
        if not len(p):
            continue
        count += target.size
        sqnorm += float(xp.vdot(target, target).real)
        # Two real rows per complex entry enforce real SOC constants.
        cols = [a for a, vary in zip((p, d), free) if vary]
        cols.append(target - offset[0]*p - offset[1]*d)
        design = xp.stack([xp.ascontiguousarray(a).view(xp.float64).ravel()
                           for a in cols], axis=1)
        rows.append(host(xp.linalg.qr(design, mode='r')))
        del design, cols
    dx, null, sv, rank, err = three._solve(rows, free)
    x = offset + dx
    values = np.where(np.linalg.norm(null, axis=0) < 1.e-8, x, np.nan)
    blocks = []
    for parts, (p, d, target) in zip(basis, projected):
        model = x[0]*p + x[1]*d
        basis_data = {s: (*sec.space.strs(np.arange(sec.space.ndet)), sec.t)
                      for s, sec in parts.items()}
        # On the host a slice of the stacked lift would retain both
        # design matrices for the entire lifetime of the result.
        reference = target.copy() if xp is np and target.base is not None else host(target)
        block = SOCBlock(_states(parts), reference, host(model), basis_data)
        if spin_free is not None:
            block.energies = _energies(parts, target, h, g, xp)
            block.fitted_energies = _energies(parts, model, v, w, xp)
        blocks.append(block)
    return SOCFit(
        blocks=tuple(blocks), zeta=dict(zip(names, map(float, values))),
        representative=dict(zip(names, map(float, x))), rank=rank, nparameter=int(free.sum()),
        parameter_order=names, fixed=tuple(fixed),
        undetermined=tuple(k for k, val in zip(names, values) if np.isnan(val)),
        singular_values=sv, nullspace=null, matrix_rms=float(err/np.sqrt(count)),
        residual=float(err/np.sqrt(sqnorm)) if sqnorm else (np.inf if err else 0.))


def fit(z, nelec, labels=three.LABELS, *, spins=None, limits=None, core_holes=None,
        fixed=None, spin_free=None, fitted_spin_free=None, backend='cpu',
        dense_limit=2000, max_memory=2000):
    """Project the three real reduced SOC matrices z into a spin/occupation space.

    All sectors retain every M. Sectors at S and S+1 in the same occupation
    block couple. The optional fixed dictionary sets known SOC constants.
    If spin_free=(h1,h2) is supplied, also diagonalize the spin-mixed
    Hamiltonians. fitted_spin_free defaults to spin_free. max_memory bounds
    an estimate for dense SOC work in MB. See ailft_three.fit for restrictions.
    """
    xp = three._backend(backend)
    shells = three.layout(labels)
    blocks, _ = three._blocks(shells, nelec, limits, core_holes)
    z = _reduced(z)
    basis = _basis(shells, blocks, nelec, spins, dense_limit, max_memory)
    return _run(shells, basis, z, None, fixed, spin_free, fitted_spin_free, xp)


def fit_matrices(matrices, nelec, labels=three.LABELS, *, spins=None, limits=None,
                 core_holes=None, fixed=None, spin_free=None, fitted_spin_free=None,
                 backend='cpu', dense_limit=2000, max_memory=2000):
    """Fit supplied SOC-only matrices, one per block in fit(...).blocks order.

    Matrices must use the same CSFs, phases and descending M as fit, without
    spin-free energies. Basis rotations of the target alone are invalid.
    """
    xp = three._backend(backend)
    shells = three.layout(labels)
    blocks, _ = three._blocks(shells, nelec, limits, core_holes)
    basis = _basis(shells, blocks, nelec, spins, dense_limit, max_memory)
    return _run(shells, basis, None, matrices, fixed, spin_free, fitted_spin_free, xp)


def _occupations(field, occupations):
    shells = field.shells
    names = tuple(s.label for s in shells)
    if occupations is None:
        # Using the actual configurations also covers blocks whose boxes
        # intersect only outside the requested particle number.
        limits = [dict(zip(names, [(n, n) for n in occ]))
                  for block in field.occupations for occ in block]
        return sh.average_occupations(shells, field.nelec, tuple(field.dimensions), limits)
    if not isinstance(occupations, dict) or set(occupations) != set(names):
        raise ValueError(f'occupations must give the electron counts of {names}')
    x = real_array(np, [occupations[k] for k in names], 'occupations')
    if (x.shape != (3,) or any(not 0 <= n <= 2*s.size for s, n in zip(shells, x))
            or abs(x.sum()-field.nelec) > 1.e-9):
        raise ValueError('occupations must respect the shell capacities and sum to nelec')
    return dict(zip(names, map(float, x)))


def _attach(out, mol, method, occupations, fixed, backend, energies, dense_limit, max_memory):
    """Attach orbital constants and the separate many-electron SOC fit."""
    xp = three._backend(backend)
    f = out.casci
    basis = _basis(f.shells, f.blocks, f.nelec, tuple(f.dimensions), dense_limit, max_memory)
    occ = _occupations(f, occupations)
    dm = 2*out.core @ out.core.T
    for s in f.shells:
        c = out.active[:, s.cut]
        dm += occ[s.label]/s.size * c @ c.T
    z = somf.somf_integrals(mol, dm, method, device=backend if method == 'exact' else 'cpu')
    a = xp.asarray(out.active)
    z = _reduced(a.T @ xp.asarray(z) @ a)
    out.somf, out.occupations = z, occ
    fits = {s.label: ailft.fit_zeta(z[:, s.cut, s.cut], s.ell) for s in f.shells[1:]}
    out.zeta, out.zeta_rms = ({k: x[i] for k, x in fits.items()} for i in (0, 1))
    ref = (out.h1, out.h2) if energies else None
    model = f.representative_integrals() if energies else None
    out.soc = _run(f.shells, basis, z, None, fixed, ref, model, xp)
