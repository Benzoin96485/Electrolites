"""Spin-adapted DFT/MRCI for a closed-shell BHLYP anchor.

Lyskov, Kleinschmidt and Marian, JCP 144, 034104 (2016), Eqs. (6)-(10).
See docs/M5_DFT_MRCI.md for conventions, validation and limits.

    from electrolites import dftmrci
    result = dftmrci.kernel(mf, 4, 4, nroots=4, auxbasis='def2-svp-ri')
    print(result.excitation_ev, result.oscillator_strength())
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from math import comb, fsum
from numbers import Integral

import numpy as np
from pyscf import ao2mo, lib
from pyscf.data import nist
from scipy import linalg, sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import eigsh, LinearOperator

from . import mrci
from .dftmrci_io import Interface, from_rks

__all__ = ['Parameters', 'R2016', 'R2016_SHORT', 'Refinement', 'Iteration', 'Result', 'kernel']


@dataclass(frozen=True)
class Parameters:
    """R2016 family parameters, with p2 in inverse hartree and window in hartree."""
    p_j: float
    p_f: float
    p1: float
    p2: float
    window: float

    def __post_init__(self):
        values = self.p_j, self.p_f, self.p1, self.p2, self.window
        if not np.isfinite(values).all() or min(values) < 0 or self.p1 == 0:
            raise ValueError('invalid R2016 parameters')

    def damping(self, difference):
        x = (self.p2 * np.asarray(difference))**5
        return self.p1 / (1 + x*np.arctan(x))


# Table II at the precision of the public GRaCI Hamiltonian constants.
R2016 = Parameters(.507894, .355895, .568168, 1.788, 1.)
R2016_SHORT = Parameters(.503506, .368122, .579809, 2.187, .8)


@dataclass(frozen=True)
class Refinement:
    """Multi-root reference selection by spatial configuration amplitudes.

    The default keeps occupations with CSF norm at least `amplitude`
    for any requested root. Set `criterion='csf'` to test individual
    genealogical CSF magnitudes instead. With `nested=True`, retain all earlier
    references and all earlier selected configurations as well.
    """
    max_cycles: int = 3
    amplitude: float = .055
    target_weight: float = .9
    nested: bool = False
    criterion: str = 'configuration'

    def __post_init__(self):
        if (not isinstance(self.max_cycles, Integral) or self.max_cycles < 2
                or not 0 < self.amplitude <= 1 or not 0 < self.target_weight <= 1
                or not isinstance(self.nested, bool) or self.criterion not in ('configuration', 'csf')):
            raise ValueError('invalid reference refinement settings')


@dataclass(frozen=True)
class Iteration:
    """Root diagnostics, in energy order. Assignment maps previous to current roots."""
    nref: int
    ncsf: int
    ndet: int
    e_ref: np.ndarray
    e_tot: np.ndarray
    residuals: np.ndarray
    reference_weight: np.ndarray
    overlap: np.ndarray | None
    assignment: np.ndarray | None

    @property
    def matched_weight(self):
        """Squared overlaps of the best global one-to-one assignment."""
        if self.assignment is None:
            return None
        return self.overlap[np.arange(len(self.assignment)), self.assignment]**2


def _spin_allowed(cfg, spin):
    return np.count_nonzero(cfg == 1, axis=1) >= 2*spin


def _cas(ncas, nocc, spin, max_det, rank):
    """Partition each spin string by the number of promoted electrons."""
    nv = ncas - nocc

    def groups(ne):
        return [(k, ne-k, comb(nocc, ne-k)*comb(nv, k))
                for k in range(max(0, ne-nocc), min(ne, nv, rank)+1)]

    blocks = [(a, b) for a in groups(nocc+spin) for b in groups(nocc-spin)
              if a[0]+b[0] <= rank]
    count = sum(a[2]*b[2] for a, b in blocks)
    if count > max_det:
        raise ValueError('CAS exceeds max_det, provide a smaller CAS or explicit refs')
    if not count:
        raise ValueError('CAS contains no configurations for the requested spin and rank')

    def strings(group):
        k, occupied, size = group
        rows = np.zeros((size, ncas), dtype=np.int8)
        i = 0
        for o in combinations(range(nocc), occupied):
            for v in combinations(range(nocc, ncas), k):
                rows[i, list(o+v)] = 1
                i += 1
        return rows

    refs = np.empty((count, ncas), dtype=np.int8)
    start = 0
    for a, b in blocks:
        left, right = strings(a), strings(b)
        size = a[2]*b[2]
        refs[start:start+size] = (left[:, None] + right).reshape(size, ncas)
        start += size
    return np.unique(refs, axis=0)


def _references(anchor, ncas, nelecas, refs, spin, frozen, nmo, max_det, rank):
    start = np.count_nonzero(anchor) - nelecas//2
    if (nelecas % 2 or not 0 <= nelecas <= 2*ncas or not 0 <= frozen <= start
            or not start+ncas <= nmo <= len(anchor)):
        raise ValueError('incompatible CAS, frozen core, or MO range for closed-shell anchor')
    if refs is None:
        refs = _cas(ncas, nelecas//2, spin, max_det, rank)
    else:
        refs = np.asarray(refs)
        if (refs.ndim != 2 or refs.shape[1] != ncas or not np.isin(refs, [0, 1, 2]).all()
                or not np.all(refs.sum(axis=1) == nelecas)):
            raise ValueError('invalid active-space reference occupations')
        refs = np.unique(refs, axis=0)
        refs = refs[refs[:, nelecas//2:].sum(axis=1) <= rank]
    refs = refs[_spin_allowed(refs, spin)]
    if not len(refs):
        raise ValueError('no reference configurations for this spin and rank')
    full = np.tile(anchor, (len(refs), 1))
    full[:, start:start+ncas] = refs
    return full


def _select(refs, anchor, orbital_energy, spin, frozen, nmo, cutoff, max_det, ddci2, rank):
    """Generate each one- and two-hole residue once, then add particles.

    Filling a hole back in recovers a lower-order excitation. Filtering
    and deduplication occur on the final spatial occupations.
    """
    seen = {row.tobytes() for row in refs}
    extra = []
    nocc = np.count_nonzero(anchor)
    orbitals = np.arange(frozen, nmo)
    # A move back into a doubly occupied reference orbital must also
    # remove an electron there. Its final occupation has lower excitation
    # rank from that reference and was already considered.
    core = np.all(refs == 2, axis=0)
    particles = orbitals[~core[orbitals]]
    if not len(particles) or rank == 0:
        return refs.copy()
    if ddci2:
        external = np.all(refs == 0, axis=0)
    for order in (1, 2):
        moves = (particles[:, None] if order == 1 else
                 particles[np.array(np.triu_indices(len(particles))).T])
        costs = orbital_energy[moves].sum(axis=1)
        by_cost = np.argsort(costs, kind='stable')
        costs, moves = costs[by_cost], moves[by_cost]
        # Roundoff guard only for a prefilter. The final test is strict.
        guard = 1e-12*(1+abs(orbital_energy).sum())
        holes_seen = set()
        for ref in refs:
            delta = (ref-anchor) @ orbital_energy
            occ = orbitals[ref[orbitals] > 0]
            if not len(occ) or delta + costs[0] - order*max(orbital_energy[occ]) >= cutoff+guard:
                continue
            possible = ref[moves[:, 0]] < 2
            if order == 2:
                possible &= (ref[moves[:, 1]] < 2)
                possible &= (moves[:, 0] != moves[:, 1]) | (ref[moves[:, 0]] == 0)
            if not possible.any():
                continue
            candidates = moves[possible]
            energies = costs[possible]
            holes = occ[:, None] if order == 1 else occ[np.array(np.triu_indices(len(occ))).T]
            if order == 2:
                holes = holes[(holes[:, 0] != holes[:, 1]) | (ref[holes[:, 0]] == 2)]
            limit = cutoff+guard - delta + orbital_energy[holes].sum(axis=1)
            for h, count in zip(holes, np.searchsorted(energies, limit)):
                if not count:
                    continue
                residue = ref.copy()
                for i in h:
                    residue[i] -= 1
                key = residue.tobytes()
                if key in holes_seen:
                    continue
                holes_seen.add(key)
                p = candidates[:count]
                cfg = np.tile(residue, (len(p), 1))
                for col in p.T:
                    cfg[np.arange(len(p)), col] += 1
                keep = _spin_allowed(cfg, spin) & (cfg[:, nocc:].sum(axis=1) <= rank)
                # A BLAS dot product at the boundary can round differently
                # for the same configuration in different batches.
                energy = (cfg-anchor) @ orbital_energy
                for r in np.flatnonzero(np.abs(energy-cutoff) < guard):
                    energy[r] = fsum((cfg[r]-anchor)*orbital_energy)
                keep &= energy < cutoff
                if ddci2:
                    nhole = (2-cfg[:, core]).sum(axis=1)
                    keep &= nhole + cfg[:, external].sum(axis=1) <= 2
                for row in cfg[keep]:
                    key = row.tobytes()
                    if key in seen:
                        continue
                    seen.add(key)
                    extra.append(row.copy())
                    if len(seen) > max_det:
                        raise ValueError('configuration selection exceeds max_det')
    return np.vstack((refs, extra)) if extra else refs.copy()


def _determinants(occ, na, spin, max_det):
    # The union of all M=S determinants for each occupation is spin complete.
    nopen = np.count_nonzero(occ == 1, axis=1)
    sizes = [comb(int(k), int(k)//2-spin) for k in nopen]
    if sum(sizes) > max_det:
        raise ValueError(f'{sum(sizes)} selected determinants exceed max_det={max_det}')
    codes = np.concatenate([mrci._expand(row[None], na) for row in occ])
    if len(codes) != sum(sizes):
        raise RuntimeError('inconsistent determinant dimension')
    if not occ.shape[1]:
        return codes, np.array([0]), sparse.eye(1, format='csr'), np.array([0])
    ss = mrci._spin_square(codes, occ.shape[1], (na, na-2*spin))
    blocks, start = [], 0
    for k, size in zip(nopen, sizes):
        if size == 1:
            u = np.ones((1, 1))
        else:
            block = ss[start:start+size, start:start+size].toarray()
            eig, vec = np.linalg.eigh(block)
            u = vec[:, abs(eig-spin*(spin+1)) < 1e-8]
            expected = size - comb(int(k), int(k)//2-spin-1) if k > 2*spin else size
            if u.shape[1] != expected:
                raise RuntimeError('incomplete spin projection')
        blocks.append(u)
        start += size
    det_id = np.repeat(np.arange(len(occ)), sizes)
    csf_id = np.repeat(np.arange(len(occ)), [b.shape[1] for b in blocks])
    return codes, det_id, sparse.block_diag(blocks, format='csr'), csf_id


def _gram(data, active, backend):
    i, j = np.tril_indices(len(active))
    high, low = active[i], active[j]
    b = data.bkji[high*(high+1)//2 + low]
    if backend == 'gpu':
        import cupy as cp
        device = cp.asarray(b)
        gram = (device @ device.T).get()
    else:
        gram = b @ b.T
    return gram


def _correction(occ, base, j, k, det_id, up, param):
    """R2016 diagonal corrections for both Slater–Condon constructions."""
    delta = occ-base
    holes, parts = np.maximum(-delta, 0), np.maximum(delta, 0)
    coulomb = .5*(np.sum((delta@j)*delta, axis=1) - abs(delta)@np.diag(j))
    exchange = .5*np.sum((holes@k)*parts, axis=1)
    shifts = -param.p_j*coulomb - param.p_f*exchange
    # On two singly occupied orbitals E_ij E_ji = 1 - spin permutation.
    # Its determinant diagonal is one for unlike spins and zero otherwise.
    opened = occ[det_id] == 1
    unlike = np.sum(((opened & up)@k)*(opened & ~up), axis=1)
    return shifts[det_id] - param.p_f*unlike


def _intra(data, active, occ, base, codes, det_id, param, backend):
    """Eqs. (1), (6)-(8) in determinants, relative to the KS anchor."""
    n = len(active)
    eps = data.mo_energy[active]
    eri = ao2mo.restore(1, _gram(data, active, backend), n)
    # Subtract the closed-shell HF mean field of the retained orbitals.
    # This makes the entire anchor Fock matrix diagonal with KS energies.
    j = np.einsum('iijj->ij', eri)
    k = np.einsum('ijji->ij', eri)
    hf = np.einsum('pqii,i->pq', eri, base) - .5*np.einsum('piiq,i->pq', eri, base)
    h = np.diag(eps) - hf
    offset = base @ (eps - .5*np.diag(hf))
    mat = mrci._internal_matrix(codes, n, h, eri).tocoo()
    up = ((codes[:, None] >> np.arange(n, dtype=np.uint64)) & np.uint64(1)).astype(bool)
    corr = _correction(occ, base, j, k, det_id, up, param)
    same = det_id[mat.row] == det_id[mat.col]
    mat.data[same & (mat.row != mat.col)] *= 1-param.p_f
    return mat.tocsr() + sparse.diags(corr - offset)


@dataclass
class _Space:
    matrix: sparse.csr_matrix | None
    codes: np.ndarray
    projector: sparse.csr_matrix
    csf_id: np.ndarray
    active: np.ndarray
    singles: np.ndarray | None = None


def _build(data, configs, anchor, spin, param, max_det, backend, engine, ref_space=None):
    # Orbitals fixed at the anchor occupation cancel after normal ordering.
    active = np.flatnonzero(np.any(configs != anchor, axis=0))
    occ, base = configs[:, active], anchor[active]
    count = sum(comb(int(k), int(k)//2-spin) for k in np.count_nonzero(occ == 1, axis=1))
    if count > max_det:
        raise ValueError(f'{count} selected determinants exceed max_det={max_det}')
    if len(active) > 128:
        raise ValueError('more than 128 changing orbitals, reduce nmo or the selection window')
    if len(active) and (engine == 'links' or
                        (engine == 'auto' and (len(active) > 32 or count > 1500))):
        try:
            from . import _dftmrci_links
        except ImportError as err:
            if engine == 'links' or len(active) > 32 or count > 8000:
                raise ImportError('install electrolites[selected-ci] for DFT/MRCI links') from err
        else:
            reuse = None
            if (ref_space is not None and ref_space.singles is not None
                    and len(ref_space.codes)*3 >= count):
                reuse = (ref_space, active)
            mat, codes, u, csf_id, singles = _dftmrci_links.build(
                occ, base, data.mo_energy[active], _gram(data, active, backend),
                spin, param, _correction, reuse)
            return _Space(mat, codes, u, csf_id, active, singles)
    if len(active) > 32:
        raise ValueError("more than 32 changing orbitals, use engine='links'")
    na = int(base.sum())//2 + spin
    codes, det_id, u, csf_id = _determinants(occ, na, spin, max_det)
    if not len(active):
        return _Space(sparse.csr_matrix((1, 1)), codes, u, csf_id, active)
    raw = _intra(data, active, occ, base, codes, det_id, param, backend)
    mat = (u.T @ raw @ u).tocoo()
    # Spin-specific traces are invariant to a rotation of the CSFs.
    mean = np.bincount(csf_id, mat.diagonal()) / np.bincount(csf_id)
    left, right = csf_id[mat.row], csf_id[mat.col]
    cross = left != right
    mat.data[cross] *= param.damping(mean[left[cross]] - mean[right[cross]])
    matrix = mat.tocsr()
    matrix.eliminate_zeros()
    return _Space(matrix, codes, u, csf_id, active)


def _lanczos(matrix, nroots, tol, v0):
    """Balance long row slabs by the number of stored couplings."""
    options = dict(k=nroots, which='SA', tol=tol, v0=v0)
    threads = min(lib.num_threads(), matrix.nnz//500_000)
    if threads <= 1:
        return eigsh(matrix, **options)
    ptr, ind, data = matrix.indptr, matrix.indices, matrix.data
    cuts = np.searchsorted(ptr, np.linspace(0, matrix.nnz, threads+1))
    cuts[-1] = matrix.shape[0]
    blocks = []
    for lo, hi in zip(cuts, cuts[1:]):
        s = slice(ptr[lo], ptr[hi])
        blocks.append(sparse.csr_matrix((data[s], ind[s], ptr[lo:hi+1]-ptr[lo]),
                                        shape=(hi-lo, matrix.shape[1]), copy=False))
    with ThreadPoolExecutor(threads) as pool:
        def matvec(x):
            return np.concatenate(list(pool.map(lambda block: block @ x, blocks)))
        operator = LinearOperator(matrix.shape, matvec=matvec, dtype=matrix.dtype)
        return eigsh(operator, **options)


def _diagonalize(matrix, nroots, backend, tol):
    dim = matrix.shape[0]
    dense = dim <= 400 or 3*nroots >= dim
    if not dense:
        v0 = np.random.default_rng(0).normal(size=dim)
    if backend == 'gpu':
        import cupy as cp
        if dense:
            energies, vectors = cp.linalg.eigh(cp.asarray(matrix.toarray()))
        else:
            from cupyx.scipy.sparse import csr_matrix
            from cupyx.scipy.sparse.linalg import eigsh as cuda_eigsh
            energies, vectors = cuda_eigsh(csr_matrix(matrix), k=nroots, which='SA',
                                          tol=tol, v0=cp.asarray(v0))
        energies, vectors = energies[:nroots].get(), vectors[:, :nroots].get()
    elif dense:
        energies, vectors = linalg.eigh(matrix.toarray(), subset_by_index=[0, nroots-1])
    else:
        energies, vectors = _lanczos(matrix, nroots, tol, v0)
    if not dense:
        order = np.argsort(energies)
        energies, vectors = energies[order], vectors[:, order]
    residuals = np.linalg.norm(matrix@vectors - vectors*energies, axis=0)
    if not np.isfinite(residuals).all() or np.max(residuals) > max(1e-9, 50*tol):
        raise RuntimeError('DFT/MRCI eigensolver residual too large')
    return energies, vectors, residuals


@dataclass
class Result:
    """Spin S results. Root indices start at zero. Energies are in hartree."""
    data: Interface
    spin: int
    parameters: Parameters
    e_tot: np.ndarray
    e_ref: np.ndarray
    selection_limit: float
    configs: np.ndarray
    nref: int
    residuals: np.ndarray
    coefficients: np.ndarray
    space: _Space
    history: tuple[Iteration, ...] = ()
    stop_reason: str = 'single_pass'

    @property
    def excitation_ev(self):
        """Vertical energies relative to the lowest state of this spin."""
        return (self.e_tot-self.e_tot[0]) * nist.HARTREE2EV

    @property
    def weights(self):
        """Squared CSF amplitudes summed by configuration, one column per root."""
        total = np.zeros((len(self.configs), len(self.e_tot)))
        np.add.at(total, self.space.csf_id, self.coefficients**2)
        return total

    @property
    def reference_weight(self):
        return self.weights[:self.nref].sum(axis=0)

    @property
    def ncsf(self):
        return self.space.matrix.shape[0]

    @property
    def ndet(self):
        return len(self.space.codes)

    @property
    def engine(self):
        """Slater–Condon construction used in the final selected space."""
        return 'links' if self.space.singles is not None else 'residue'

    def overlap(self, other):
        """Signed CI overlaps on the same orbitals. Root phases are arbitrary."""
        if self.data is not other.data or self.spin != other.spin:
            raise ValueError('overlap requires the same Interface instance and spin')
        return _overlap(_expansion(self), _expansion(other))

    def rdm1(self, bra=0, ket=None):
        """Spin-summed MO density D[p,q] = <bra|sum_s a^+_ps a_qs|ket>."""
        if ket is None:
            ket = bra
        if not all(isinstance(i, Integral) and 0 <= i < len(self.e_tot) for i in (bra, ket)):
            raise IndexError('root index out of range')
        space = self.space
        n = len(space.active)
        dm = np.zeros_like(self.data.hcore)
        if bra == ket:
            np.fill_diagonal(dm[:self.data.nocc, :self.data.nocc], 2.)
        if space.singles is not None:
            weight = np.bincount(space.csf_id, self.coefficients[:, bra]*self.coefficients[:, ket])
            ci = space.projector @ self.coefficients[:, [bra, ket]]
            i, j, signed = space.singles.T
            pair = np.abs(signed)-1
            sign = np.sign(signed)
            left = np.bincount(pair, weights=ci[i, 0]*ci[j, 1]*sign, minlength=n*n)
            right = np.bincount(pair, weights=ci[j, 0]*ci[i, 1]*sign, minlength=n*n)
            block = left.reshape(n, n) + right.reshape(n, n).T
            np.fill_diagonal(block, weight @ self.configs[:, space.active])
            dm[np.ix_(space.active, space.active)] = block
        elif n:
            ci = space.projector @ self.coefficients[:, [bra, ket]]
            row, p, residue, sign = mrci._annihilate(space.codes, range(2*n))
            a, b = mrci._join(residue, residue)
            ok = p[a]//n == p[b]//n
            a, b = a[ok], b[ok]
            contrib = ci[row[a], 0] * ci[row[b], 1] * sign[a] * sign[b]
            pair = (p[a] % n)*n + p[b] % n
            block = np.bincount(pair, weights=contrib, minlength=n*n)
            dm[np.ix_(space.active, space.active)] = block.reshape(n, n)
        return dm

    def dipole(self, bra=0, ket=None):
        """Electric dipole or transition dipole in atomic units at the coordinate origin."""
        den = self.rdm1(bra, ket)
        mol, c = self.data.mol, self.data.mo_coeff
        value = -np.einsum('xpq,pq->x', mol.intor('int1e_r', comp=3), c @ den @ c.T)
        if ket is None or bra == ket:
            value += mol.atom_charges() @ mol.atom_coords()
        return value

    def oscillator_strength(self, initial=0):
        """Length-gauge oscillator strengths for absorption to each higher root."""
        if not isinstance(initial, Integral) or not 0 <= initial < len(self.e_tot):
            raise IndexError('root index out of range')
        f = np.zeros_like(self.e_tot)
        for i in range(initial+1, len(f)):
            mu = self.dipole(initial, i)
            f[i] = (2/3) * (self.e_tot[i]-self.e_tot[initial]) * (mu @ mu)
        return f

    def spectrum(self, grid_ev, fwhm=.2, initial=0):
        """Unit-area Gaussian broadening of absorption sticks in strength per eV."""
        grid = np.asarray(grid_ev, dtype=float)
        if grid.ndim != 1 or not np.isfinite(grid).all() or not np.isfinite(fwhm) or fwhm <= 0:
            raise ValueError('provide a finite energy grid and positive FWHM in eV')
        f = self.oscillator_strength(initial)
        x = self.excitation_ev - self.excitation_ev[initial]
        sigma = fwhm / np.sqrt(8*np.log(2))
        return np.exp(-.5*((grid[:, None]-x)/sigma)**2) @ f / (sigma*np.sqrt(2*np.pi))


def _key(configs):
    return frozenset(row.tobytes() for row in configs)


def _expansion(result):
    """Canonical full-MO amplitudes, grouped by configuration and alpha mask."""
    space, cfg = result.space, result.configs
    sizes = np.array([comb(int(k), int(k)//2-result.spin)
                      for k in np.count_nonzero(cfg == 1, axis=1)])
    amplitudes = space.projector @ result.coefficients
    if space.singles is None:
        # The residue construction sorts the packed beta word first.
        alpha = space.codes & np.uint64((1 << len(space.active))-1)
        labels = np.repeat(np.arange(len(cfg)), sizes)
        amplitudes = amplitudes[np.lexsort((alpha, labels))]
    # Inserting fixed doubly occupied orbitals into both spin strings
    # contributes one interchange for each preceding active electron.
    frozen = np.setdiff1d(np.arange(result.data.nocc), space.active)
    if len(frozen):
        later = len(frozen) - np.searchsorted(frozen, space.active)
        phase = 1 - 2*((cfg[:, space.active] @ later) % 2)
        amplitudes *= np.repeat(phase, sizes)[:, None]
    keys = np.ascontiguousarray(cfg).view(f'V{cfg.shape[1]}').ravel()
    return keys, np.append(0, np.cumsum(sizes)), amplitudes


def _overlap(left, right):
    _, i, j = np.intersect1d(left[0], right[0], assume_unique=True, return_indices=True)

    def rows(expansion, idx):
        _, ptr, vec = expansion
        sizes = ptr[idx+1]-ptr[idx]
        offsets = ptr[idx] + sizes - np.cumsum(sizes)
        return vec[np.repeat(offsets, sizes) + np.arange(sizes.sum())]

    return rows(left, i).T @ rows(right, j)


def _update(result, weights, settings):
    if settings.criterion == 'configuration':
        score = weights.max(axis=1)
    else:
        score = np.zeros(len(weights))
        np.maximum.at(score, result.space.csf_id, np.max(result.coefficients**2, axis=1))
    keep = score >= settings.amplitude**2
    if settings.nested:
        keep[:result.nref] = True
    # Lower the threshold just enough for the next reference eigenproblem.
    count = np.bincount(result.space.csf_id)
    if count[keep].sum() < len(result.e_tot):
        order = np.argsort(-score)
        boundary = np.searchsorted(np.cumsum(count[order]), len(result.e_tot))
        keep |= score >= score[order[boundary]]
    return result.configs[keep]


def _prepare_inputs(source, ncas, nelecas, spin, nroots, refs, model, auxbasis, frozen,
                    nmo, window, ddci2, max_det, backend, tol, max_rank):
    """Validate the common R2016 orbital, reference and SD selection inputs."""
    if (not all(isinstance(i, Integral) for i in (ncas, nelecas, spin, nroots, frozen, max_det))
            or min(ncas, nelecas, spin, frozen) < 0 or min(nroots, max_det) < 1):
        raise ValueError('invalid CAS, spin, frozen orbitals, root count or determinant limit')
    if backend not in ('cpu', 'gpu') or not np.isfinite(tol) or tol <= 0:
        raise ValueError('invalid backend or solver tolerance')
    if max_rank is not None and (not isinstance(max_rank, Integral) or max_rank < 0):
        raise ValueError('max_rank must be a nonnegative integer')
    if not isinstance(ddci2, bool):
        raise ValueError('ddci2 must be boolean')
    if isinstance(model, Parameters):
        param = model
    else:
        param = {'r2016': R2016, 'r2016_short': R2016_SHORT}.get(model)
        if param is None:
            raise ValueError('expected r2016, r2016_short or Parameters')
    if window is None:
        window = param.window
    if np.isnan(window) or window < 0:
        raise ValueError('selection window must be non-negative')
    if isinstance(source, Interface):
        if auxbasis is not None:
            raise ValueError('Interface already contains its RI-C integrals')
        data = source
        data.validate()
    else:
        data = from_rks(source, auxbasis, backend=backend)
    if nmo is None:
        nmo = data.mol.nao
    if not isinstance(nmo, Integral):
        raise ValueError('nmo must be an integer')
    anchor = 2*(np.arange(data.mol.nao) < data.nocc).astype(np.int8)
    rank = 2*data.nocc if max_rank is None else max_rank
    ref = _references(anchor, ncas, nelecas, refs, spin, frozen, nmo, max_det, rank)
    return data, anchor, ref, param, nmo, window, rank


def kernel(source, ncas, nelecas, *, spin=0, nroots=1, refs=None,
           model='r2016', auxbasis=None, frozen=0, nmo=None, window=None,
           ddci2=False, max_det=8000, backend='cpu', tol=1e-10, engine='auto',
           max_rank=None, refinement=None):
    """Build and solve a spin-complete, selected MRCI-SD from a BHLYP anchor.

    `source` is an Interface or a converged canonical RKS calculation.
    `auxbasis` specifies the RI-C basis for RKS input. `spin` is S.
    The CAS straddles the occupied-virtual boundary. Pass `refs` to select
    explicit active occupations. Keep the lowest `nmo` orbitals and freeze
    the first `frozen` occupied orbitals during configuration generation.
    With `ddci2=True`, at most two holes in always-doubly-occupied MOs
    plus electrons in always-empty MOs of the reference space are allowed.

    `model` is 'r2016', 'r2016_short', or an explicit Parameters instance.
    The selection window defaults to that parametrization's fitted cutoff.
    Override it (in hartree) for convergence tests, e.g. window=np.inf.
    The optional 'links' engine uses Numba and handles up to 128 changing
    orbitals. 'residue' uses the NumPy N-1 and N-2 string joins (up to 32).
    'auto' prefers links for larger problems when installed.
    `max_rank` bounds electrons promoted out of the occupied KS space,
    including in the CAS. Pass a `Refinement` to update references.
    """
    if engine not in ('auto', 'residue', 'links'):
        raise ValueError('invalid Slater–Condon engine')
    if refinement is not None and not isinstance(refinement, Refinement):
        raise ValueError('expected Refinement settings or None')
    if refinement is not None and refinement.criterion == 'csf':
        if engine == 'residue':
            raise ValueError('individual CSF selection requires the genealogical links engine')
        engine = 'links'
    data, anchor, ref, param, nmo, window, rank = _prepare_inputs(
        source, ncas, nelecas, spin, nroots, refs, model, auxbasis, frozen,
        nmo, window, ddci2, max_det, backend, tol, max_rank)
    def solve(current, retained):
        return _solve(data, current, anchor, spin, param, max_det, backend, engine,
                      nroots, window, tol, frozen, nmo, ddci2, rank, retained)
    return _refine(solve, ref, refinement)


def _refine(solve, ref, refinement):
    """Follow variational roots across reference and configuration changes."""
    previous = retained = None
    history, visited = [], set()
    while True:
        visited.add(_key(ref))
        result = solve(ref, retained)
        if refinement is None:
            return result
        current = _expansion(result)
        overlap = assignment = None
        if previous is not None:
            overlap = _overlap(previous, current)
            assignment = linear_sum_assignment(-overlap**2)[1]
        weights = result.weights
        ref_weight = weights[:len(ref)].sum(axis=0)
        history.append(Iteration(result.nref, result.ncsf, result.ndet, result.e_ref,
                                 result.e_tot, result.residuals, ref_weight, overlap, assignment))
        if previous is not None and min(ref_weight) >= refinement.target_weight:
            result.stop_reason = 'target_weight'
            break
        if len(history) == refinement.max_cycles:
            result.stop_reason = 'max_cycles'
            break
        updated = _update(result, weights, refinement)
        if _key(updated) in visited:
            result.stop_reason = 'stationary' if _key(updated) == _key(ref) else 'repeated'
            break
        previous = current
        retained = result.configs if refinement.nested else None
        ref = updated
        del result
    result.history = tuple(history)
    return result


def _solve(data, ref, anchor, spin, param, max_det, backend, engine, nroots,
           window, tol, frozen, nmo, ddci2, rank, retained):
    ref_space = _build(data, ref, anchor, spin, param, max_det, backend, engine)
    nrefroot = min(nroots, ref_space.matrix.shape[0])
    if nrefroot < nroots and np.isfinite(window):
        raise ValueError('finite selection needs at least nroots reference CSFs')
    ref_e, coeff, residuals = _diagonalize(ref_space.matrix, nrefroot, backend, tol)
    cutoff = float(ref_e[-1] + window)
    configs = _select(ref, anchor, data.mo_energy, spin, frozen, nmo, cutoff, max_det, ddci2, rank)
    if retained is not None:
        seen = _key(configs)
        extra = [row for row in retained if row.tobytes() not in seen]
        if extra:
            configs = np.vstack((configs, extra))
    if len(configs) == len(ref):
        space, energies = ref_space, ref_e
    else:
        space = _build(data, configs, anchor, spin, param, max_det, backend, engine, ref_space)
        del ref_space
    if space.matrix.shape[0] < nroots:
        raise ValueError('fewer selected CSFs than requested roots')
    if len(configs) != len(ref):
        energies, coeff, residuals = _diagonalize(space.matrix, nroots, backend, tol)
    return Result(data, spin, param, energies + data.e_tot, ref_e + data.e_tot,
                  cutoff, configs, len(ref), residuals, coeff, space)
