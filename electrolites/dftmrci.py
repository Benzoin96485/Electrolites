"""Spin-adapted DFT/MRCI for a closed-shell BHLYP anchor.

Lyskov, Kleinschmidt and Marian, JCP 144, 034104 (2016), Eqs. (6)-(10).
See docs/M5_DFT_MRCI.md for conventions, validation and limits.

    from electrolites import dftmrci
    result = dftmrci.kernel(mf, 4, 4, nroots=4, auxbasis='def2-svp-ri')
    print(result.excitation_ev, result.oscillator_strength())
"""
from dataclasses import dataclass
from itertools import combinations, combinations_with_replacement
from math import comb
from numbers import Integral

import numpy as np
from pyscf import ao2mo
from pyscf.data import nist
from scipy import linalg, sparse
from scipy.sparse.linalg import eigsh

from . import mrci
from .dftmrci_io import Interface, from_rks

__all__ = ['Parameters', 'R2016', 'R2016_SHORT', 'Result', 'kernel']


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


def _spin_allowed(cfg, spin):
    return np.count_nonzero(cfg == 1, axis=1) >= 2*spin


def _references(anchor, ncas, nelecas, refs, spin, frozen, nmo, max_det):
    start = np.count_nonzero(anchor) - nelecas//2
    if (nelecas % 2 or not 0 <= nelecas <= 2*ncas or not 0 <= frozen <= start
            or not start+ncas <= nmo <= len(anchor)):
        raise ValueError('incompatible CAS, frozen core, or MO range for closed-shell anchor')
    if refs is None:
        if nelecas < 2*spin or ncas*2 - nelecas < 2*spin:
            raise ValueError('CAS contains no configurations for the requested spin')
        if comb(ncas, nelecas//2+spin)*comb(ncas, nelecas//2-spin) > max_det:
            raise ValueError('CAS exceeds max_det, provide a smaller CAS or explicit refs')
        # Generate only configurations admitting M=S. This also bounds the
        # work for large high-spin spaces by the determinant count above.
        def strings(k):
            rows = np.zeros((comb(ncas, k), ncas), dtype=np.int8)
            for i, cols in enumerate(combinations(range(ncas), k)):
                rows[i, list(cols)] = 1
            return rows
        a, b = strings(nelecas//2+spin), strings(nelecas//2-spin)
        refs = (a[:, None, :] + b[None, :, :]).reshape(len(a)*len(b), ncas)
        refs = np.unique(refs, axis=0)
    else:
        refs = np.asarray(refs)
        if (refs.ndim != 2 or refs.shape[1] != ncas or not np.isin(refs, [0, 1, 2]).all()
                or not np.all(refs.sum(axis=1) == nelecas)):
            raise ValueError('invalid active-space reference occupations')
        refs = np.unique(refs, axis=0)
    refs = refs[_spin_allowed(refs, spin)]
    if not len(refs):
        raise ValueError('no reference configurations for this spin')
    full = np.tile(anchor, (len(refs), 1))
    full[:, start:start+ncas] = refs
    return full


def _pairs(indices, capacity):
    return np.array([(i, j) for i, j in combinations_with_replacement(indices, 2)
                     if i != j or capacity[i] >= 2], dtype=int).reshape(-1, 2)


def _select(refs, anchor, orbital_energy, spin, frozen, nmo, cutoff, max_det, ddci2):
    """Form the union of singles and doubles. Apply Eq. (10) before CI."""
    seen = {row.tobytes() for row in refs}
    extra = []
    orbitals = np.arange(frozen, nmo)
    if ddci2:
        core = np.all(refs == 2, axis=0)
        external = np.all(refs == 0, axis=0)
    for ref in refs:
        delta = (ref-anchor) @ orbital_energy
        occ = orbitals[ref[orbitals] > 0]
        virt = orbitals[ref[orbitals] < 2]
        for order in (1, 2):
            holes = occ[:, None] if order == 1 else _pairs(occ, ref)
            parts = virt[:, None] if order == 1 else _pairs(virt, 2-ref)
            costs = orbital_energy[parts].sum(axis=1)
            for h in holes:
                allowed = costs < cutoff - delta + orbital_energy[h].sum()
                if not allowed.any():
                    continue
                p = parts[allowed]
                cfg = np.tile(ref, (len(p), 1))
                for k in range(order):
                    cfg[:, h[k]] -= 1
                    cfg[np.arange(len(p)), p[:, k]] += 1
                if ddci2 and order == 2:
                    nhole = (2-cfg[:, core]).sum(axis=1)
                    cfg = cfg[nhole + cfg[:, external].sum(axis=1) <= 2]
                for row in cfg[_spin_allowed(cfg, spin)]:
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


def _eri(data, active, backend):
    i, j = np.tril_indices(len(active))
    high, low = active[i], active[j]
    b = data.bkji[high*(high+1)//2 + low]
    if backend == 'gpu':
        import cupy as cp
        device = cp.asarray(b)
        gram = (device @ device.T).get()
    else:
        gram = b @ b.T
    return ao2mo.restore(1, gram, len(active))


def _intra(data, active, occ, base, codes, det_id, param, backend):
    """Eqs. (1), (6)-(8) in determinants, relative to the KS anchor."""
    n = len(active)
    eps = data.mo_energy[active]
    eri = _eri(data, active, backend)
    # Subtract the closed-shell HF mean field of the retained orbitals.
    # This makes the entire anchor Fock matrix diagonal with KS energies.
    j = np.einsum('iijj->ij', eri)
    k = np.einsum('ijji->ij', eri)
    hf = np.einsum('pqii,i->pq', eri, base) - .5*np.einsum('piiq,i->pq', eri, base)
    h = np.diag(eps) - hf
    offset = base @ (eps - .5*np.diag(hf))
    mat = mrci._internal_matrix(codes, n, h, eri).tocoo()
    # Each twice occupied hole or particle contributes one self-pair.
    delta = occ-base
    holes, parts = np.maximum(-delta, 0), np.maximum(delta, 0)
    coulomb = .5*(np.sum((delta@j)*delta, axis=1) - abs(delta)@np.diag(j))
    exchange = .5*np.sum((holes@k)*parts, axis=1)
    shifts = -param.p_j*coulomb - param.p_f*exchange
    # On two singly occupied orbitals E_ij E_ji = 1 - spin permutation.
    # Its determinant diagonal is one for unlike spins and zero otherwise.
    up = ((codes[:, None] >> np.arange(n, dtype=np.uint64)) & np.uint64(1)).astype(bool)
    opened = occ[det_id] == 1
    unlike = np.sum(((opened & up)@k)*(opened & ~up), axis=1)
    same = det_id[mat.row] == det_id[mat.col]
    mat.data[same & (mat.row != mat.col)] *= 1-param.p_f
    return mat.tocsr() + sparse.diags(shifts[det_id] - param.p_f*unlike - offset)


@dataclass
class _Space:
    matrix: sparse.csr_matrix
    codes: np.ndarray
    projector: sparse.csr_matrix
    csf_id: np.ndarray
    active: np.ndarray


def _build(data, configs, anchor, spin, param, max_det, backend):
    # Orbitals fixed at the anchor occupation cancel after normal ordering.
    active = np.flatnonzero(np.any(configs != anchor, axis=0))
    if len(active) > 32:
        raise ValueError('more than 32 changing orbitals, reduce nmo or the selection window')
    occ, base = configs[:, active], anchor[active]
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


def _diagonalize(matrix, nroots, backend, tol):
    dim = matrix.shape[0]
    if backend == 'gpu':
        import cupy as cp
        energies, vectors = cp.linalg.eigh(cp.asarray(matrix.toarray()))
        energies, vectors = energies[:nroots].get(), vectors[:, :nroots].get()
    elif dim <= 400 or 3*nroots >= dim:
        energies, vectors = linalg.eigh(matrix.toarray(), subset_by_index=[0, nroots-1])
    else:
        v0 = np.random.default_rng(0).normal(size=dim)
        energies, vectors = eigsh(matrix, k=nroots, which='SA', tol=tol, v0=v0)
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
        if n:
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


def kernel(source, ncas, nelecas, *, spin=0, nroots=1, refs=None,
           model='r2016', auxbasis=None, frozen=0, nmo=None, window=None,
           ddci2=False, max_det=8000, backend='cpu', tol=1e-10):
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
    """
    if (not all(isinstance(i, Integral) for i in (ncas, nelecas, spin, nroots, frozen, max_det))
            or min(ncas, nelecas, spin, frozen) < 0 or min(nroots, max_det) < 1):
        raise ValueError('invalid CAS, spin, frozen orbitals, root count or determinant limit')
    if backend not in ('cpu', 'gpu') or not np.isfinite(tol) or tol <= 0:
        raise ValueError('invalid backend or solver tolerance')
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
    ref = _references(anchor, ncas, nelecas, refs, spin, frozen, nmo, max_det)
    ref_space = _build(data, ref, anchor, spin, param, max_det, backend)
    nrefroot = min(nroots, ref_space.matrix.shape[0])
    if nrefroot < nroots and np.isfinite(window):
        raise ValueError('finite selection needs at least nroots reference CSFs')
    ref_e, _, _ = _diagonalize(ref_space.matrix, nrefroot, backend, tol)
    cutoff = float(ref_e[-1] + window)
    configs = _select(ref, anchor, data.mo_energy, spin, frozen, nmo, cutoff, max_det, ddci2)
    space = (ref_space if len(configs) == len(ref) else
             _build(data, configs, anchor, spin, param, max_det, backend))
    if space.matrix.shape[0] < nroots:
        raise ValueError('fewer selected CSFs than requested roots')
    energies, coeff, residuals = _diagonalize(space.matrix, nroots, backend, tol)
    return Result(data, spin, param, energies + data.e_tot, ref_e + data.e_tot,
                  cutoff, configs, len(ref), residuals, coeff, space)
