"""Spin levels, projected properties and orbital analysis of exchange couplings.

Complements ``electrolites.exchange`` (collinear determinants and the fit of
H = E0 - 2 sum_ij J_ij S_i . S_j):

* ``spin_levels`` diagonalizes this Hamiltonian for any number of centers,
* ``site_hyperfine`` and ``project`` turn determinant properties into those
  of a pure spin level,
* ``magnetic_orbitals`` gives the corresponding orbitals of a determinant
  and their overlap for each pair of centers,
* ``generalized_projection`` fits J with the <S_i . S_j> that follow from the
  computed <S^2> (Shoji et al.),
* ``recompose`` and ``decompose`` separate J into direct exchange, kinetic
  exchange and spin polarization.

See docs/M3_EXCHANGE_ANALYSIS.md.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import scipy.sparse as sp
from pyscf import lib
from pyscf.data.nist import HARTREE2WAVENUMBER
from scipy.optimize import linear_sum_assignment

from ._population import array_module, host, real_array
from .exchange import ExchangeFit, _centers, _design, _model, _orientations, fit_exchange

__all__ = ['spin_levels', 'site_hyperfine', 'project', 'corresponding_orbitals',
           'magnetic_orbitals', 'generalized_projection', 'hubbard_parameters',
           'recompose', 'decompose']


# ------------------------------------------- J from computed <S_i . S_j>
@dataclass
class ProjectedFit(ExchangeFit):
    """``ExchangeFit`` with spin correlations from <S^2>, for each entry of ``pairs``.

    ``antiparallel``: <S_i . S_j> in the states where i and j are antiparallel.
    ``overlap_square``: the T^2 of eq 8 of Shoji et al. for 2 min(S) bonds.
    ``polarization``: the constant excess of <S^2>.  ``square_residuals``: observed
    minus fitted <S^2>.
    """
    antiparallel: np.ndarray
    overlap_square: np.ndarray
    polarization: float
    square_residuals: np.ndarray

    @property
    def pair_energies(self):
        i, j = np.array(self.pairs).T
        parallel = self.signs[:, i]*self.signs[:, j] > 0
        dot = np.where(parallel, self.spins[i]*self.spins[j], self.antiparallel)
        return -2*dot*self.couplings/HARTREE2WAVENUMBER


def generalized_projection(calc, spin_square=None):
    """J of a network with the overlap of the magnetic orbitals (GP method).

    ``calc`` comes from ``multicenter_exchange``, or pass an ``ExchangeFit`` and
    ``spin_square``.  Parallel spins have <S_i . S_j> = S_i S_j.  The value for
    antiparallel spins is one unknown for each fitted pair.  It follows from
    <S^2> = sum_i S_i(S_i+1) + 2 sum_ij <S_i . S_j> + constant by least
    squares.  Pairs outside the fit keep -S_i S_j.  For two centers the result
    is the formula of Yamaguchi.
    """
    fit, square = (calc, spin_square) if spin_square is not None else (calc.fit, calc.spin_square)
    square = np.asarray(square, dtype=float)
    if square.shape != (len(fit.signs),) or not np.isfinite(square).all():
        raise ValueError('give one finite <S^2> per state')
    s, signs = fit.spins, fit.signs
    full = np.array(list(combinations(range(len(s)), 2)))
    i, j = full.T
    dot = signs[:, i]*signs[:, j]*s[i]*s[j]
    fitted = [tuple(b) in fit.pairs for b in full]
    order = [fit.pairs.index(tuple(b)) for b in full[fitted]]
    anti = np.zeros((len(signs), len(fit.pairs)))
    anti[:, order] = dot[:, fitted] < 0
    known = np.where((dot < 0) & fitted, 0, dot)
    x = np.column_stack((np.ones(len(signs)), 2*anti))
    y = square-(s*(s+1)).sum()-2*known.sum(axis=1)
    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError('the states do not define all antiparallel correlations')
    a, b = np.array(fit.pairs).T
    nominal, value = s[a]*s[b], beta[1:]
    if np.any(nominal-value <= 0):
        raise ValueError('a computed <S_i . S_j> does not describe antiparallel spins')
    # Every column of the nominal fit is an affine function of the new one.
    couplings = fit.couplings*2*nominal/(nominal-value)
    offset = fit.offset+np.sum(couplings*(nominal+value))/HARTREE2WAVENUMBER
    return ProjectedFit(s, signs, fit.pairs, fit.energies, float(offset), couplings, fit.residuals,
                        fit.singular_values, value, -(value+nominal)/np.minimum(s[a], s[b]),
                        float(beta[0]), y-x @ beta)


# ------------------------------------------------------- Heisenberg levels
@dataclass
class SpinLevels:
    """Eigenstates sorted by energy, one row per level (S, E).

    ``energies`` (cm^-1) are relative to E0 and ``total`` (Eh) contains E0.
    ``count`` is the number of multiplets in the level.  ``projection`` holds
    c_i = <S_i . S>/S(S+1) (zero for S = 0) and ``correlation`` <S_i . S_j>,
    both averaged over the multiplets of a degenerate level.
    """
    spins: np.ndarray
    J: np.ndarray
    offset: float
    S: np.ndarray
    energies: np.ndarray
    count: np.ndarray
    projection: np.ndarray
    correlation: np.ndarray

    @property
    def total(self):
        return self.offset+self.energies/HARTREE2WAVENUMBER

    def populations(self, temperature):
        """Boltzmann weight of each level with its 2S+1 components."""
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError('the temperature must be positive')
        kt = 0.695034800*temperature                     # cm^-1
        w = self.count*(2*self.S+1)*np.exp(-(self.energies-self.energies.min())/kt)
        return w/w.sum()


def _site_operators(spins):
    """S_z (diagonals) and S_+ (sparse) of each center in the product basis."""
    dims = np.rint(2*spins).astype(int)+1
    sz, sp_ = [], []
    for k, s in enumerate(spins):
        m = s-np.arange(dims[k])
        up = sp.diags(np.sqrt(s*(s+1)-m[1:]*(m[1:]+1)), 1, shape=(dims[k],)*2)
        left, right = int(np.prod(dims[:k])), int(np.prod(dims[k+1:]))
        sz.append(np.kron(np.kron(np.ones(left), m), np.ones(right)))
        sp_.append(sp.kron(sp.kron(sp.identity(left), up), sp.identity(right)).tocsr())
    return sz, sp_


def spin_levels(spins, J=None, *, offset=0., degeneracy_tol=1e-6, max_block=4000):
    """Exact levels of H = E0 - 2 sum_{i<j} J_ij S_i . S_j (J in cm^-1).

    ``J`` is a symmetric matrix, or pass an ``ExchangeFit`` as ``spins`` and
    leave out ``J``.  Every total spin S is solved in the space of states
    with M = S that S_+ annihilates, so each multiplet appears once and has
    an exact S.  Levels of one S within ``degeneracy_tol`` (cm^-1) are merged.
    ``max_block`` limits the number of product states of one M.
    """
    if hasattr(spins, 'couplings'):
        spins, J, offset = spins.spins, spins.J, spins.offset
    s, bonds = _model(spins, None)
    J = np.asarray(np.nan if J is None else J)
    if (J.shape != (len(s),)*2 or np.iscomplexobj(J) or not np.isfinite(J).all()
            or not np.allclose(J, J.T, atol=1e-10, rtol=0)):
        raise ValueError('J must be a finite symmetric matrix with one row per center')
    J = np.asarray(J, dtype=float)
    if not np.isfinite(degeneracy_tol) or degeneracy_tol < 0:
        raise ValueError('degeneracy_tol must be finite and nonnegative')
    # Count the largest block before building any operator.
    count = np.ones(1)
    for x in s:
        count = np.convolve(count, np.ones(int(round(2*x))+1))
    if count.max() > max_block:
        raise ValueError(f'{int(count.max())} product states of one M exceed max_block={max_block}')
    sz, raising = _site_operators(s)
    twice_m = np.rint(2*sum(sz)).astype(int)
    total_up = sum(raising).tocsr()
    dots = []
    for i, j in bonds:
        flip = raising[i] @ raising[j].T
        dots.append((sp.diags(sz[i]*sz[j])+.5*(flip+flip.T)).tocsr())
    rows = []
    for twice in range(twice_m.max(), -1, -2):
        S = .5*twice
        idx = np.flatnonzero(twice_m == twice)
        above = np.flatnonzero(twice_m == twice+2)
        basis = np.eye(len(idx))
        if len(above):
            up = total_up[above][:, idx].toarray()
            # S_+ has full row rank for M >= 0: the null space is the rest.
            basis = np.linalg.svd(up, full_matrices=True)[2][len(above):].T
        if not basis.shape[1]:
            continue
        local = [basis.T @ (d[idx][:, idx] @ basis) for d in dots]
        e, v = np.linalg.eigh(sum(-2*J[b]*x for b, x in zip(bonds, local)))
        start = 0
        for stop in range(1, len(e)+1):
            if stop < len(e) and e[stop]-e[stop-1] <= degeneracy_tol:
                continue
            c = v[:, start:stop]
            corr = np.diag(s*(s+1))
            for (i, j), x in zip(bonds, local):
                corr[i, j] = corr[j, i] = np.einsum('ip,ij,jp->', c, x, c)/(stop-start)
            proj = corr.sum(axis=1)/(S*(S+1)) if S else np.zeros(len(s))
            rows.append((e[start:stop].mean(), S, stop-start, proj, corr))
            start = stop
    rows.sort(key=lambda r: (r[0], r[1]))
    e, S, n, proj, corr = zip(*rows)
    return SpinLevels(s, J, float(offset), np.array(S), np.array(e), np.array(n),
                      np.array(proj), np.array(corr))


# ---------------------------------------------------- projected properties
def _spin_tensors(calc, nuclei):
    """2M A (MHz) of each determinant, an expectation value of its spin density."""
    from . import efg_hfc
    if not calc.states:
        raise ValueError('run multicenter_exchange with keep_states=True')
    # Any open-shell object fixes the prefactor, which is removed again.
    ref = max(calc.states, key=lambda mf: mf.mol.spin)
    out = []
    for mf in calc.states:
        res = efg_hfc.hfc(ref, atoms=nuclei, dm=mf.make_rdm1(), verbose=0)
        out.append([ref.mol.spin*r['A'] for r in res])
    return np.array(out)


def site_hyperfine(calc, nuclei, *, owners=None, state=None):
    """Site hyperfine tensors a_iN (MHz) and the residual of their definition.

    Default: a least-squares fit of 2M A_N(state) = sum_i 2 sign_i S_i a_iN over
    all determinants of ``multicenter_exchange(..., keep_states=True)``.
    Returns an array (center, nucleus, 3, 3) and the largest residual.

    ``owners`` (one center index per nucleus) with one ``state`` uses the
    conventional single-determinant form a_iN = A_N M/(sign_i S_i) instead.
    """
    spins, signs = calc.fit.spins, calc.fit.signs
    raw = _spin_tensors(calc, nuclei)
    if owners is None:
        if state is not None:
            raise ValueError('state needs owners')
        x = 2*signs*spins
        flat = raw.reshape(len(raw), -1)
        a, _, rank, _ = np.linalg.lstsq(x, flat, rcond=None)
        if rank != len(spins):
            raise ValueError('the determinants do not define all site tensors')
        return a.reshape(len(spins), *raw.shape[1:]), float(abs(x @ a-flat).max())
    if state is None or len(owners) != raw.shape[1] or not set(owners) <= set(range(len(spins))):
        raise ValueError('give one center per nucleus and the index of one state')
    a = np.zeros((len(spins), *raw.shape[1:]))
    for n, i in enumerate(owners):
        a[i, n] = raw[state, n]/(2*signs[state, i]*spins[i])
    return a, 0.


def project(levels, site_values, level=0):
    """Property sum_i c_i a_i of one level, for site values with the center axis first.

    Valid for the operator sum_i a_i S_i in an isolated multiplet with S > 0.
    """
    if levels.S[level] == 0:
        raise ValueError('a level with S = 0 has no spin projection')
    a = np.asarray(site_values, dtype=float)
    if a.shape[:1] != (len(levels.spins),):
        raise ValueError('give one site value per center')
    return np.tensordot(levels.projection[level], a, axes=1)


# -------------------------------------------------------- orbital analysis
def corresponding_orbitals(ca, cb, s):
    """Overlaps in descending order and the paired orbitals of two occupied sets.

    Column k of the second set overlaps only with column k of the first.  The
    remaining columns of the first set are unpaired.
    """
    if ca.shape[1] < cb.shape[1]:
        raise ValueError('UCO: expects N_alpha >= N_beta')
    xp = array_module(ca)
    if not cb.shape[1]:
        return np.zeros(0), ca, cb
    u, sigma, vh = xp.linalg.svd(ca.T @ s @ cb, full_matrices=True)
    return host(sigma), ca @ u, cb @ vh.T


def _unrestricted_orbitals(mf):
    if getattr(mf.mo_coeff, 'ndim', 3) != 3 and not isinstance(mf.mo_coeff, (tuple, list)):
        raise ValueError('a UHF/UKS determinant is required')
    if not mf.converged:
        raise ValueError('converge the SCF first')
    xp = array_module(mf.mo_coeff[0])
    c = [real_array(xp, mf.mo_coeff[k], 'orbitals') for k in (0, 1)]
    occ = [host(mf.mo_occ[k]) for k in (0, 1)]
    if not all(np.isin(o, (0, 1)).all() for o in occ):
        raise ValueError('integer occupations are required')
    return xp, [x[:, xp.asarray(o > 0)] for x, o in zip(c, occ)]


def _center_weights(mol, c, s, centers):
    """Loewdin population of each orbital on each center, (center, orbital)."""
    e, u = np.linalg.eigh(s)
    x = ((u*np.sqrt(e)) @ u.T @ c)**2
    atom = np.array([x[a:b].sum(axis=0) for _, _, a, b in mol.aoslice_by_atom()])
    return np.array([atom[list(k)].sum(axis=0) for k in centers])


def _localize(mol, c):
    """Pipek-Mezey orbitals (Mulliken charges) that are stable to Jacobi rotations."""
    if c.shape[1] < 2:
        return c
    from pyscf.lo import PipekMezey
    loc = PipekMezey(mol, c, pop_method='mulliken')
    loc.verbose, loc.conv_tol = 0, 1e-12
    c = loc.kernel()
    for _ in range(10):
        stable, trial = loc.stability_jacobi()
        if stable:
            return c
        c = loc.kernel(trial)
    raise RuntimeError('the localization of the magnetic orbitals did not converge')


@dataclass
class MagneticOrbitals:
    """Corresponding-orbital analysis of one determinant.

    ``sigma``: all overlaps, descending.  ``magnetic``: positions of the
    magnetic pairs in ``sigma``.  ``weights_a``/``weights_b``: Loewdin center
    populations (pair, center) of their two partners.  ``local_a``/``local_b``:
    localized magnetic orbitals (host) that belong to the centers ``site_a`` and
    ``site_b``.  ``overlap`` is their overlap matrix and ``pair_square``
    (center, center) the sum of its squares for each pair of centers.
    ``spin_square`` = S_z(S_z+1) + N_beta - sum sigma^2.
    """
    sigma: np.ndarray
    magnetic: np.ndarray
    weights_a: np.ndarray
    weights_b: np.ndarray
    local_a: np.ndarray
    local_b: np.ndarray
    site_a: np.ndarray
    site_b: np.ndarray
    overlap: np.ndarray
    pair_square: np.ndarray
    core_deficit: float
    spin_square: float


def magnetic_orbitals(mf, centers, *, threshold=.85):
    """Corresponding orbitals and their overlaps for each pair of centers.

    Pairs with an overlap below ``threshold`` and the unpaired orbitals are
    magnetic.  Their two spin sets are localized separately.  The localized
    overlaps satisfy sum_{i<=j} pair_square = sum over magnetic pairs of sigma^2.
    ``core_deficit`` is sum(1 - sigma^2) of the other pairs.
    """
    xp, (ca, cb) = _unrestricted_orbitals(mf)
    centers = _centers(mf.mol, centers)
    s = xp.asarray(mf.get_ovlp())
    sigma, a, b = corresponding_orbitals(ca, cb, s)
    nb = len(sigma)
    if not 0 < threshold <= 1:
        raise ValueError('threshold must be between 0 and 1')
    mag = np.flatnonzero(sigma < threshold)
    a, b, sh = host(a), host(b), host(s)
    mol = mf.mol
    pair_a, pair_b = a[:, mag], b[:, mag]
    la, lb = _localize(mol, np.hstack([pair_a, a[:, nb:]])), _localize(mol, pair_b)
    ia, ib = (np.argmax(_center_weights(mol, c, sh, centers), axis=0) for c in (la, lb))
    ov = la.T @ sh @ lb
    square = np.zeros((len(centers),)*2)
    np.add.at(square, (ia[:, None], ib[None]), ov**2)
    sz = .5*(a.shape[1]-nb)
    rest = np.delete(sigma, mag)
    return MagneticOrbitals(
        sigma, mag, _center_weights(mol, pair_a, sh, centers).T,
        _center_weights(mol, pair_b, sh, centers).T, la, lb, ia, ib, ov, square+square.T
        -np.diag(square.diagonal()), float((1-rest**2).sum()), float(sz*(sz+1)+nb-(sigma**2).sum()))


# ------------------------------------------------------- decomposition of J
@dataclass
class ExchangeDecomposition:
    """Contributions to J in cm^-1 and the determinants behind them.

    ``direct``, ``kinetic``, ``polarization`` and ``sum`` follow ``pairs`` and use
    the product-state fit with nominal spins.  With one high-spin and one
    broken-symmetry determinant on two centers, ``yamaguchi`` holds the four
    values of the separate ORCA 7 manual section 5.29 projection. Otherwise
    it is empty.
    ``energies`` and ``spin_square`` are dictionaries of arrays in the order of
    ``signs``: 'nopt' (reference orbitals), 'core' (nonmagnetic orbitals frozen)
    and 'magnetic' (magnetic orbitals frozen).
    """
    pairs: tuple
    signs: np.ndarray
    direct: np.ndarray
    kinetic: np.ndarray
    polarization: np.ndarray
    residuals: dict
    energies: dict
    spin_square: dict
    gradients: dict
    aufbau: dict
    orbitals: np.ndarray
    site: np.ndarray
    weights: np.ndarray
    yamaguchi: dict

    @property
    def sum(self):
        return self.direct+self.kinetic+self.polarization


def _shells(mf, xp, s, method):
    """Doubly, singly and unoccupied orbitals: ROHF, or the QROs of a UHF."""
    if method == 'rohf':
        occ = host(mf.mo_occ)
        if not np.isin(occ, (0, 1, 2)).all() or occ.sum() != mf.mol.nelectron:
            raise ValueError('integer occupations consistent with the electron count are required')
        c = real_array(xp, mf.mo_coeff, 'orbitals')
        return [c[:, xp.asarray(occ == k)] for k in (2, 1, 0)]
    occ = host(mf.mo_occ)
    if (occ.ndim != 2 or not np.isin(occ, (0, 1)).all()
            or tuple(occ.sum(axis=1)) != mf.mol.nelec):
        raise ValueError('integer occupations consistent with the spin counts are required')
    if any(xp.iscomplexobj(c) for c in mf.mo_coeff):
        raise NotImplementedError('orbitals must be real')
    dm = mf.make_rdm1()
    e, u = xp.linalg.eigh(s)
    c = (u/xp.sqrt(e)) @ u.T
    p = c @ s @ (dm[0]+dm[1]) @ s @ c
    v = c @ xp.linalg.eigh(p)[1][:, ::-1]
    na, nb = mf.mol.nelec
    return [v[:, :nb], v[:, nb:na], v[:, na:]]


def _assign(mol, c, s, centers, spins):
    """Localize and give each center its 2S orbitals with the largest total weight."""
    c = _localize(mol, c)
    w = _center_weights(mol, c, s, centers)
    slots = np.repeat(np.arange(len(spins)), np.rint(2*spins).astype(int))
    rows, cols = linear_sum_assignment(-w[slots])
    site = np.empty(c.shape[1], dtype=int)
    site[cols] = slots[rows]
    order = np.argsort(site, kind='stable')
    return c[:, order], site[order], w[site[order], order]


class _Energy:
    """Energy, Fock matrices and <S^2> of an unrestricted determinant."""

    def __init__(self, mf, xp, s):
        self.mf, self.xp, self.s, self.h = mf, xp, s, mf.get_hcore()

    def __call__(self, ca, cb):
        dm = self.xp.stack([ca @ ca.T, cb @ cb.T])
        veff = self.mf.get_veff(self.mf.mol, dm)
        e = float(self.mf.energy_tot(dm, self.h, veff))
        return e, self.xp.asarray(self.h)+self.xp.asarray(veff)

    def spin_square(self, ca, cb):
        sz = .5*(ca.shape[1]-cb.shape[1])
        cross = ca.T @ self.s @ cb
        return sz*(sz+1)+cb.shape[1]-float((cross**2).sum())


def _relax(energy, frozen, space, occupied, conv_tol, conv_tol_grad, max_cycle):
    """Optimize occupied orbitals inside ``space`` next to frozen occupied orbitals.

    All arguments hold one array per spin.  The occupation follows the overlap
    with the starting orbitals.  Returns the energy, orbitals, gradient norm and
    whether the occupied orbitals are the lowest in their space.
    """
    if max_cycle < 1:
        raise ValueError('max_cycle must be positive')
    xp, s = energy.xp, energy.s
    c, diis, last = list(occupied), lib.diis.DIIS(), None
    diis.verbose = 0
    start = [v.T @ s @ x for v, x in zip(space, c)]
    for _ in range(max_cycle):
        e, fock = energy(*(xp.hstack([f, x]) for f, x in zip(frozen, c)))
        f = [v.T @ fock[k] @ v for k, v in enumerate(space)]
        u = [v.T @ s @ x for v, x in zip(space, c)]
        p = [x @ x.T for x in u]
        err = [a @ b-b @ a for a, b in zip(f, p)]
        # The commutator holds the occupied-virtual block twice, dE/dkappa = 2 F_ia.
        grad = float(sum((x**2).sum() for x in err))**.5*2**.5
        if grad < conv_tol_grad and last is not None and abs(e-last) < conv_tol:
            low = []
            for a, b, x in zip(f, u, space):
                if not x.shape[1]:
                    continue
                w = host(xp.linalg.eigvalsh(a))
                top = host(xp.linalg.eigvalsh(b.T @ a @ b))
                n = b.shape[1]
                low.append(n in (0, x.shape[1]) or top[-1] < w[n]+1e-6)
            return e, c, grad, all(low)
        last = e
        f = [xp.asarray(x) for x in _unpack(diis.update(_pack(f), xerr=_pack(err)), f)]
        c = []
        for v, a, u0 in zip(space, f, start):
            if not v.shape[1]:
                c.append(v)
                continue
            w = xp.linalg.eigh(a)[1]
            keep = np.argsort(-host(((u0.T @ w)**2).sum(axis=0)), kind='stable')[:u0.shape[1]]
            c.append(v @ w[:, xp.asarray(np.sort(keep))])
    raise RuntimeError(f'constrained SCF did not converge (gradient {grad:.1e})')


def _pack(blocks):
    return np.concatenate([host(x).ravel() for x in blocks])


def _unpack(vector, like):
    cut = np.cumsum([x.size for x in like])[:-1]
    return [x.reshape(y.shape) for x, y in zip(np.split(vector, cut), like)]


def _reference(mf_hs, centers, spins, pairs, signs, min_weight):
    """Checked model, spin configurations and the localized high-spin orbitals."""
    from .eda_nocv import _unrestricted
    from .rohf_variants import _mean_field
    _mean_field(mf_hs)
    mol = mf_hs.mol
    spins, bonds = _model(spins, pairs)
    centers = _centers(mol, centers, len(spins))
    if not mf_hs.converged or mol.spin != 2*spins.sum():
        raise ValueError('a converged high-spin determinant with 2 sum(S) = mol.spin is required')
    signs = _orientations(spins, bonds) if signs is None else signs
    signs, x, _ = _design(spins, signs, bonds, None)
    if np.linalg.matrix_rank(x) != x.shape[1]:
        raise ValueError('rank-deficient spin configurations')
    c = mf_hs.mo_coeff
    xp = array_module(c[0])
    method = 'rohf' if getattr(c, 'ndim', 3) == 2 else 'qro'
    s = xp.asarray(mf_hs.get_ovlp())
    core, open_, virt = _shells(mf_hs, xp, s, method)
    if open_.shape[1] != mol.spin:
        raise ValueError('the number of singly occupied orbitals differs from mol.spin')
    mag, site, weights = _assign(mol, host(open_), host(s), centers, spins)
    if weights.min() < min_weight:
        raise ValueError(f'a magnetic orbital has only {weights.min():.2f} of its population '
                         'on its center')
    energy = _Energy(_unrestricted(mf_hs), xp, s)
    return spins, bonds, signs, energy, core, xp.asarray(mag), virt, site, weights


@dataclass
class ExchangeRecomposition:
    """Contributions to J (cm^-1) in the order of ``pairs``, one electron per center.

    ``hopping``, ``repulsion`` (cm^-1) and ``mixing`` (sin^2 of the angle) have one row
    per pair and one column per relaxation: a into b and b into a with b
    flipped, then the same with a flipped.  ``kinetic`` uses the first two,
    ``kinetic_other`` the last two.
    """
    pairs: tuple
    signs: np.ndarray
    direct: np.ndarray
    kinetic: np.ndarray
    kinetic_other: np.ndarray
    polarization: np.ndarray
    hopping: np.ndarray
    repulsion: np.ndarray
    mixing: np.ndarray
    residuals: dict
    energies: dict
    spin_square: dict
    orbitals: np.ndarray
    site: np.ndarray
    weights: np.ndarray

    @property
    def sum(self):
        return self.direct+self.kinetic+self.polarization

    @property
    def J(self):
        """Symmetric matrix of the summed couplings, for ``spin_levels``."""
        n = 1+max(max(p) for p in self.pairs)
        out = np.zeros((max(n, len(self.site)),)*2)
        for (i, j), x in zip(self.pairs, self.sum):
            out[i, j] = out[j, i] = x
        return out


def hubbard_parameters(energy, weight):
    """(t, U, -t^2/U) from one relaxed magnetic orbital, eqs 26 to 28 of David et al.

    ``energy`` is E_FC - E_NO <= 0 and ``weight`` = 1-alpha the weight of the ionic
    determinant.  U is nan if the orbital does not relax.
    """
    if not 0 <= weight < .5:
        raise ValueError('the relaxed orbital must stay mainly on its center')
    kinetic = energy*(1-weight)/(1-2*weight)
    if weight == 0:
        return 0., np.nan, kinetic
    return energy*np.sqrt((1-weight)/weight), -energy*(1-2*weight)/weight, kinetic


def recompose(mf_hs, centers, *, pairs=None, signs=None, conv_tol=1e-10, conv_tol_grad=1e-7,
              max_cycle=200, min_weight=.5):
    """Recomposition method of David, Ferre and Le Guennic for S = 1/2 centers.

    Direct exchange and spin polarization are fitted to the unrelaxed
    determinants and to those with relaxed nonmagnetic orbitals.  For the kinetic
    exchange a single magnetic orbital relaxes into that of the other center.
    The energy and <S^2> of this determinant give t and U, and
    Delta J_KE = -t^2/U - t'^2/U'.  Arguments as in ``decompose``.
    """
    spins, bonds, signs, energy, core, opened, virt, site, weights = _reference(
        mf_hs, centers, [.5]*len(centers), pairs, signs, min_weight)
    xp, rest = energy.xp, energy.xp.hstack([core, virt])
    none, tight = core[:, :0], (conv_tol, conv_tol_grad, max_cycle)

    def split(row):
        return [opened[:, xp.asarray(np.asarray(row) == k)] for k in (1, -1)]

    e, s2 = dict(nopt=[], magnetic=[]), dict(nopt=[], magnetic=[])
    for row in signs:
        occ = split(row)
        full = [xp.hstack([core, o]) for o in occ]
        e['nopt'].append(energy(*full)[0])
        s2['nopt'].append(energy.spin_square(*full))
        value, orb, *_ = _relax(energy, occ, [rest]*2, [core]*2, *tight)
        e['magnetic'].append(value)
        s2['magnetic'].append(energy.spin_square(*(xp.hstack(p) for p in zip(occ, orb))))
    fits = {k: fit_exchange(spins, signs, np.array(v), pairs=bonds) for k, v in e.items()}
    t, u, mixing, kinetic = (np.empty((len(bonds), 4)) for _ in range(4))
    for n, (a, b) in enumerate(bonds):
        for m, (flipped, moving, target) in enumerate(((b, a, b), (b, b, a), (a, a, b), (a, b, a))):
            row = np.ones(len(spins), dtype=int)
            row[flipped] = -1
            channel = int(moving == flipped)
            occ = split(row)
            full = [xp.hstack([core, o]) for o in occ]
            e0 = energy(*full)[0]
            keep = row == row[moving]
            keep[moving] = False
            frozen = list(full)
            frozen[channel] = xp.hstack([core, opened[:, xp.asarray(keep)]])
            space, start = [none, none], [none, none]
            space[channel] = opened[:, xp.asarray(np.array([moving, target]))]
            start[channel] = opened[:, moving:moving+1]
            value, orb, *_ = _relax(energy, frozen, space, start, *tight)
            # This weight of the ionic determinant is 1-alpha of eq 28: <S^2> is linear in it.
            sin2 = float((opened[:, target] @ energy.s @ orb[channel][:, 0])**2)
            mixing[n, m] = sin2
            t[n, m], u[n, m], kinetic[n, m] = hubbard_parameters(
                HARTREE2WAVENUMBER*(value-e0), sin2)
    j0 = fits['nopt'].couplings
    return ExchangeRecomposition(
        bonds, signs, j0, kinetic[:, :2].sum(axis=1), kinetic[:, 2:].sum(axis=1),
        fits['magnetic'].couplings-j0, t, u, mixing, {k: f.residuals for k, f in fits.items()},
        {k: np.array(v) for k, v in e.items()}, {k: np.array(v) for k, v in s2.items()},
        host(opened), site, weights)


def _orca_pair_projection(signs, energies, spin_square):
    """Two-center projection in ORCA 7, manual section 5.29. Return J in cm^-1."""
    if signs.shape != (2, 2):
        return {}
    hs, bs = (0, 1) if signs[0].prod() > 0 else (1, 0)
    e, s2 = energies['nopt'], spin_square['nopt']
    direct_gap = s2[hs] - s2[bs]
    kinetic_gap = s2[hs] - spin_square['core'][bs]
    if min(direct_gap, kinetic_gap) <= 1e-12:
        raise ValueError('two-center projection needs a positive spin-square gap')
    direct = HARTREE2WAVENUMBER*(e[bs] - e[hs])/direct_gap
    kinetic = HARTREE2WAVENUMBER*(energies['core'][bs] - e[hs])/kinetic_gap - direct
    # Use frozen-magnetic energies with the *unrelaxed* spin-square gap.
    fm = energies['magnetic']
    polarization = HARTREE2WAVENUMBER*(fm[bs] - fm[hs])/direct_gap - direct
    return dict(direct=direct, kinetic=kinetic, polarization=polarization,
                sum=direct + kinetic + polarization)


def decompose(mf_hs, centers, spins, *, pairs=None, signs=None, conv_tol=1e-10,
              conv_tol_grad=1e-7, max_cycle=200, min_weight=.5):
    """Direct, kinetic and spin-polarization parts of the exchange couplings.

    ``mf_hs`` is a converged high-spin ROHF/ROKS, or a UHF/UKS whose
    quasi-restricted orbitals are used (PySCF or GPU4PySCF).  The singly
    occupied orbitals are localized (Pipek-Mezey) and assigned to the
    centers.  For every spin configuration three energies are computed:
    without orbital relaxation, with the magnetic orbitals relaxed among
    themselves, and with only the nonmagnetic orbitals relaxed.  ``min_weight``
    is the smallest accepted Loewdin population of a magnetic orbital on its
    center.  Other arguments are those of ``multicenter_exchange``.
    """
    spins, bonds, signs, energy, core, opened, virt, site, weights = _reference(
        mf_hs, centers, spins, pairs, signs, min_weight)
    xp, rest = energy.xp, energy.xp.hstack([core, virt])
    keys = 'nopt', 'core', 'magnetic'
    e, s2, grad, low = ({k: [] for k in keys} for _ in range(4))
    tight = conv_tol, conv_tol_grad, max_cycle
    for row in signs:
        occ = [opened[:, xp.asarray(row[site] == k)] for k in (1, -1)]
        full = [xp.hstack([core, o]) for o in occ]
        e['nopt'].append(energy(*full)[0])
        s2['nopt'].append(energy.spin_square(*full))
        for key, frozen, space, start in (('core', [core]*2, [opened]*2, occ),
                                          ('magnetic', occ, [rest]*2, [core]*2)):
            value, orb, g, ok = _relax(energy, frozen, space, start, *tight)
            e[key].append(value)
            s2[key].append(energy.spin_square(*(xp.hstack(p) for p in zip(frozen, orb))))
            grad[key].append(g)
            low[key].append(ok)
    e, s2 = ({k: np.array(v) for k, v in d.items()} for d in (e, s2))
    fits = {k: fit_exchange(spins, signs, e[k], pairs=bonds) for k in keys}
    j0 = fits['nopt'].couplings
    pair = _orca_pair_projection(signs, e, s2)
    return ExchangeDecomposition(
        bonds, signs, j0, fits['core'].couplings-j0, fits['magnetic'].couplings-j0,
        {k: f.residuals for k, f in fits.items()}, e, s2, grad, low, host(opened), site,
        weights, pair)
