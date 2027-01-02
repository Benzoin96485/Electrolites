"""Simplified TDA and TD-DFT (sTDA, sTD-DFT) with atomic monopole integrals.

RHF/RKS singlets and triplets and spin-conserving UHF/UKS roots. The
optional solvent model uses polarized SCF orbitals only. See docs/M6_STDA.md
for the equations, parameter sources and validation.
"""
from numbers import Integral, Real
from typing import NamedTuple

import numpy as np
from pyscf.data.elements import ELEMENTS
from pyscf.data.nist import HARTREE2EV

from . import ops
from ._population import array_module, host, real_array
from ._state_population import _metric
from .ecd import gauge_origin
from .soc_td import _diagonalize

__all__ = ['HARDNESS', 'Parameters', 'analyze', 'gammas', 'matrices', 'parameters', 'spectrum']
spectrum = ops.spectrum


class Parameters(NamedTuple):
    """Fock exchange ax and the exponents of the K (alpha) and J (beta) integrals."""

    ax: float
    alpha: float
    beta: float


# alpha = 1.42 + 0.48 ax, beta = 0.20 + 1.83 ax. The sources are listed in the document.
_GLOBAL = (1.42, .48, .20, 1.83)
_RANGE_SEPARATED = {
    'camb3lyp': Parameters(.38, .90, 1.86),
    'lcblyp': Parameters(.53, 4.50, 8.),
    'wb97': Parameters(.61, 4.41, 8.),
    'wb97x': Parameters(.56, 4.58, 8.),
    'wb97xd3': Parameters(.51, 4.51, 8.),
}

#: Hardness (I-A)/2 in eV of H to Lr, Ghosh and Islam, doi:10.1002/qua.22202, Table III.
#: Table II of the article has misprints for N, Pb and Md.
HARDNESS = dict(zip(ELEMENTS[1:], (
    6.4300, 12.5449, 2.3746, 3.4968, 4.6190, 5.7410, 6.8625, 7.9854, 9.1065, 10.2303, 2.4441,
    3.0147, 3.5849, 4.1551, 4.7258, 5.2960, 5.8662, 6.4366, 2.3273, 2.7587, 2.8582, 2.9578,
    3.0573, 3.1567, 3.2564, 3.3559, 3.4556, 3.5550, 3.6544, 3.7542, 4.1855, 4.6166, 5.0662,
    5.4795, 5.9111, 6.3418, 2.1205, 2.5374, 2.6335, 2.7298, 2.8260, 2.9221, 3.0184, 3.1146,
    3.2108, 3.3069, 3.4032, 3.4994, 3.9164, 4.3332, 4.7501, 5.1670, 5.5839, 6.0009, 0.6829,
    0.9201, 1.1571, 1.3943, 1.6315, 1.8684, 2.1057, 2.3427, 2.5798, 2.8170, 3.0540, 3.2912,
    3.5283, 3.7655, 4.0026, 4.2395, 4.4766, 4.7065, 4.9508, 5.1879, 5.4256, 5.6619, 5.9000,
    6.1367, 6.3741, 6.6103, 1.7043, 1.9414, 2.1785, 2.4158, 2.6528, 2.8900, 0.9883, 1.2819,
    1.3497, 1.4175, 1.9369, 2.2306, 2.5241, 3.0436, 3.4169, 3.4050, 3.9244, 4.2181, 4.5116,
    4.8051, 5.0990, 5.3926, 5.4607), strict=False))


class _Channel(NamedTuple):
    """Orbitals of one spin and their Loewdin charges, atoms first."""

    order: np.ndarray
    ci: object
    ca: object
    gap: object
    oo: object
    vv: object
    ov: object


def _positive(value, name, zero=False):
    if (isinstance(value, bool) or not isinstance(value, Real) or np.isnan(value)
            or value < 0 or (value == 0 and not zero)):
        raise ValueError(f'{name} must be {"nonnegative" if zero else "positive"}')
    return float(value)


def parameters(mf):
    """Published parameters for HF, a global hybrid or a tabulated range-separated hybrid."""
    ax = 1.
    if mf.istype('KohnShamDFT'):
        custom = getattr(mf, 'omega', None)
        omega, _, ax = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=mf.mol.spin)
        if omega or custom:
            name = ''.join(k for k in str(mf.xc).lower() if k.isalnum())
            if name not in _RANGE_SEPARATED or custom:
                raise ValueError(f'no published sTDA parameters for {mf.xc}, pass Parameters(ax, alpha, beta)')
            return _RANGE_SEPARATED[name]
    a1, a2, b1, b2 = _GLOBAL
    return Parameters(float(ax), a1+a2*ax, b1+b2*ax)


def _onsite(mol, hardness):
    """One-center repulsion I-A of each atom in Hartree, twice the hardness (I-A)/2."""
    if hardness is None:
        hardness = HARDNESS
    if isinstance(hardness, dict):
        symbols = [mol.atom_pure_symbol(i) for i in range(mol.natm)]
        missing = sorted(set(symbols)-hardness.keys())
        if missing:
            raise ValueError(f'no hardness for {", ".join(missing)}')
        hardness = [hardness[s] for s in symbols]
    eta = np.asarray(hardness, dtype=float)
    if eta.shape != (mol.natm,) or not np.isfinite(eta).all() or (eta <= 0).any():
        raise ValueError('give a positive hardness in eV for each element or atom')
    return 2*eta/HARTREE2EV


def gammas(mol, par, hardness=None):
    """Damped Coulomb matrices (gamma_K, gamma_J) between atoms, in Hartree."""
    ax, alpha, beta = par
    _positive(ax, 'ax', zero=True)
    _positive(alpha, 'alpha')
    _positive(beta, 'beta')
    if not np.isfinite(par).all():
        raise ValueError('ax, alpha and beta must be finite')
    onsite = _onsite(mol, hardness)
    mean = .5*(onsite[:, None]+onsite)
    r = np.linalg.norm(mol.atom_coords()[:, None]-mol.atom_coords(), axis=2)

    def damped(onsite, power):
        # Scale by the on-site value, so that large exponents do not overflow.
        x = r*onsite
        big = np.maximum(x, 1.)
        return onsite/big*((x/big)**power+big**-power)**(-1/power)

    return damped(mean, alpha), damped(ax*mean, beta) if ax else np.zeros_like(mean)


def _solvent(mf, solvent, optical_eps=None):
    """Validate a self-consistent reaction field without evaluating its response."""
    pcm = getattr(mf, 'with_solvent', None)
    if solvent is not None and (not isinstance(solvent, str) or solvent not in ('orbitals', 'response')):
        raise ValueError("choose None, 'orbitals' for static polarization or 'response' for linear response")
    if solvent == 'response':
        if optical_eps is None:
            raise ValueError("solvent='response' requires optical_eps")
        optical_eps = _positive(optical_eps, 'optical_eps')
    elif optical_eps is not None:
        raise ValueError("optical_eps requires solvent='response'")
    if solvent is None:
        if pcm is not None:
            raise NotImplementedError("pass solvent='orbitals' for static SCF polarization or "
                                      "solvent='response' with optical_eps for linear response")
        return None
    if pcm is None:
        raise ValueError(f"solvent={solvent!r} needs a solvated SCF reference")
    method = str(getattr(pcm, 'method', '')).upper()
    if method not in ('C-PCM', 'CPCM', 'COSMO'):
        raise NotImplementedError('only C-PCM and COSMO SCF references are supported')
    if pcm.frozen or getattr(pcm, 'frozen_dm0_for_finite_difference_without_response', None) is not None:
        raise ValueError('a frozen solvent field is unsupported')
    if hasattr(mf, '_point_model'):
        mf._check_solved()
    # Attaching PCM to an already converged vacuum calculation can preserve
    # mf.converged. Require evidence that the SCF included the current field.
    field = pcm._intermediates or {}
    if (pcm.mol is not mf.mol or 'e_solvent' not in mf.scf_summary or pcm.v is None
            or 'q_sym' not in field or 'v_grids' not in field or not pcm.surface
            or not np.array_equal(host(pcm.surface['atom_coords']), mf.mol.atom_coords())):
        raise ValueError('rerun SCF with the attached solvent')
    eps = float(pcm.eps)
    if not eps >= 1.:
        raise ValueError('invalid static dielectric')
    scale = 1. if np.isinf(eps) else (eps-1.)/(eps+(.5 if method == 'COSMO' else 0.))
    cached = field.get('f_epsilon')
    if cached is None or not np.isclose(float(cached), scale, atol=1.e-12, rtol=0.):
        raise ValueError('rebuild the solvent and rerun SCF with the current dielectric')
    # A separate call to pcm.kernel can replace both the potential and
    # charges without updating the orbitals or SCF energy.
    energy = .5*float(field['q_sym'] @ field['v_grids'])
    tol = max(1.e-10, min(1.e-6, 10*mf.conv_tol))
    if not np.isclose(energy, float(mf.scf_summary['e_solvent']), atol=tol, rtol=0.):
        raise ValueError('stale solvent energy, rerun SCF')
    result = dict(mode=solvent, method=method, eps=eps, linear_response=solvent == 'response')
    if optical_eps is not None:
        if not 1. <= optical_eps <= eps:
            raise ValueError('optical_eps must lie between 1 and the static dielectric')
        result.update(optical_eps=optical_eps, selection='orbitals')
    return result


def _reference(mf):
    mol = mf.mol
    if not mf.converged:
        raise ValueError('the reference must be converged')
    if hasattr(mol, 'lattice_vectors') or not (mf.istype('RHF') or mf.istype('UHF')) or mf.istype('ROHF'):
        raise NotImplementedError('requires a molecular RHF/RKS or UHF/UKS reference')
    if (mol.cart or getattr(mol, 'pseudo', None) or np.any(mol.atom_charges() == 0)
            or any(getattr(mf, k, None) is not None for k in ('with_x2c', 'mm_mol'))):
        raise NotImplementedError('requires spherical molecular AOs without X2C, MM charges or pseudopotentials')
    if mol.has_ecp_soc():
        raise NotImplementedError('spin-orbit ECPs require spinor transition operators')
    occ, energy = host(mf.mo_occ), host(mf.mo_energy)
    restricted = occ.ndim == 1
    full = 2. if restricted else 1.
    counts = (mol.nelectron/2,) if restricted else mol.nelec
    occ, energy = np.atleast_2d(occ), np.atleast_2d(energy)
    if (restricted and mol.spin) or not np.isin(occ, (0., full)).all() \
            or not np.array_equal((occ > 0).sum(axis=1), counts):
        raise NotImplementedError('requires integer closed-shell or alpha/beta occupations')
    coeff = (mf.mo_coeff,) if restricted else tuple(mf.mo_coeff)
    xp = array_module(coeff[0])
    return mol, xp, restricted, occ, energy, [real_array(xp, c, 'MO coefficients') for c in coeff]


def _charges(atoms, left, right, xp):
    """q[A, p, q] = sum over AOs on A of C_mu,p C_mu,q in the Loewdin basis."""
    return xp.stack([left[p0:p1].T @ right[p0:p1] for p0, p1 in atoms])


def _channels(mol, xp, occ, energy, coeff, window):
    root = _metric(mol, xp)[1]
    atoms = mol.aoslice_by_atom()[:, 2:]
    channels = []
    homo, lumo = energy[occ > 0].max(), energy[occ == 0].min()
    for n, e, c in zip(occ, energy, coeff):
        order = np.argsort(-n, kind='stable')
        order = order[np.where(n > 0, e >= lumo-window, e <= homo+window)[order]]
        no = int(np.count_nonzero(n[order]))
        c, e = c[:, xp.asarray(order)], xp.asarray(e[order])
        ci, ca = c[:, :no], c[:, no:]
        li, la = root @ ci, root @ ca
        channels.append(_Channel(order, ci, ca, e[None, no:]-e[:no, None], _charges(atoms, li, li, xp),
                                 _charges(atoms, la, la, xp), _charges(atoms, li, la, xp)))
    return channels


def _apply(gamma, q):
    return (gamma @ q.reshape(len(q), -1)).reshape(q.shape)


class _Integrals:
    """Two-electron part of A and B in a list of (spin, i, a) configurations."""

    def __init__(self, channels, gamma_k, gamma_j, ax, s, xp, block):
        self.channels, self.ax, self.s, self.xp, self.block = channels, ax, s, xp, block
        self.k = [_apply(gamma_k, c.ov) for c in channels]
        self.j = [_apply(gamma_j, c.oo) for c in channels] if ax else None

    def diagonal(self):
        values = []
        for n, c in enumerate(self.channels):
            d = c.gap+self.s*(c.ov*self.k[n]).sum(axis=0)
            if self.ax:
                d = d-self.xp.einsum('Aii,Aaa->ia', self.j[n], c.vv)
            values.append(d)
        return values

    def _blocks(self, indices):
        start = 0
        for spin, (i, a) in enumerate(indices):
            for first in range(0, len(i), self.block):
                stop = min(first+self.block, len(i))
                yield spin, slice(start+first, start+stop), i[first:stop], a[first:stop]
            start += len(i)

    def pair(self, m, p, q, n, j, b, backward=False):
        xp = self.xp
        v = self.s*(self.k[m][:, p, q].T @ self.channels[n].ov[:, j, b])
        w = v.copy() if backward else None
        if m == n and self.ax:
            c = self.channels[m]
            v -= xp.einsum('Apq,Apq->pq', self.j[m][:, p[:, None], j], c.vv[:, q[:, None], b])
            if backward:
                w -= self.ax*xp.einsum('Apq,Apq->pq', self.k[m][:, p[:, None], b],
                                       c.ov[:, j, q[:, None]])
        return v, w

    def rows(self, left, right, backward=False):
        """Block both axes, including the potentially large PT2 candidate list."""
        for m, row, p, q in self._blocks(left):
            for n, column, j, b in self._blocks(right):
                v, w = self.pair(m, p, q, n, j, b, backward)
                yield row, column, v, w


def _split(masks, xp):
    return [xp.where(m) for m in masks]


def _concat(values, index, xp):
    return xp.concatenate([v[i, a] for v, (i, a) in zip(values, index)])


def _select(ints, ethresh, pthresh, ptlimit, xp, record=None):
    """Primary configurations, perturbative additions and the diagonal shift."""
    diagonal = ints.diagonal()
    primary = [d <= ethresh for d in diagonal]
    pi = _split(primary, xp)
    dp = _concat(diagonal, pi, xp)
    if not len(dp):
        raise ValueError('no configuration below ethresh')
    rest = [(d > ethresh) & (d <= ptlimit) for d in diagonal]
    ri = _split(rest, xp)
    dr = _concat(diagonal, ri, xp)
    coupling, shift = xp.zeros(len(dr)), xp.zeros(len(dp))
    if len(dr):
        for row, col, v, _ in ints.rows(pi, ri):
            coupling[col] += (v*v/(dr[None, col]-dp[row, None])).sum(axis=0)
        weak = coupling <= pthresh
        for row, col, v, _ in ints.rows(pi, ri):
            shift[row] -= (v*v*weak[None, col]/(dr[None, col]-dp[row, None])).sum(axis=1)
    if record is not None:
        record.update(integrals=ints, diagonal=diagonal, primary=pi, candidates=ri, scores=coupling,
                      ethresh=ethresh, ptlimit=ptlimit, pthresh=pthresh)
    index, primaries, shifts = [], [], []
    p0 = r0 = 0
    for (i, a), (j, b) in zip(pi, ri):
        keep = coupling[r0:r0+len(j)] > pthresh
        j, b = j[keep], b[keep]
        index.append((xp.concatenate((i, j)), xp.concatenate((a, b))))
        primaries.append(np.arange(len(i)+len(j)) < len(i))
        shifts.append(xp.concatenate((shift[p0:p0+len(i)], xp.zeros(len(j)))))
        p0, r0 = p0+len(i), r0+len(keep)
    return index, _concat(diagonal, index, xp), np.concatenate(primaries), xp.concatenate(shifts)


def _build(mf, hardness, tda, singlet, ethresh, pthresh, ptlimit, pt_shift, window, par, block_size,
           max_memory, solvent, *, optical_eps=None, record=None):
    if not all(isinstance(k, (bool, np.bool_)) for k in (tda, singlet, pt_shift)):
        raise ValueError('tda, singlet and pt_shift must be booleans')
    if not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1:
        raise ValueError('block_size must be a positive integer')
    ethresh = _positive(ethresh, 'ethresh')/HARTREE2EV
    pthresh = _positive(pthresh, 'pthresh', zero=True)
    ptlimit = np.inf if ptlimit is None else _positive(ptlimit, 'ptlimit')/HARTREE2EV
    window = np.inf if window is None else _positive(window, 'mo_window')/HARTREE2EV
    if ptlimit < ethresh:
        raise ValueError('ptlimit must not be below ethresh')
    mol, xp, restricted, occ, energy, coeff = _reference(mf)
    field = _solvent(mf, solvent, optical_eps)
    if not restricted and not singlet:
        raise ValueError('singlet applies only to a restricted reference')
    par = parameters(mf) if par is None else Parameters(*map(float, par))
    gamma_k, gamma_j = (xp.asarray(g) for g in gammas(mol, par, hardness))
    limit = _positive(mf.max_memory if max_memory is None else max_memory, 'max_memory')
    nmo = occ.shape[1]
    # Charges and their contracted copies, in the worst split of the MOs.
    work = 16e-6*mol.natm*nmo*nmo*len(occ)
    if work > limit:
        raise MemoryError(f'transition charges need about {work:.0f} MB')
    channels = _channels(mol, xp, occ, energy, coeff, window)
    s = (2. if singlet else 0.) if restricted else 1.
    ints = _Integrals(channels, gamma_k, gamma_j, par.ax, s, xp, block_size)
    index, diagonal, primary, shift = _select(ints, ethresh, pthresh, ptlimit, xp, record)
    if record is not None:
        record.update(gamma=(gamma_k, gamma_j), window=window)
    n = len(diagonal)
    work += 8e-6*n*n*(4 if tda else 9)
    if work > limit:
        raise MemoryError(f'{n} configurations need about {work:.0f} MB, reduce ethresh or raise max_memory')
    a = xp.empty((n, n))
    b = None if tda else xp.empty((n, n))
    for row, col, v, w in ints.rows(index, index, backward=not tda):
        a[row, col] = v
        if not tda:
            b[row, col] = w
    # The diagonal already contains the two-electron part.
    d = xp.arange(n)
    a[d, d] = diagonal+shift if pt_shift else diagonal
    config = np.concatenate([np.column_stack((np.full(len(i), m), c.order[host(i)],
                                              c.order[host(k)+c.ci.shape[1]]))
                             for m, (c, (i, k)) in enumerate(zip(channels, index))])
    info = dict(configurations=config, primary=primary, pt_shift=host(shift), parameters=par,
                multiplicity=(1 if singlet else 3) if restricted else None)
    if field is not None:
        info['solvent'] = field
        if field['linear_response'] or record is not None:
            from . import _stda_field
            surface = _stda_field.build(
                mf, xp, limit-work, field.get('optical_eps'), gradients=record is not None,
                pairs=n if field['linear_response'] and s else 0, spin_factor=s, block=block_size)
            if field['linear_response']:
                field.update(optical_factor=surface.transition, spin_factor=s)
                if s and surface.transition:
                    kernel = _stda_field.kernel(surface, ints, index)
                    a += kernel
                    if not tda:
                        b += kernel
            if record is not None:
                record['surface'] = surface
    return a, b, channels, index, info


def matrices(mf, hardness=None, *, tda=False, singlet=True, ethresh=10., pthresh=1e-4, ptlimit=None,
             pt_shift=True, mo_window=None, parameters=None, block_size=256, max_memory=None,
             solvent=None, optical_eps=None):
    """Dense A and B (None for TDA) on the SCF device, in Hartree.

    configurations has one row (spin, occupied MO, virtual MO) per axis with
    zero-based MO indices. primary marks those below ethresh and pt_shift is
    the second-order diagonal shift. See analyze for the arguments.
    """
    a, b, _, _, info = _build(mf, hardness, tda, singlet, ethresh, pthresh, ptlimit, pt_shift,
                              mo_window, parameters, block_size, max_memory, solvent,
                              optical_eps=optical_eps)
    return dict(a=a, b=b, **info)


def analyze(mf, hardness=None, *, tda=True, singlet=True, ethresh=10., pthresh=1e-4, ptlimit=None,
            pt_shift=True, mo_window=None, parameters=None, nroots=None, origin='mass', multipoles=True,
            block_size=256, max_memory=None, solvent=None, ecp_path=None, optical_eps=None):
    """sTDA (tda=True) or sTD-DFT roots, oscillator and rotatory strengths.

    hardness defaults to HARDNESS. It maps element symbols to (I-A)/2 in eV,
    or lists one value per atom. ethresh (eV) selects primary configurations by their
    diagonal element. Higher ones, up to ptlimit (eV), enter if their summed
    second-order coupling exceeds pthresh (Hartree). The others lower the
    primary diagonal elements unless pt_shift is False. mo_window (eV)
    keeps occupied MOs down to LUMO - mo_window and virtual MOs up to
    HOMO + mo_window. parameters overrides the published (ax, alpha, beta).
    singlet=False gives RHF/RKS triplets.
    With a scalar ECP, hardness uses the chemical element. The default
    canonical momentum matches native orbital comparisons. Select
    ecp_path='center' or 'straight' to include the nonlocal current.

    For converged C-PCM or COSMO references pass solvent='orbitals'.
    Polarization enters through the SCF orbital energies and coefficients
    alone. For solvent='response', specify optical_eps between unity and
    the static dielectric. The optical reaction field enters A and B in
    the retained space. Screening and PT2 use the polarized orbitals only.
    block_size limits both dimensions of the configuration-pair tiles.

    All roots up to ethresh are returned, or the lowest nroots. Rows of x and
    y are states with x.x - y.y = 1. multipoles adds both gauges of ECD and
    the other terms of ops.analyze. Results are host arrays.
    """
    if nroots is not None and (not isinstance(nroots, Integral) or isinstance(nroots, bool) or nroots < 1):
        raise ValueError('nroots must be a positive integer')
    if not isinstance(multipoles, (bool, np.bool_)):
        raise ValueError('multipoles must be a boolean')
    point = gauge_origin(mf.mol, origin)
    if not np.isfinite(point).all():
        raise ValueError('origin must be finite')
    a, b, channels, index, info = _build(mf, hardness, tda, singlet, ethresh, pthresh, ptlimit, pt_shift,
                                         mo_window, parameters, block_size, max_memory, solvent,
                                         optical_eps=optical_eps)
    xp, n = array_module(a), len(a)
    if nroots is not None and nroots > n:
        raise ValueError(f'only {n} configurations were selected')
    e, x, y = _diagonalize(a, b, tda, n if nroots is None else nroots, xp, 1e-8*max(1., float(abs(a).max())))
    if nroots is None:
        keep = int(xp.count_nonzero(e <= ethresh/HARTREE2EV))
        e, x = e[:keep], x[:, :keep]
        y = None if tda else y[:, :keep]
    if not len(e):
        raise ValueError('no root below ethresh, give nroots')
    x = x.T
    y = xp.zeros_like(x) if tda else y.T
    # Spin summation gives sqrt(2) for singlets and zero for triplets.
    factor = {1: np.sqrt(2.), 3: 0., None: 1.}[info['multiplicity']]
    plus, minus = factor*(x+y), factor*(x-y)

    def contract(integrals, odd):
        op = xp.asarray(integrals)
        op = xp.concatenate([(c.ci.T @ op @ c.ca)[:, i, k] for c, (i, k) in zip(channels, index)], axis=1)
        return host((minus if odd else plus) @ op.T)

    result = ops._properties(mf.mol, host(e), point, xp, contract, None, multipoles, False, None,
                             ecp_path=ecp_path)
    result.update(**info, x=host(x), y=host(y), tda=bool(tda))
    if len(mf.mol._ecpbas):
        result['ecp_core_electrons'] = np.array(
            [mf.mol.atom_nelec_core(i) for i in range(mf.mol.natm)])
        result.setdefault('velocity_convention', 'canonical')
    return result
