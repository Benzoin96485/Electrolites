"""Fully internally contracted NEVPT3, NEVPT4(SD) and NEVPTX(SD).

Perturbation series with Dyall's zeroth-order Hamiltonian in the space of
|0> and E_pq E_rs |0>. The basis, metric and <P|H|Q> are those of
``fic_mrci``. Energies are in hartree. See docs/M5_FIC_NEVPT.md.
"""
from dataclasses import dataclass, field
from numbers import Integral

import numpy as np
from pyscf.lib import logger

from electrolites import fic_mrci as F
from electrolites._population import host

__all__ = ['fic_nevpt', 'NEVPTResult']


@dataclass
class NEVPTResult(F._State):
    """Energies in hartree. ``energies[m]`` is the term of order m (0 for
    m < 2). c0 is the weight 1 / <Psi|Psi> of |0> in the wave function
    |0> + sum_k Psi_k with k up to order // 2."""
    order: int
    e_ref: float
    energies: np.ndarray
    renormalize: bool
    c0: float
    dimension: int
    min_gap: float
    mo_coeff: np.ndarray = field(repr=False)
    nfrozen: int = 0
    _space: object = field(default=None, repr=False)
    _x: object = field(default=None, repr=False)
    _dm0: np.ndarray = field(default=None, repr=False)
    _projected_ref: float = field(default=None, repr=False)
    _mol: object = field(default=None, repr=False)
    thresh: float = field(default=1e-6, repr=False)
    _density_fit: object = field(default=None, repr=False)
    root: int = 0
    _shared: object = field(default=None, repr=False)

    @property
    def wavefunction_order(self):
        """Highest amplitude order retained in normalized matrix elements."""
        return self.order // 2

    @property
    def external_fock(self):
        """Dyall external operator used for this energy."""
        return 'state' if self._shared is None else 'shared-diagonal'

    @property
    def shared_info(self):
        """Ensemble weights, axis gaps and discarded target Fock elements."""
        return None if self._shared is None else self._shared.info()

    # make_rdm1 is the expectation value of the normalized wave function
    _factor = 1.

    @property
    def e_corr(self):
        return float(self.energies.sum())

    @property
    def cumulative(self):
        """Correlation energy through each order."""
        return np.cumsum(self.energies)

    def make_rdm1(self, ao_repr=False):
        """Normalized truncated-wavefunction expectation at fixed orbitals.

        For derivatives of the energy increments use properties() instead.
        """
        return super().make_rdm1(ao_repr)

    def transition(self, other, *, max_memory=2000.):
        """Raw overlap and transition density of the normalized truncated states.

        This result supplies the bra. Each wavefunction contains amplitudes
        through its own order // 2. See docs/M5_FIC_NEVPT_TRANSITIONS.md.
        """
        from electrolites.fic_nevpt_transitions import transition
        return transition(self, other, max_memory=max_memory)

    def properties(self):
        """One-electron properties for orders >= 3, computed on first use."""
        from electrolites.fic_nevpt_properties import Properties
        return Properties(self)


def _series(v, gap, apply_w, order, renormalize):
    """Energies of order 0 to ``order`` and [x_1, x_2, ...] of
    H(l) = [[0, l v], [l v, gap + l W]] by the 2n + 1 rule."""
    e, x, w = np.zeros(order + 1), [None, -v / gap], [None]
    e[2] = float(v @ x[1])

    def overlaps(m, ks, js):
        """sum_kj E_(m-k-j) <x_k|x_j>."""
        if not renormalize:
            return 0.
        return sum(e[m - k - j] * float(x[k] @ x[j])
                   for k in ks for j in js if m - k - j > 1)

    for m in range(3, order + 1):
        n = m // 2
        if m % 2:
            w.append(apply_w(x[n]))
            e[m] = float(x[n] @ w[n]) - overlaps(m, range(1, n + 1), range(1, n + 1))
        else:
            r = w[n - 1]
            if renormalize:
                for k in range(2, n):
                    r = r - e[k] * x[n - k]
            x.append(-r / gap)
            e[m] = float(w[n - 1] @ x[n]) - overlaps(m, range(1, n + 1), range(1, n))
    return e, x[1:]


def fic_nevpt(mc, order=4, *, renormalize=False, root=0, nfrozen=0, thresh=1e-6,
              backend='cpu', max_cas=8, density_fit=None, external_fock='state'):
    """FIC-NEVPT energies through ``order`` for one CASCI root.

    order 3 is NEVPT3, 4 is NEVPT4(SD) and higher ones are NEVPTX(SD).
    renormalize=True keeps the terms -E_k <Psi_m|Psi_n> of
    Rayleigh-Schroedinger theory, which are not size consistent without
    quadruple excitations. mc, root, nfrozen, thresh and backend are those
    of ``fic_mrci``. The active space is never changed. To use one
    Coulomb fit throughout, pass density_fit=mc.with_df explicitly.
    The global root index also selects the electron sector of a
    state_average_mix_ reference. See docs/M5_FIC_NEVPT_RI.md and
    docs/M5_FIC_NEVPT_STATE_AVERAGE.md for analytic derivatives.

    external_fock='state' diagonalizes each target Fock operator as usual.
    'shared-diagonal' uses the target diagonals on state-averaged external
    axes. See docs/M5_FIC_NEVPT_SHARED.md for this energy approximation.
    """
    if not isinstance(order, Integral) or order < 2:
        raise ValueError('order must be an integer of at least 2')
    xp = F._check(mc, thresh, backend, max_cas, density_fit=density_fit)
    log = logger.new_logger(mc)
    nroots = len(mc.ci) if isinstance(mc.ci, (list, tuple)) else 1
    if not isinstance(root, Integral) or isinstance(root, bool) or not 0 <= root < nroots:
        raise ValueError('root is outside the supplied CASCI vectors')
    shared = None
    if external_fock == 'shared-diagonal':
        from electrolites._fic_nevpt_shared import SharedAxes
        shared = SharedAxes(mc)
    elif external_fock != 'state':
        raise ValueError("external_fock must be 'state' or 'shared-diagonal'")
    data, mo, (ec, ev), dm0, e0, e_ref, _ = F._setup(
        mc, root, nfrozen, xp, density_fit=density_fit, shared=shared)
    space = F._Space(data, thresh, ec, ev)
    e, x, gap = np.zeros(order + 1), xp.zeros(0), np.inf
    if space.size:
        gap = float(host(space.diag.min()))
        if gap < .05:
            log.warn('FIC-NEVPT: small zeroth-order gap %.3f Eh', gap)
        e, xs = _series(space.coupling(), space.diag,
                        lambda y: space.sigma(y) - (e0 + space.diag) * y, order, renormalize)
        x = sum(xs)
    for m in range(2, order + 1):
        log.note('FIC-NEVPT E(%d) = %.10f  E_c = %.10f', m, e[m], e[:m + 1].sum())
    if order > 4 and abs(e[-2:]).max() > abs(e[-4:-2]).max():
        log.warn('FIC-NEVPT: the last terms of the series grow, it may diverge')
    return NEVPTResult(int(order), e_ref, e, bool(renormalize), 1. / (1. + float(x @ x)),
                       space.size, gap, mo, nfrozen, space, x, dm0, e0, mc.mol.copy(),
                       thresh=float(thresh), _density_fit=density_fit, root=int(root),
                       _shared=shared)
