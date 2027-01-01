"""Effective pair exchange in specified local pseudospin bases.

The bilinear term is -S1.T K S2 in cm^-1. See M3_POLY_ANISO_EXCHANGE.md
for the choice of local axes and the POLY_ANISO input-basis control.
"""
from dataclasses import dataclass

import numpy as np

from . import aniso


@dataclass(frozen=True)
class Bilinear:
    """Isotropic, traceless symmetric and antisymmetric pieces of K."""
    matrix_cm: np.ndarray
    isotropic_cm: float
    symmetric_cm: np.ndarray
    antisymmetric_cm: np.ndarray

    @property
    def dm_cm(self):
        """d in +d.(S1 x S2), in the selected component conventions."""
        a = self.antisymmetric_cm
        return np.array([a[2, 1], a[0, 2], a[1, 0]])

    @property
    def weights_percent(self):
        """100 times relative Frobenius norms. All zero for zero K."""
        parts = [self.isotropic_cm*np.eye(3), self.symmetric_cm, self.antisymmetric_cm]
        norm = np.linalg.norm(self.matrix_cm)
        return 100*np.linalg.norm(parts, axis=(1, 2))/norm if norm else np.zeros(3)

    @property
    def singular_values_cm(self):
        """Invariant under independent rotations of the two spin frames."""
        return np.linalg.svd(self.matrix_cm, compute_uv=False)


def decompose(tensor):
    """Decompose a real scalar, diagonal or general 3x3 exchange tensor."""
    if np.iscomplexobj(tensor):
        raise ValueError('exchange must be real')
    k = aniso._tensor(tensor).copy()
    iso = np.trace(k)/3
    return Bilinear(k, float(iso), .5*(k+k.T)-iso*np.eye(3), .5*(k-k.T))


@dataclass(frozen=True)
class Site:
    """Local basis columns, axes and lab vector operators in this basis.

    axes, axes_resolved and phase_defined are None in the raw input basis.
    The first three operators are Q for exchange and the last three are
    L + g_e S. projection maps pseudospin to their rank-one components.
    """
    basis: np.ndarray
    axes: np.ndarray | None
    axes_resolved: np.ndarray | None
    phase_defined: np.ndarray | None
    operators: np.ndarray
    projection: np.ndarray

    @property
    def spin(self):
        return (len(self.basis)-1)/2


def _site(center, basis, axes):
    n = center.nstates
    if not isinstance(n, (int, np.integer)) or n < 2:
        raise ValueError('need at least two states per site')
    m = center.model.truncated(n)
    q = m.spin if center.exchange is None else aniso._vector(center.exchange, n, 'exchange')
    if basis == 'magnetic':
        p = aniso.pseudospin(m, size=n, axes=axes)
        u, frame, defined = p.basis, p.axes, p.defined
        # Only label a direction resolved if it belongs to a simple
        # eigenspace of the magnetic Gram matrix. This also covers user axes.
        g, principal = aniso.main_axes(m.moment)
        simple = np.isclose(g[:, None], g, rtol=1.e-7, atol=1.e-8).sum(axis=1) == 1
        resolved = np.any(simple[:, None] & (abs(principal.T @ frame) >= 1-1.e-8), axis=0)
    elif basis == 'input':
        if axes is not None:
            raise ValueError('axes require the magnetic basis')
        u = np.eye(n)
        frame = defined = resolved = None
    else:
        raise ValueError("basis must be 'magnetic' or 'input'")
    op = u.conj().T @ np.concatenate((q, m.moment)) @ u
    s = (n-1)/2
    linear = np.einsum('aij,bji->ab', op, aniso._spin(s)).real * (3/(n*s*(s+1)))
    return Site(u, frame, resolved, defined, op, linear)


def _multipoles(site, rank, normalized):
    n = len(site.basis)
    if not isinstance(rank, (int, np.integer)) or not 0 <= rank < n:
        raise ValueError('rank must lie between 0 and 2S')
    rows = []
    for q in range(-rank, rank+1):
        o = aniso._stevens(n, rank, q)
        norm2 = np.vdot(o, o).real
        z = np.einsum('aij,ji->a', site.operators, o).real
        rows.append(z/(np.sqrt(norm2) if normalized else norm2))
    return np.array(rows)


@dataclass(frozen=True)
class Pair:
    """Local frame and rank-one tensors, with the full pair operator retained."""
    left: Site
    right: Site
    exchange: Bilinear
    dipolar: Bilinear
    _coupling: np.ndarray

    @property
    def total(self):
        return decompose(self.exchange.matrix_cm + self.dipolar.matrix_cm)

    @property
    def lab(self):
        """Re-express both pseudospins in the common laboratory frame."""
        if self.left.axes is None or self.right.axes is None:
            raise ValueError('the input basis has no assigned magnetic axes')
        return decompose(self.left.axes @ self.total.matrix_cm @ self.right.axes.T)

    def operator_cm(self, *, bilinear=False, max_states=4096):
        """Pair Hamiltonian in product order, excluding on-site terms."""
        n = len(self.left.basis)*len(self.right.basis)
        if n > max_states:
            raise ValueError(f'{n} product states exceed max_states={max_states}')
        if bilinear:
            a, b = aniso._spin(self.left.spin), aniso._spin(self.right.spin)
            k = self.total.matrix_cm
        else:
            a, b = self.left.operators, self.right.operators
            k = self._coupling
        return -np.einsum('xy,xik,yjl->ijkl', k, a, b, optimize=True).reshape(n, n)

    def stevens_cm(self, left_rank, right_rank):
        """Coefficients of H in products O_k^q O_l^r, q,r ascending from -k,-l."""
        a = _multipoles(self.left, left_rank, False)
        b = _multipoles(self.right, right_rank, False)
        return -a @ self._coupling @ b.T

    @property
    def rank_norms_cm(self):
        """Frobenius norm of each (left rank, right rank) component of H."""
        a, b = ([_multipoles(site, k, True) for k in range(len(site.basis))]
                for site in (self.left, self.right))
        return np.array([[np.linalg.norm(x @ self._coupling @ y.T) for y in b] for x in a])

    @property
    def bilinear_fraction(self):
        """Share of the squared operator norm in rank (1,1), NaN for zero H."""
        power = self.rank_norms_cm**2
        norm = power.sum()
        return float(power[1, 1]/norm) if norm else np.nan


def project(left, right, exchange=0., *, dipolar=False, basis='magnetic', axes=(None, None)):
    """Project an ordered pair of aniso.Center objects onto local pseudospins.

    exchange is the lab-frame scalar, diagonal or general J of -Q1.T J Q2
    in cm^-1. dipolar adds the point-dipole term for positions in bohr.
    In the magnetic basis, axes can override either site's default principal
    axes with a right-handed frame in columns. Inspect axes_resolved and
    phase_defined. In the input basis the SOC levels are interpreted, in
    order, as M=+S,...,-S with no rotation or phase adjustment.
    """
    if not isinstance(axes, (tuple, list)) or len(axes) != 2:
        raise ValueError('give two local frames, using None for automatic axes')
    a, b = _site(left, basis, axes[0]), _site(right, basis, axes[1])
    t = np.zeros((6, 6))
    t[:3, :3] = decompose(exchange).matrix_cm
    if dipolar:
        t[3:, 3:] = -aniso._dipolar_tensor(left, right)

    def term(c):
        return decompose(a.projection[c].T @ t[c, c] @ b.projection[c])

    return Pair(a, b, term(slice(3)), term(slice(3, 6)), t)
