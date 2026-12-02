"""Vibrational analysis at a minimum-energy crossing point (MECP): the
quantities the nonadiabatic statistical theory takes from the crossing
seam (Harvey, PCCP 9, 331 (2007); NAST manual §2.3; SPINKS step 6).

Given the two states' Cartesian gradients g1, g2 and Hessians H1, H2 at the
MECP:

* the gradient gap |dg| = |g1 - g2| and the mean gradient
  g_bar = sqrt(|g1.n| |g2.n|), n = dg/|dg| (or sqrt(|g1||g2|));
* the reaction coordinate, the seam normal in mass-weighted coordinates
  s = P_TR^perp M^-1/2 dg / norm, and its reduced mass mu = 1/sum_i s_i^2/m_i;
* the effective Hessian -- the Hessian of the Lagrangian E1 - lam (E1 - E2)
  that is stationary at the MECP, lam = g1.dg/|dg|^2:
      H_eff = (1 - lam) H1 + lam H2,
  which is label-symmetric (swapping the states maps lam to 1 - lam), and
  whose projection onto the 3N - 7 (3N - 6 for a linear molecule)
  directions orthogonal to translations, rotations and s gives the
  crossing point's transverse frequencies.

``weights='norm'`` uses the gradient-norm weights instead,
H_eff = (|g2| H1 +- |g1| H2) / (|g2| +- |g1|), + for a peaked and - for a
sloped crossing, which equals the Lagrangian form when g1 and g2 are exactly
collinear (a converged MECP) and is what SPINKS evaluates.  SPINKS puts the
reaction's *reference* state in the H1 slot, so its weights are those of
the low-spin state's Hessian only when the reference is the low-spin state;
here the slots follow the gradients passed, whichever state is the
reference.

NumPy only; all inputs in atomic units (Eh, bohr) and masses in daltons.
"""
from dataclasses import dataclass, field

import numpy as np

# sqrt(Eh / (bohr^2 u)) in cm-1, CODATA 2018
_EH = 4.3597447222071e-18
_BOHR = 5.29177210903e-11
_AMU = 1.66053906660e-27
_C_CM = 2.99792458e10
FREQ_CONV = np.sqrt(_EH / (_BOHR ** 2 * _AMU)) / (2.0 * np.pi * _C_CM)


def trans_rot_basis(coords_bohr, masses, tol=1e-8):
    """Orthonormal basis (3N, 6 or 5) of mass-weighted rigid translations
    and infinitesimal rotations about the centre of mass."""
    xyz = np.asarray(coords_bohr, dtype=float).reshape(-1, 3)
    m = np.asarray(masses, dtype=float)
    r = xyz - (m @ xyz) / m.sum()
    sq = np.sqrt(m)
    n = len(m)
    vecs = np.zeros((3 * n, 6))
    for k in range(3):
        vecs[k::3, k] = sq
    # rotation about axis k: displacement e_k x r
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1.0
        vecs[:, 3 + k] = (np.cross(e, r) * sq[:, None]).ravel()
    u, sv, _ = np.linalg.svd(vecs, full_matrices=False)
    return u[:, sv > tol * sv[0]]


def effective_hessian(h1, h2, g1, g2, weights='lagrange'):
    """(H_eff, lam): H_eff = (1 - lam) H1 + lam H2; see the module
    docstring for the two weightings."""
    g1, g2 = np.ravel(g1), np.ravel(g2)
    dg = g1 - g2
    if weights == 'lagrange':
        lam = float(g1 @ dg / (dg @ dg))
    elif weights == 'norm':
        a, b = np.linalg.norm(g1), np.linalg.norm(g2)
        if g1 @ g2 < 0.0:
            lam = a / (a + b)
        else:
            if abs(b - a) < 1e-14:
                raise ValueError('sloped crossing with equal gradient norms: '
                                 'the norm weights are singular')
            lam = -a / (b - a)
    else:
        raise ValueError(f'unknown effective-Hessian weights {weights!r}')
    return (1.0 - lam) * np.asarray(h1) + lam * np.asarray(h2), lam


@dataclass
class SeamAnalysis:
    grad: float                  # |g1 - g2|, Eh/bohr
    gradmean: float              # sqrt(|g1.n| |g2.n|), Eh/bohr
    gradmean_norms: float        # sqrt(|g1| |g2|), Eh/bohr
    redmass_amu: float
    kind: str                    # 'peaked' (g1.g2 < 0) or 'sloped'
    lam: float
    frequencies_cm1: np.ndarray  # real transverse frequencies, ascending
    imaginary_cm1: np.ndarray    # imaginary ones, as negative numbers
    rc_cart: np.ndarray          # unit Cartesian reaction-coordinate direction
    rc_mw: np.ndarray            # unit mass-weighted seam normal s
    norms: tuple = ()            # (|g1|, |g2|)
    extra: dict = field(default_factory=dict)

    @property
    def all_frequencies_cm1(self):
        return np.concatenate([self.imaginary_cm1, self.frequencies_cm1])


def analyze(h1, h2, g1, g2, masses, coords_bohr, weights='lagrange',
            freq_conv=FREQ_CONV, imag_tol_cm1=0.0, heff=None):
    """The crossing point's kinetic parameters (:class:`SeamAnalysis`).

    ``h1``, ``h2``: Cartesian Hessians (3N, 3N), Eh/bohr^2; ``g1``, ``g2``:
    gradients (N, 3) or (3N,), Eh/bohr; ``masses``: (N,) daltons.
    Frequencies with |nu| <= ``imag_tol_cm1`` count as real (signed).
    ``heff``: a Cartesian effective Hessian to use instead of building one
    from ``h1``, ``h2`` (``lam`` is then reported as None).
    """
    g1, g2 = np.ravel(g1).astype(float), np.ravel(g2).astype(float)
    m3 = np.repeat(np.asarray(masses, dtype=float), 3)
    if g1.size != m3.size or np.shape(h1) != (m3.size, m3.size):
        raise ValueError('gradient, Hessian and mass dimensions disagree')
    dg = g1 - g2
    grad = float(np.linalg.norm(dg))
    n = dg / grad
    a, b = float(np.linalg.norm(g1)), float(np.linalg.norm(g2))
    gradmean = float(np.sqrt(abs(g1 @ n) * abs(g2 @ n)))

    sq = np.sqrt(m3)
    z = trans_rot_basis(coords_bohr, masses)
    seed = dg / sq
    s = seed - z @ (z.T @ seed)
    s /= np.linalg.norm(s)
    x = s / sq                      # Cartesian displacement of the RC
    redmass = float(1.0 / (x @ x))

    if heff is None:
        heff, lam = effective_hessian(h1, h2, g1, g2, weights)
    else:
        lam = None
    heff_mw = heff / np.outer(sq, sq)
    # the transverse space: complement of span(Z, s)
    rem = np.column_stack([z, s])
    q, _ = np.linalg.qr(np.column_stack([rem, np.eye(m3.size)]))
    q = q[:, rem.shape[1]:]
    hq = q.T @ heff_mw @ q
    ev = np.linalg.eigvalsh(0.5 * (hq + hq.T))
    nu = np.sign(ev) * np.sqrt(np.abs(ev)) * freq_conv
    real = nu[nu >= -imag_tol_cm1]
    imag = nu[nu < -imag_tol_cm1]
    return SeamAnalysis(
        grad=grad, gradmean=gradmean, gradmean_norms=float(np.sqrt(a * b)),
        redmass_amu=redmass, kind='peaked' if g1 @ g2 < 0.0 else 'sloped',
        lam=lam, frequencies_cm1=np.sort(real), imaginary_cm1=np.sort(imag),
        rc_cart=x / np.linalg.norm(x), rc_mw=s, norms=(a, b),
        extra={'heff_mw': heff_mw, 'transverse_basis': q})


def principal_moments(coords_bohr, masses):
    """Principal moments of inertia, amu bohr^2, ascending (NAST's
    ``inertR`` / ``inertX`` units)."""
    xyz = np.asarray(coords_bohr, dtype=float).reshape(-1, 3)
    m = np.asarray(masses, dtype=float)
    r = xyz - (m @ xyz) / m.sum()
    t = np.einsum('i,ij,ik->jk', m, r, r)
    inertia = np.trace(t) * np.eye(3) - t
    return np.linalg.eigvalsh(inertia)


def harmonic_frequencies(hess, masses, coords_bohr, freq_conv=FREQ_CONV):
    """Frequencies (cm-1, imaginary negative) of a minimum's Hessian with
    translations and rotations projected out."""
    m3 = np.repeat(np.asarray(masses, dtype=float), 3)
    sq = np.sqrt(m3)
    hmw = np.asarray(hess) / np.outer(sq, sq)
    z = trans_rot_basis(coords_bohr, masses)
    q, _ = np.linalg.qr(np.column_stack([z, np.eye(m3.size)]))
    q = q[:, z.shape[1]:]
    hq = q.T @ hmw @ q
    ev = np.linalg.eigvalsh(0.5 * (hq + hq.T))
    return np.sign(ev) * np.sqrt(np.abs(ev)) * freq_conv
