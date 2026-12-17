"""Ground-state Dyson orbitals of real DF-UCCSD IP/EA roots.

The two transition amplitudes are kept separate. See docs/M3_UEOM_DYSON.md
for the operator order, spin convention, normalization and validation.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DysonOrbitals:
    """Rows correspond to roots, even for one root. Pairs are (alpha, beta).

    'charged' and 'ground' identify the bra. MO rows include zeros on
    frozen orbitals. The packed eigenvectors obey left @ right.T = I.
    Energies are E(N +/- 1) - E(N) in Hartree, including for EA.
    """

    sector: str
    energies: np.ndarray
    right: np.ndarray
    left: np.ndarray
    charged_mo: tuple
    ground_mo: tuple
    charged_ao: tuple
    ground_ao: tuple

    @property
    def spin_residue(self):
        """Signed products in the orthonormal MO basis, shape (nroots, 2)."""
        return np.column_stack([np.einsum('pi,pi->p', c, g)
                                for c, g in zip(self.charged_mo, self.ground_mo)])

    @property
    def residue(self):
        """Trace of the Green's function residue, summed over spins."""
        return self.spin_residue.sum(axis=1)

    @property
    def pole_strength(self):
        """Product of the two spin-orbital norms, invariant to root scaling."""
        def norm(pair):
            return np.sqrt(sum(np.einsum('pi,pi->p', p, p) for p in pair))
        return norm(self.charged_mo) * norm(self.ground_mo)


def _pair(er, right, el, left, *, return_order=False):
    """Match roots in energy and invert overlaps only within tied spaces."""
    from scipy.optimize import linear_sum_assignment

    if not all(np.isrealobj(x) and np.isfinite(x).all()
               for x in (er, right, el, left)):
        raise ValueError('EOM properties require finite real eigenpairs')
    gap = abs(er[:, None] - el[None, :])
    # Match identical energies as a subspace. Do not rotate separated roots
    # to hide inaccurate or missing solutions.
    _, order = linear_sum_assignment(gap)
    if np.max(abs(er - el[order])) > 1e-7:
        raise RuntimeError('EOM left and right energies do not match')
    left = left[order].copy()
    remaining = np.ones(len(er), dtype=bool)
    for i in np.argsort(er):
        if not remaining[i]:
            continue
        block = remaining & (abs(er - er[i]) <= 1e-9)
        overlap = left[block] @ right[block].T
        s = np.linalg.svd(overlap, compute_uv=False)
        if s[-1] < 1e-8 * max(1., s[0]):
            raise RuntimeError('singular left/right overlap, check root selection')
        left[block] = np.linalg.solve(overlap, left[block])
        remaining[block] = False
    if np.max(abs(left @ right.T - np.eye(len(er)))) > 1e-5:
        raise RuntimeError('EOM roots are not biorthogonal, check convergence')
    return (left, order) if return_order else left


def _one_spin(sector, spin, t1, t2, l1, l2, left, right, einsum, concatenate):
    """Contract one spin channel without expanding the UCCSD tensors.

    Use the IP equations for EA by interchanging holes and particles. Then
    T1 -> -T1.T, T2 -> T2.transpose(2,3,0,1), similarly for Lambda.
    r2 is in PySCF order (opposite sign to a_a^+ a_j a_i in the IP
    equations). The two equivalent unlike-spin terms cancel the 1/2.
    """
    e = einsum
    s, u = spin, 1 - spin
    t, lam, other = t1[s], l1[s], l1[u]
    (x, y), (r, z) = left, right
    # Primary hole (IP) or particle (EA) has spin s. Spectator has s or u.
    x, r = x[s], r[s]
    ys, yu = y[3*s], y[2-s]
    zs, zu = z[3*s], z[2-s]
    ts, tu = t2[2*s], t2[1]
    ls, lu = l2[2*s], l2[1]
    if s:
        tu, lu = (v.transpose(1, 0, 3, 2) for v in (tu, lu))
    if sector == 'EA':
        t, lam, other = -t.T, -lam.T, -other.T
        ts, tu, ls, lu = (v.transpose(2, 3, 0, 1) for v in (ts, tu, ls, lu))
        ys, yu, zs, zu = (v.transpose(1, 2, 0) for v in (ys, yu, zs, zu))

    charged = t.T @ x - .5 * e('ijab,ijb->a', ts, ys) - e('ijab,ijb->a', tu, yu)
    ground = lam.T @ r - .5 * e('ijab,ijb->a', ls, zs) - e('ijab,ijb->a', lu, zu)
    primary = r - t @ ground - e('ija,ja->i', zs, lam) - e('ija,ja->i', zu, other)
    primary -= .5 * e('ijab,jab->i', ts, e('kjab,k->jab', ls, r))
    primary -= e('ijab,jab->i', tu, e('kjab,k->jab', lu, r))

    if sector == 'EA':
        return concatenate((charged, x)), concatenate((ground, primary))
    return concatenate((x, charged)), concatenate((primary, ground))


def _orbitals(cc, sector, energies, right, left, rows):
    """Insert frozen zeros and transform back with each spin's own MOs."""
    charged, ground = [], []
    for s, mask in enumerate(cc.get_frozen_mask()):
        for dest, side in ((charged, 0), (ground, 1)):
            c = np.zeros((len(energies), len(mask)))
            c[:, mask] = np.stack([row[s][side] for row in rows])
            dest.append(c)

    def ao(pair):
        return tuple(c @ mo.T for c, mo in zip(pair, cc.mo_coeff))

    return DysonOrbitals(sector, energies, right, left, tuple(charged), tuple(ground),
                         ao(charged), ao(ground))


def dyson_orbitals(cc, sector='IP', nroots=1, koopmans=False, guess=None,
                   *, core=None, spin=None):
    """Solve a matched pair of real IP or EA problems and contract on device."""
    import cupy as cp
    from electrolites import dfueom

    sector = sector.upper()
    if sector not in ('IP', 'EA'):
        raise ValueError("Dyson sector must be 'IP' or 'EA'")
    dfueom._check_nroots(nroots)
    if not cc.converged:
        raise RuntimeError('converge DFUCCSD before computing Dyson orbitals')
    if spin is not None and core is None:
        raise ValueError('spin selection requires a CVS core')
    if core is not None:
        from electrolites import cvs
        if sector != 'IP':
            raise ValueError('core selection requires IP')
        projection = cvs.space(cc, core, sector, spin)
    if (getattr(cc, '_lambda_kind', None) != 'ccsd'
            or not cc.converged_lambda or cc.l1 is None or cc.l2 is None):
        cc.solve_lambda()
    if not cc.converged_lambda:
        raise RuntimeError('DFUCCSD Lambda did not converge')

    eom = cc.EOMIP() if sector == 'IP' else cc.EOMEA()
    eom.conv_tol = min(1e-12, cc.conv_tol)
    # Energies can stabilize well before the transition amplitudes do.
    eom.conv_tol_residual = 1e-9
    h = eom.make_imds()

    def solve(n, left, target, guesses):
        if core is None:
            w, v = eom.kernel(n, left=left, koopmans=target, guess=guesses, imds=h)
            conv = eom.converged
        else:
            result = dfueom._on_pool(cvs._run)(eom, projection, n, left, target, guesses, h)
            w, v, conv = result.energies, result.vectors, result.converged
        if not np.all(conv):
            side = 'left' if left else 'right'
            raise RuntimeError(f'{side} EOM roots did not converge')
        return np.atleast_1d(w), np.atleast_2d(v)

    er, right = solve(nroots, False, koopmans, guess)
    el, left = solve(len(er), True, False, right)
    h = None
    left = _pair(er, right, el, left)
    l1 = tuple(cp.asarray(x) for x in cc.l1)
    l2 = tuple(cp.asarray(x) for x in cc.l2)
    rows = []
    for lv, rv in zip(left, right):
        lamp = eom.vector_to_amplitudes(cp.asarray(lv))
        ramp = eom.vector_to_amplitudes(cp.asarray(rv))
        row = []
        for spin in (0, 1):
            c, g = _one_spin(sector, spin, eom._cc.t1, eom._cc.t2, l1, l2,
                             lamp, ramp, dfueom._einsum, cp.concatenate)
            row.append((cp.asnumpy(c), cp.asnumpy(g)))
        rows.append(row)
    return _orbitals(cc, sector, er, right, left, rows)
