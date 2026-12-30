"""Complete-spectrum checks of the orbital response, independent of CC equations."""
import itertools

import numpy as np


def magnetic(mol, origin):
    """Construct +L(O)/2 from L(0) and separately integrated linear momentum."""
    with mol.with_common_orig(np.zeros(3)):
        l0 = -1j*mol.intor('int1e_cg_irxp', comp=3)
    p = 1j*mol.intor('int1e_ipovlp', comp=3)  # gradient on bra
    return .5*(l0-np.cross(origin, p, axis=0))


def spectrum_from_states(e, r, h, z):
    """All six orderings of two electric (+r) and one magnetic (+L/2) perturbation."""
    gap = e[1:]-e[0]
    ops = r, r, h
    axis = -1, 1, 0
    t, dt = np.zeros((2, 3, 3, 3), complex)
    for i, j, k in itertools.permutations(range(3)):
        mid = ops[j][:, 1:, 1:]-ops[j][:, 0, 0, None, None]*np.eye(len(gap))
        a, b = 1/(gap+axis[i]*z), 1/(gap-axis[k]*z)
        perm = np.argsort((i, j, k))

        def term(s, u):
            return np.einsum('in,jnm,km->ijk', ops[i][:, 0, 1:]*s, mid,
                             ops[k][:, 1:, 0]*u).transpose(perm)

        t -= term(a, b)
        dt -= term(-axis[i]*a*a, b)+term(a, axis[k]*b*b)
    return t, dt


def _epsilon():
    e = np.zeros((3, 3, 3))
    e[0, 1, 2] = e[1, 2, 0] = e[2, 0, 1] = 1.
    return e-e.swapaxes(0, 1)


def faraday_from_states(e, d, m):
    """Separate SOS A and B terms with physical moments d=-r and m=-L/2."""
    gap, eps = e-e[0], _epsilon()
    rows = []
    for j in range(1, len(gap)):
        g = gap[j]
        # Include the ground state in the second SOS of Eq. (3).
        group = np.abs(gap-g) < 1.e-9
        mix = np.einsum('ak,bk,k->ba', m[:, 1:, 0], d[:, j, 1:], 1./gap[1:])
        mix += np.einsum('ak,bk,k->ba', m[:, j, ~group], d[:, ~group, 0],
                         1./(gap[~group]-g))
        b = np.einsum('abc,a,bc', eps, d[:, 0, j], mix).imag
        a = .5*np.einsum('abc,a,ck,bk', eps, d[:, 0, j], m[:, j, group],
                          d[:, group, 0]).imag
        rows.append((g, a, b))
    return np.array(rows)


def broaden(terms, freq, include_negative=True):
    """Full contraction with unnormalized Lorentzians, including mirror poles."""
    w = np.atleast_1d(freq)
    g, a, b = terms.T

    def bands(x):
        delta = g-x[:, None].real
        den = delta**2+x[:, None].imag**2
        line = x[:, None].imag/den
        return line @ b, (2*line*delta/den) @ a

    bp, ap = bands(w)
    if include_negative:
        bm, am = bands(-w.conj())
        bp, ap = bp+bm, ap+am
    return 2*bp, 2*ap
