"""London and magnetic-balance derivatives in an orthogonalized NOCI subspace."""
import numpy as np

from . import _spinor_magnetic as mag, spinor_doublet as sd
from ._population import host
from ._sf_dhf import adjoint
from .spinor_noci import _plans


def _metric_response(system, a, b, s, h, center):
    """AO contraction for dS in <A|H-center|B> with diagonal orbital overlap.

    Each complementary product is multilinear in the smallest overlap.
    Its constant term is the exactly singular formula, and the linear
    term drops the last orbital on both sides. Peel off weak overlaps
    until the remaining block permits a stable inverse.
    """
    xp = system.xp
    density = xp.zeros((len(a), len(a)), dtype=xp.complex128)
    weight = 1.
    while len(s) > 1 and s[-1] < .1:
        density += weight*mag._cross(system, a, b, s[:-1], h, center)[0]
        weight *= s[-1]
        if weight == 0.:
            return density
        s = s[:-1]
        a, b, h = a[:, :-1], b[:, :-1], h[:-1, :-1]
    if len(s) == 1:
        return density-weight*center*(b@adjoint(a))

    inv = 1./xp.asarray(s)
    d = (b*inv)@adjoint(a)
    f = h+adjoint(a)@mag._potential(system, d)@b
    energy = .5*inv@xp.diag(h+f)
    density += weight*s.prod()*((energy-center)*d-(b*inv)@f@adjoint(a*inv))
    return density


def _explicit(system, mol, origin, balance, terms, out, extra):
    """Share a shell quartet derivative across determinant pairs."""
    if not terms:
        return
    for args, one_side in mag._kernels(system, mol, origin, balance, extra):
        for i, j, x, y in terms:
            out[:, i, j] += 2.*mag._explicit(args, one_side, x, y)
        del args
    terms.clear()


def _corrections(state, mol, origin, balance, s1, center):
    """Metric response and explicitly differentiated interaction."""
    sys = state._system
    xp = sys.xp
    c = state.generators
    count, m, n = c.shape
    metric = sd._metric(sys)
    orth = (sys.ao.T@metric)@c
    terms = []
    out = xp.zeros((3, count, count), dtype=xp.complex128)
    # Limit the resident transition-density list independently from
    # derivative shell pairs. Keep room for JK and the current SVD.
    fixed = state._cofactors.nbytes + c.nbytes + 16*24*m*m
    free = sys.max_memory*1.e6-sys.g.workspace_mb*1.e6-fixed
    cost = 2*16*m*m
    if free < 2*cost:
        raise MemoryError('insufficient memory for magnetic NOCI transition densities')
    capacity = max(1, int(min(free*.5, 192.e6)//cost))

    def add(i, j, x, y=None):
        terms.append((i, j, x, y))
        if len(terms) >= capacity:
            _explicit(sys, mol, origin, balance, terms, out, fixed+len(terms)*cost)

    for i in range(0, count, 2):
        for j in range(i, count):
            if i == j:
                u, s, vh = np.eye(n), np.ones(n), np.eye(n)
            else:
                overlap = host(adjoint(orth[i])@orth[j])
                if j == i+1:
                    overlap = .5*(overlap-overlap.T)
                u, s, vh = np.linalg.svd(overlap)
                if j == i+1:
                    s[-1] = 0.
            phase = np.linalg.det(u@vh)
            left, right = xp.asarray(u), xp.asarray(adjoint(vh))
            a, b = c[i]@left, c[j]@right
            h = adjoint(orth[i]@left)@sys.h@(orth[j]@right)
            w = _metric_response(sys, a, b, s, h, center)
            out[:, i, j] += phase*xp.einsum('xij,ji->x', s1, w)
            if n < 2:
                continue
            if i == j:
                add(i, j, a@adjoint(a))
            else:
                for x, y in _plans(s, u, vh, phase):
                    add(i, j, c[j]@xp.asarray(x)@adjoint(c[i]),
                        c[j]@xp.asarray(y)@adjoint(c[i]))
    _explicit(sys, mol, origin, balance, terms, out, fixed+len(terms)*cost)
    z = host(out)
    if np.max(abs(np.diagonal(z, axis1=-2, axis2=-1).imag)) > 1.e-8:
        raise ArithmeticError('complex diagonal Zeeman correction')
    for i in range(0, count, 2):
        z[:, i, i] = z[:, i, i].real
        for j in range(i, count):
            z[:, j, i] = z[:, i, j].conj()
            z[:, i+1, j ^ 1] = (1 if j % 2 else -1)*z[:, i, j].conj()
            z[:, j ^ 1, i+1] = z[:, i+1, j ^ 1].conj()
    return adjoint(state.coefficients)@z@state.coefficients


def zeeman(state, origin, balance):
    """Symmetric metric connection in the retained zero-field CI roots."""
    sys = state._system
    if np.any(sys.field) or np.any(sys.qfield):
        raise NotImplementedError('field-dependent magnetic bases require zero electric field')
    mol = mag._anchored(sys.mol, origin)
    h1, s1 = sd._field_matrices(sys, mol, origin, balance)
    center = state.energies[0]-sys.nuclear
    z = state.operator(h1)+_corrections(state, mol, origin, balance, s1, center)
    e = state.energies-state.energies[0]
    return z-.5*(e[:, None]+e[None, :])*state.operator(s1)
