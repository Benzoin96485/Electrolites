"""Spatial moments of the scalar nonlocal current through second order."""
from functools import lru_cache
from itertools import product

import numpy as np
from pyscf import gto

from ._magnetic_ecp import _raised, check


def _site(mol, aux, ids, norm, site, path, multipoles, curvature):
    # In local coordinates the bra is x and the ket is y. Expand x and y
    # about their own AO centers without changing primitive contractions.
    centers = np.repeat([mol.bas_coord(i) for i in range(mol.nbas)],
                        np.diff(mol.ao_loc_nr(cart=True)), axis=0)
    centers -= mol.atom_coord(site)
    table = mol._ecpbas
    aux._ecpbas = table[(table[:, gto.ATOM_OF] == site) & (table[:, gto.ANG_OF] >= 0)]
    ket = 2 if (path == 'straight' and multipoles) or curvature is not None else 1
    v = aux.intor('ECPscalar_cart', shls_slice=(0, aux.nbas, 0, ket*mol.nbas))

    @lru_cache(maxsize=None)
    def expansion(axes):
        terms = {}
        for mask in product((False, True), repeat=len(axes)):
            powers = tuple(i for i, take in zip(axes, mask) if take)
            coeff = norm[len(powers)]
            for i, take in zip(axes, mask):
                if not take:
                    coeff = coeff*centers[:, i]
            terms[powers] = terms.get(powers, 0.)+coeff
        return [(ids[p], c) for p, c in terms.items()]

    def integral(left, right):
        return sum(v[np.ix_(i, j)]*c[:, None]*d for i, c in expansion(left)
                   for j, d in expansion(right))

    @lru_cache(maxsize=None)
    def odd(left, right):
        # <x^left | V | y^right> minus the reverse path.
        a = integral(left, right)
        return a-a.T

    if curvature is not None:
        # Symmetrize this half after contraction with a real density.
        # The full coefficient is -(x_i-y_i)(x_j-y_j) V(x,y).
        for i in range(3):
            for j in range(i, 3):
                curvature(i, j, integral((i,), (j,))-integral((i, j), ()))

    velocity = np.stack([odd((k,), ()) for k in range(3)])
    if not multipoles:
        return velocity, None, None
    a = np.empty((3, 3, *velocity.shape[-2:]))
    b = np.empty((3, 3, *velocity.shape))
    for i, j in product(range(3), repeat=2):
        ij = tuple(sorted((i, j)))
        a[i, j] = odd(ij, ())/2
        if path == 'straight':
            a[i, j] += odd((j,), (i,))/2
        for k in range(3):
            b[i, j, k] = odd(tuple(sorted((i, j, k))), ())/3
            if path == 'straight':
                b[i, j, k] += (odd(tuple(sorted((i, k))), (j,))
                               + odd(tuple(sorted((j, k))), (i,))
                               - 2*odd(ij, (k,)))/6
    return velocity, a, b


def uniform(mol, dm=None):
    """Derivatives of exp(i A.(y-x)) V(x,y) at constant vector potential.

    Return V'/i in the bra-gradient convention and, if dm is supplied,
    the contraction of V'' with the real symmetric AO density.
    """
    curvature = None
    contract = None
    if dm is not None:
        if not mol.cart:
            c = mol.cart2sph_coeff()
            dm = c @ dm @ c.T
        curvature = np.zeros((3, 3))

        def contract(i, j, half):
            curvature[i, j] += 2*np.einsum('ij,ji->', dm, half)
            curvature[j, i] = curvature[i, j]

    # The velocity in moments runs from ket to bra. V'/i has the reverse sign.
    v = moments(mol, np.zeros(3), 'straight', False, curvature=contract)[0]
    return -v, curvature


def moments(mol, origin, path, multipoles=True, *, record=None, curvature=None):
    """Matrices of integral dz, z_i dz and z_i z_j dz from ket to bra.

    The path runs via the ECP site or along the straight segment. The
    moments multiply V(r,u) and add to the real gradient convention.
    A local potential makes a zero contribution at every order.
    """
    check(mol, path)
    degree = 1 if curvature is None else 2
    aux, ids, norm = _raised(mol, 3 if multipoles else degree)
    c = None if mol.cart else mol.cart2sph_coeff()
    nao = mol.nao
    velocity = np.zeros((3, nao, nao))
    first = np.zeros((3, 3, nao, nao)) if multipoles else None
    second = np.zeros((3, 3, 3, nao, nao)) if multipoles else None
    table = mol._ecpbas
    sites = table[table[:, gto.ANG_OF] >= 0, gto.ATOM_OF]
    for site in np.unique(sites):
        v, a, b = _site(mol, aux, ids, norm, site, path, multipoles, curvature)
        v = v if c is None else c.T @ v @ c
        velocity += v
        if multipoles:
            if c is not None:
                a, b = c.T @ a @ c, c.T @ b @ c
            if record is not None:
                record(site, v, a, b)
            shift = mol.atom_coord(site)-origin
            first += a+shift[:, None, None, None]*v
            move = shift[:, None, None, None, None]*a
            second += b+move+move.swapaxes(0, 1)
            second += np.outer(shift, shift)[:, :, None, None, None]*v
    return velocity, first, second
