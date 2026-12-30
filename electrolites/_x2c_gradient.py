"""Stationary nuclear gradients of the one-body-projected Coulomb model."""
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from pyscf.grad.rhf import grad_nuc

from . import scalar_rel
from ._population import host
from ._x2c_eri import _size


@dataclass(frozen=True)
class Gradient:
    """Nuclear energy derivatives in Eh/bohr and in the requested atom order."""
    atoms: tuple
    one: np.ndarray
    interaction: np.ndarray
    projection: np.ndarray
    pulay: np.ndarray
    nuclear: np.ndarray

    @property
    def total(self):
        return self.one + self.interaction + self.projection + self.pulay + self.nuclear


def _field(ints):
    """Bra spatial derivatives of the uniform field in LL and p.Vp.

    The exact derivative expansion commutes with the gradient on the
    small component. Both spaces are in the same fixed laboratory frame.
    """
    from .isc.somf_gpu import cart_mol, deriv_basis, projection_residual

    mol = ints.xmol
    derived, t = deriv_basis(mol)
    if not projection_residual(mol, derived, t) < 1.e-10:
        raise ValueError('inaccurate derivative basis for the X2C electric field')
    pair = derived + cart_mol(mol)
    shells = (0, derived.nbas, derived.nbas, pair.nbas)
    with pair.with_common_orig(ints.origin):
        v = pair.intor('int1e_r', shls_slice=shells)
        w = pair.intor('int1e_sprsp', shls_slice=shells)[3::4]

    def contract(block):
        b = np.einsum('x,xij->ij', ints.field, block)
        if not mol.cart:
            b = b @ mol.cart2sph_coeff()
        return t @ b
    return contract(v), contract(w)


def _derivatives(maps, ds, dt, dv, dw):
    """Total core, overlap and map derivatives in a parallel AO gauge."""
    xp, tr = maps.xp, maps.tr
    dual = scalar_rel._Dual
    ds, dt, dv, dw = (xp.asarray(x) for x in (ds, dt, dv, dw))
    b, u, c = tr.b, maps.back, maps.contr
    overlap = b.T @ ds @ b

    def orth(dx, x):
        a = overlap @ x
        return b.T @ dx @ b - .5*(a + a.swapaxes(1, 2))

    # Keep B orthonormal without choosing eigenvector derivatives
    # inside degenerate subspaces of the kinetic energy.
    basis = dual(b, -.5*b @ overlap)
    back = dual(u, .5*overlap @ u)
    kin = dual(xp.diag(tr.t), orth(dt, xp.diag(tr.t)))
    potential = dual(tr.v, orth(dv, tr.v))
    w = dual(tr.w, orth(dw, tr.w))
    p, pinv = scalar_rel._momentum(xp, tr.t, kin.d)
    ll, ls, ss = potential.d, p.d*tr.c, (pinv @ w @ pinv).d
    dec = maps.dec
    x, r = dec._response(ll, ls, ss)
    h = dec._project(x, r, ll, ls, ss)
    # Differentiate the small corrections to C and T+V. This avoids
    # significant cancellation in a steep uncontracted basis.
    large = (basis @ (r - dual(xp.eye(len(tr.t)))) @ back).d
    small = (basis @ pinv @ x @ r @ back).d
    hcore = c.T @ (dt+dv) @ c + (back.T @ (h-kin-potential) @ back).d
    return hcore, c.T @ ds @ c, large, small


def core_derivatives(ints):
    """Static nuclei and optional laboratory-frame electric field terms."""
    mol = ints.xmol
    field = _field(ints) if np.any(ints.field) else None
    derivatives = scalar_rel._integral_derivatives(mol)
    rows = mol.aoslice_by_atom()[:, 2:]

    def one_center(ia):
        ds, dt, dv, dw = derivatives(ia)
        if field is not None:
            sl = slice(*rows[ia])
            for a, op in zip((dv, dw), field, strict=True):
                a[:, sl, :] -= op[:, sl, :]
                a[:, :, sl] -= op[:, sl, :].swapaxes(1, 2)
        return ds, dt, dv, dw

    return one_center


def _one_body(ints, d, ewdm, atoms):
    maps = ints._maps
    if not maps.tr.full:
        raise ValueError('nuclear gradients need a linearly independent primitive basis')
    xp = maps.xp
    adj = ints._adjoint(d, False)
    charge = d[0] + d[1]
    derivatives = core_derivatives(ints)
    terms = xp.empty((3, len(atoms), 3))
    for i, ia in enumerate(atoms):
        ds, dt, dv, dw = derivatives(ia)
        h, s, large, small = _derivatives(maps, ds, dt, dv, dw)
        terms[0, i] = xp.einsum('xij,ij->x', h, charge)
        terms[1, i] = (xp.einsum('xij,ij->x', large, adj[0])
                       + xp.einsum('xij,ij->x', small, adj[1]))
        terms[2, i] = -xp.einsum('xij,ij->x', s, ewdm)
    return host(terms)


def _blocks(loc, start, end, max_ao, limit):
    while start < end:
        stop = start+1
        while stop < min(end, start+limit) and loc[stop+1]-loc[start] <= max_ao:
            stop += 1
        yield start, stop, slice(loc[start], loc[stop])
        start = stop


def _tiles(ints, atom, components, max_memory, reserve):
    """Stream shell pairs i,j. Pack only the undifferentiated k,l pair."""
    mol = ints.xmol
    loc = list(map(int, mol.ao_loc_nr()))
    n = loc[-1]
    start, end = mol.aoslice_by_atom()[atom, :2]
    limit = mol.nbas if ints.block_size is None else int(ints.block_size)
    # Live g, exchange, both Z's, spin densities, map derivatives and
    # slack for the full quaternion slab before reducing it on the host.
    r, p = _size(n), _size(ints.mol.nao)
    fixed = max(reserve, 8*(2*r*p + 2*p*p + 70*n*n))
    budget = min(1.e6*max_memory, fixed+192.e6)
    per = (components+14)*8*r
    size = int((budget-fixed)//per)
    max_shell = int(max(np.diff(loc)))
    if start == end:
        return
    min_size = max_shell*int(max(np.diff(loc[start:end+1])))
    if size < min_size:
        # Only the user's budget is a hard limit.
        size = min_size
        needed = fixed + per*min_size
        if needed > 1.e6*max_memory:
            raise MemoryError(f'X2C Coulomb gradients need {needed/1.e6:.2f} MB for a shell pair')
    max_i = size//n if size >= n*max_shell else size//max_shell
    for i, ie, si in _blocks(loc, start, end, max_i, limit):
        for j, je, sj in _blocks(loc, 0, mol.nbas, size//(si.stop-si.start), limit):
            yield si, sj, (i, ie, j, je, 0, mol.nbas, 0, mol.nbas)


def _interaction(ints, d, atoms, max_memory):
    maps = (ints.large, ints.small)
    blocks = [[a @ d @ b.T for b in maps] for a in maps]
    return interaction(ints, blocks, atoms, max_memory)


def interaction(ints, blocks, atoms, max_memory, reserve=0):
    """Explicit ERI term with both rectangular orbital maps held fixed.

    Differentiate slot i and use the two scalar pair symmetries and
    interchange of the electrons. k>=l is packed with symmetric exchange.
    Includes all ordered LL, LS, SL, SS pairs of electron densities.
    """
    from ._population import array_module
    xp = array_module(blocks[0][0])
    mol = ints.xmol
    k, lidx = xp.tril_indices(mol.nao)
    w = xp.where(k == lidx, 1., 2.)
    total = [blocks[i][i].sum(axis=0) for i in (0, 1)]
    labels = ((('int2e_ip1', 3), ('int2e_ip1spsp2', 12)),
              (('int2e_ipspsp1', 12), ('int2e_ipspsp1spsp2', 48)))
    grad = xp.zeros((len(atoms), 3))
    for u in (0, 1):
        for v in (0, 1):
            label, comp = labels[u][v]
            cross = blocks[u][v]
            charge = total[v][k, lidx]
            for row, ia in enumerate(atoms):
                for i, j, shells in _tiles(ints, ia, comp, max_memory, reserve):
                    raw = mol.intor(label, comp=comp, aosym='s2kl', shls_slice=shells)
                    # Identity-identity entry of each Pauli block.
                    g = xp.asarray(np.ascontiguousarray(raw[comp//3-1::comp//3]))
                    del raw
                    weights = total[u][i, j, None]*charge
                    for spin in cross:
                        di, dj = spin[i], spin[j]
                        weights -= .5*(di[:, k][:, None]*dj[:, lidx][None]
                                       + di[:, lidx][:, None]*dj[:, k][None])
                    weights *= w
                    grad[row] -= 2.*xp.einsum('xijp,ijp->x', g, weights)
                    del g, weights
    return host(grad)


def centers(mol, atoms, components):
    if not isinstance(components, (bool, np.bool_)):
        raise TypeError('components must be boolean')
    atoms = tuple(range(mol.natm) if atoms is None else atoms)
    if (not atoms or not all(isinstance(i, Integral) and not isinstance(i, bool)
                             and 0 <= i < mol.natm for i in atoms) or len(set(atoms)) != len(atoms)):
        raise ValueError('give distinct zero-based atom indices')
    atoms = tuple(map(int, atoms))
    return atoms


def gradient(state, atoms, components):
    ints = state.integrals
    mol = ints.mol
    xp = ints._maps.xp
    d = ints._spins(state.density)
    atoms = centers(mol, atoms, components)
    j, k = ints.get_jk(d)
    f = ints.hcore + j.sum(axis=0)-k
    ewdm = xp.sum(d @ f @ d, axis=0)
    one, projection, pulay = _one_body(ints, d, ewdm, atoms)
    interaction = _interaction(ints, d, atoms, ints.max_memory)
    nuc = grad_nuc(mol, list(atoms)) - mol.atom_charges()[list(atoms), None]*ints.field
    result = Gradient(atoms, one, interaction, projection, pulay, nuc)
    if not np.isfinite(result.total).all():
        raise ArithmeticError('nonfinite X2C Coulomb gradient')
    return result if components else result.total
