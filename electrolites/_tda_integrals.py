"""Cartesian integral derivatives for the restricted TDA Lagrangian."""
import numpy as np
from pyscf.hessian import rhf


def _operators(exchange):
    """(omega, Hartree, exchange) weights for full and erf integrals."""
    weights = {0.: 0.}
    for k, omega in exchange:
        weights[omega] = weights.get(omega, 0.)+k
    for omega, k in weights.items():
        yield omega, float(omega == 0.), k


def _jk(eri, d, j, k):
    """Apply j J + k K, including nonsymmetric transition densities."""
    f = j*np.einsum('ijkl,kl->ij', eri, d) if j else np.zeros_like(d)
    if k:
        f += k*np.einsum('ikjl,kl->ij', eri, d)
    return f


def first(mf, ground, diff, p, exchange, singlet):
    """Explicit first derivatives at fixed densities, in atom-major order."""
    mol = mf.mol
    core = mf.nuc_grad_method().hcore_generator(mol)
    ds = -mol.intor('int1e_ipovlp', comp=3)
    shape = (3*mol.natm, mol.nao, mol.nao)
    overlap, fock, relax, trans = [np.zeros(shape) for _ in range(4)]
    for atom, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        rows = slice(3*atom, 3*atom+3)
        fock[rows] = core(atom)
        overlap[rows, lo:hi] = ds[:, lo:hi]
    overlap += overlap.transpose(0, 2, 1).copy()
    for omega, coulomb, k in _operators(exchange):
        for a, g in _eri_first(mol, omega):
            fock[a] += _jk(g, ground, coulomb, -.5*k)
            relax[a] += _jk(g, diff, coulomb, -.5*k)
            trans[a] += _jk(g, p, 2.*singlet*coulomb, -k)
    return overlap, fock, relax, trans


def _eri_first(mol, omega):
    """Evaluate one integral family at a time, restoring omega before yielding."""
    with mol.with_range_coulomb(omega):
        bra = -mol.intor('int2e_ip1', comp=3, aosym='s1')
    for atom, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        for j in range(3):
            # Place the derivative on every AO belonging to this atom.
            g = np.zeros_like(bra[j])
            g[lo:hi] = bra[j, lo:hi]
            g = g+g.swapaxes(0, 1)
            g += g.transpose(2, 3, 0, 1).copy()
            yield 3*atom+j, g


def _density(d, r, p, coulomb, k, singlet):
    """Symmetrized multiplier of (ij|kl) in the stationary Lagrangian."""
    b = np.einsum('ij,kl->ijkl', .5*d+r, d)
    if not coulomb:
        b = -.5*k*b.transpose(0, 2, 1, 3)
    elif k:
        b -= .5*k*b.transpose(0, 2, 1, 3).copy()
    if singlet and coulomb:
        b += 2*np.einsum('ij,kl->ijkl', p, p)
    if k:
        b -= k*np.einsum('ik,jl->ijkl', p, p)
    b = b+b.swapaxes(0, 1)
    b = b+b.swapaxes(2, 3)
    return (b+b.transpose(2, 3, 0, 1))*.125


def _eri_second(mol, b, centers):
    """Sum same-index, same-pair and opposite-pair derivatives once each."""
    n = mol.nao
    h = np.zeros((mol.natm, mol.natm, 3, 3))
    # Stream one atom of the first shell index. No displacement-by-ERI array.
    for a, (s, t, i, j) in enumerate(mol.aoslice_by_atom()):
        def block(name):
            shls = (s, t)+(0, mol.nbas)*3
            return mol.intor(name, comp=9, aosym='s1', shls_slice=shls).reshape(3, 3, j-i, n, n, n)

        h[a, a] += 4*np.einsum('xyijkl,ijkl->xy', block('int2e_ipip1'), b[i:j])
        same = np.einsum('xyijkl,ijkl->jxy', block('int2e_ipvip1'), b[i:j])
        cross = np.einsum('xyijkl,ijkl->kxy', block('int2e_ip1ip2'), b[i:j])
        np.add.at(h[a], centers, 4*same+8*cross)
    return h


def second(mf, d, r, p, w, exchange, singlet):
    """Fixed-density nuclear, core, overlap and two-electron Hessian."""
    mol = mf.mol
    hess = mf.Hessian()
    core = hess.hcore_generator(mol)
    aa, ab, _ = rhf.get_ovlp(mol)
    rows = [slice(i, j) for i, j in mol.aoslice_by_atom()[:, 2:]]
    centers = np.repeat(np.arange(mol.natm), [s.stop-s.start for s in rows])
    h = hess.hess_nuc(mol)
    for omega, coulomb, k in _operators(exchange):
        b = _density(d, r, p, coulomb, k, singlet)
        with mol.with_range_coulomb(omega):
            h += _eri_second(mol, b, centers)
    for a, i in enumerate(rows):
        h[a, a] -= 2*np.einsum('xyij,ij->xy', aa[:, :, i], w[i])
        for b, j in enumerate(rows):
            h[a, b] += np.einsum('xyij,ij->xy', core(a, b), d+r)
            h[a, b] -= 2*np.einsum('xyij,ij->xy', ab[:, :, i, j], w[i, j])
    return h.transpose(0, 2, 1, 3).reshape(3*mol.natm, -1)
