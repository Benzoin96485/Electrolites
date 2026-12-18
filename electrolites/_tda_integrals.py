"""Cartesian integral derivatives for the restricted TDA Lagrangian."""
import numpy as np
from pyscf.hessian import rhf


def _jk(eri, d, j, k):
    """Apply j J + k K, including nonsymmetric transition densities."""
    f = j*np.einsum('ijkl,kl->ij', eri, d)
    if k:
        f += k*np.einsum('ikjl,kl->ij', eri, d)
    return f


def first(mf, ground, diff, p, hybrid, singlet):
    """Explicit first derivatives at fixed densities, in atom-major order."""
    mol = mf.mol
    core = mf.nuc_grad_method().hcore_generator(mol)
    ds = -mol.intor('int1e_ipovlp', comp=3)
    bra = -mol.intor('int2e_ip1', comp=3, aosym='s1')
    shape = (3*mol.natm, mol.nao, mol.nao)
    overlap, fock, relax, trans = [np.empty(shape) for _ in range(4)]
    for atom, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        h = core(atom)
        for j in range(3):
            a = 3*atom+j
            s = np.zeros_like(ground)
            s[lo:hi] = ds[j, lo:hi]
            overlap[a] = s+s.T
            # Place the derivative on every AO belonging to this atom.
            g = np.zeros_like(bra[j])
            g[lo:hi] = bra[j, lo:hi]
            g = g+g.swapaxes(0, 1)
            g += g.transpose(2, 3, 0, 1).copy()
            fock[a] = h[j]+_jk(g, ground, 1., -.5*hybrid)
            relax[a] = _jk(g, diff, 1., -.5*hybrid)
            trans[a] = _jk(g, p, 2.*singlet, -hybrid)
    return overlap, fock, relax, trans


def _density(d, r, p, hybrid, singlet):
    """Symmetrized multiplier of (ij|kl) in the stationary Lagrangian."""
    b = np.einsum('ij,kl->ijkl', .5*d+r, d)
    b -= .5*hybrid*b.transpose(0, 2, 1, 3).copy()
    if singlet:
        b += 2*np.einsum('ij,kl->ijkl', p, p)
    if hybrid:
        b -= hybrid*np.einsum('ik,jl->ijkl', p, p)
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


def second(mf, d, r, p, w, hybrid, singlet):
    """Fixed-density nuclear, core, overlap and two-electron Hessian."""
    mol = mf.mol
    hess = mf.Hessian()
    core = hess.hcore_generator(mol)
    aa, ab, _ = rhf.get_ovlp(mol)
    rows = [slice(i, j) for i, j in mol.aoslice_by_atom()[:, 2:]]
    centers = np.repeat(np.arange(mol.natm), [s.stop-s.start for s in rows])
    h = _eri_second(mol, _density(d, r, p, hybrid, singlet), centers)
    h += hess.hess_nuc(mol)
    for a, i in enumerate(rows):
        h[a, a] -= 2*np.einsum('xyij,ij->xy', aa[:, :, i], w[i])
        for b, j in enumerate(rows):
            h[a, b] += np.einsum('xyij,ij->xy', core(a, b), d+r)
            h[a, b] -= 2*np.einsum('xyij,ij->xy', ab[:, :, i, j], w[i, j])
    return h.transpose(0, 2, 1, 3).reshape(3*mol.natm, -1)
