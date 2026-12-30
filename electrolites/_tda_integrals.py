"""Direct Cartesian integral derivatives for the restricted and unrestricted TD Lagrangians."""
import numpy as np
from pyscf.hessian import rhf
from pyscf.scf import jk


def _operators(exchange):
    """(omega, Hartree, exchange) weights for full and erf integrals."""
    weights = {0.: 0.}
    for k, omega in exchange:
        weights[omega] = weights.get(omega, 0.)+k
    for omega, k in weights.items():
        yield omega, float(omega == 0.), k


def _contract(mol, name, shells, terms):
    """Directly contract the first atom's shell quartets against many densities."""
    scripts, dms = zip(*terms)
    values = jk.get_jk(mol, dms, ['ijkl,'+s for s in scripts], intor=name,
                       comp=3 if name == 'int2e_ip1' else 9, hermi=0,
                       aosym='s1' if name == 'int2e_ip1ip2' else 's2kl',
                       shls_slice=shells+(0, mol.nbas)*3)
    return iter(values)


def _eri_first(mol, channels):
    """Place the derivative on all four indices using the density parity."""
    for atom, (s, t, lo, hi) in enumerate(mol.aoslice_by_atom()):
        i = slice(lo, hi)
        rows = slice(3*atom, 3*atom+3)
        terms = []
        for dm, _, j, k, _ in channels:
            if j:
                terms.extend((('lk->ij', dm), ('ji->kl', dm[:, i])))
            if k:
                terms.extend((('jk->il', dm), ('li->kj', dm[i].T)))
        values = _contract(mol, 'int2e_ip1', (s, t), terms)
        for _, target, j, k, parity in channels:
            # int2e_ip1 differentiates the electron coordinate.
            if j:
                a, b = next(values), next(values)
                b[:, i] += a
                target[rows] -= j*(b+b.transpose(0, 2, 1))
            if k:
                a, b = next(values), next(values).transpose(0, 2, 1)
                b[:, i] += a
                target[rows] -= k*(b+parity*b.transpose(0, 2, 1))


def _derivatives(mol, core, d, r, p, exchange, singlet, contract):
    """One pass per operator with the correct Coulomb and exchange weights.

    For UHF, use charge and spin differences. The SCF exchange
    coefficient in each channel is -K/2. The two transition channels
    have the same normalizations as restricted singlets and triplets.
    """
    from ._population import array_module
    xp = array_module(core)
    results = []
    if d.ndim == 3:
        channels = [(d[0]+s*d[1], r[0]+s*r[1], (p[0]+s*p[1])/np.sqrt(2.), s == 1)
                    for s in (1, -1)]
    else:
        channels = [(d, r, p, singlet)]
    for i in range(len(channels)):
        results.append((xp.zeros_like(core) if i else core, xp.zeros_like(core), xp.zeros_like(core)))
    for omega, j, k in _operators(exchange):
        terms = []
        for i, ((di, ri, pi, charge), (f, z, t)) in enumerate(zip(channels, results)):
            hartree = 0. if i else j
            even, odd = .5*(pi+pi.T), .5*(pi-pi.T)
            terms.extend(((di, f, hartree, -.5*k, 1), (ri, z, hartree, -.5*k, 1),
                          (even, t, 2*charge*hartree, -k, 1), (odd, t, 0., -k, -1)))
        with mol.with_range_coulomb(omega):
            contract(mol, terms)
    if len(results) == 1:
        return results[0]
    return tuple(xp.stack((a+b, a-b))/factor
                 for a, b, factor in zip(*results, (1., 1., np.sqrt(2.))))


def first(mf, ground, diff, p, exchange, singlet):
    """Explicit first derivatives at fixed densities, in atom-major order."""
    mol = mf.mol
    core = mf.nuc_grad_method().hcore_generator(mol)
    ds = -mol.intor('int1e_ipovlp', comp=3)
    shape = (3*mol.natm, mol.nao, mol.nao)
    overlap, fock = np.zeros(shape), np.zeros(shape)
    for atom, (lo, hi) in enumerate(mol.aoslice_by_atom()[:, 2:]):
        rows = slice(3*atom, 3*atom+3)
        fock[rows] = core(atom)
        overlap[rows, lo:hi] = ds[:, lo:hi]
    overlap += overlap.transpose(0, 2, 1).copy()
    return (overlap, *_derivatives(mol, fock, ground, diff, p, exchange, singlet, _eri_first))


def _products(d, r, p, j, k, singlet):
    """Factors of the eightfold-symmetrized stationary ERI multiplier.

    Each (A, B, u, v) adds u A_ij B_kl + v (A_ik B_jl + A_il B_jk).
    The transition contributes both its symmetric and skew parts to K.
    """
    if d.ndim == 3:
        terms = _products(d[0]+d[1], r[0]+r[1], (p[0]+p[1])/np.sqrt(2.), j, k, True)
        if k:
            terms += _products(d[0]-d[1], r[0]-r[1], (p[0]-p[1])/np.sqrt(2.), 0., k, False)
        return terms
    z, even, odd = .5*d+r, .5*(p+p.T), .5*(p-p.T)
    return ((z, d, .5*j, -.125*k), (d, z, .5*j, -.125*k),
            (even, even, 2*singlet*j, -.5*k), (odd, odd, 0., -.5*k))


def _second_block(mol, name, shells, i, products):
    """Reduce the remaining density pair, keeping the second derivative center."""
    cross = name == 'int2e_ip1ip2'
    terms = []
    for a, b, u, v in products:
        if u:
            terms.append(('ji->kl', a[:, i]) if cross else ('lk->ij', b))
        if v:
            terms.append(('li->kj', a[i].T))
            if cross:
                terms.append(('lj->ki', b.T))
    values = _contract(mol, name, shells, terms)
    out = np.zeros((mol.nao, 9))
    for a, b, u, v in products:
        if u:
            if cross:
                out += u*np.einsum('xkl,kl->kx', next(values), b)
            else:
                out += u*np.einsum('xij,ij->jx', next(values), a[i])
        if v:
            # Derivatives on a single pair preserve k <-> l symmetry.
            if cross:
                out += v*np.einsum('xkj,jk->kx', next(values), b)
                out += v*np.einsum('xki,ik->kx', next(values), a[i])
            else:
                out += 2*v*np.einsum('xkj,jk->jx', next(values), b)
    return out.reshape(-1, 3, 3)


def _eri_second(mol, products, centers):
    """Sum the two distinct mixed-center derivative families once each."""
    h = np.zeros((mol.natm, mol.natm, 3, 3))
    for a, (s, t, i, j) in enumerate(mol.aoslice_by_atom()):
        args = (s, t), slice(i, j), products
        same = _second_block(mol, 'int2e_ipvip1', *args)
        cross = _second_block(mol, 'int2e_ip1ip2', *args)
        # (d_i+d_j+d_k+d_l) (ij|kl) = 0 for both Coulomb operators.
        # Eliminate d_i^2 at the integral level: each d_i d_j contributes
        # at (A_i,A_j) and with opposite sign at (A_i,A_i).
        keep = centers != a
        other = 4*same[keep]+8*cross[keep]
        np.add.at(h[a], centers[keep], other)
        h[a, a] -= other.sum(axis=0)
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
    total = d+r if d.ndim == 2 else (d+r).sum(axis=0)
    for omega, coulomb, k in _operators(exchange):
        products = _products(d, r, p, coulomb, k, singlet)
        with mol.with_range_coulomb(omega):
            h += _eri_second(mol, products, centers)
    for a, i in enumerate(rows):
        h[a, a] -= 2*np.einsum('xyij,ij->xy', aa[:, :, i], w[i])
        for b, j in enumerate(rows):
            h[a, b] += np.einsum('xyij,ij->xy', core(a, b), total)
            h[a, b] -= 2*np.einsum('xyij,ij->xy', ab[:, :, i, j], w[i, j])
    return h.transpose(0, 2, 1, 3).reshape(3*mol.natm, -1)
