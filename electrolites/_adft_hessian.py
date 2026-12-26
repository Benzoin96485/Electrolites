"""Analytical molecular Hessian for the stationary ADFT auxiliary problem.

All coordinate indices run over atom, x/y/z in that order. Mixed-center
integrals supply the pure-center terms by translational invariance. The
SCF response remains in the full real, spin-conserving orbital space.
"""
import numpy as np
from pyscf import gto, lib
from pyscf.hessian import rhf as rhf_hess
from scipy import linalg

from ._adft import CX
from ._adft_response import _channels, _matrices
from .isc.somf_gpu import cart_mol, deriv_basis, projection_residual


def _owner(mol):
    """Rows map an AO axis to atomic centers."""
    spans = mol.aoslice_by_atom()[:, 2:]
    return np.repeat(np.eye(mol.natm), spans[:, 1]-spans[:, 0], axis=1)


def _first_pair(mol, intor):
    ip = -mol.intor(intor)
    d = np.einsum('Ai,xij->Axij', _owner(mol), ip).reshape(-1, mol.nao, mol.nao)
    return d + d.transpose(0, 2, 1)


def _first_three(first, last, intor):
    n, m = first.nao, last.nao
    block = (0, first.nbas, 0, first.nbas, first.nbas, first.nbas+last.nbas)
    ip = -(first+last).intor(intor, shls_slice=block)
    # d_k = -d_i-d_j for either Coulomb or three-center overlap.
    shift = _owner(first)[:, :, None] - _owner(last)[:, None, :]
    d = np.einsum('Aik,xijk->Axijk', shift, ip).reshape(-1, n, n, m)
    return d + d.transpose(0, 2, 1, 3)


def _complete(mixed):
    """Assemble a two- or three-center scalar derivative from distinct pairs."""
    a = mixed.transpose(2, 0, 3, 1)
    h = a + a.transpose(2, 3, 0, 1)
    i = np.arange(len(h))
    h[i, :, i, :] = 0.
    h[i, :, i, :] = -h.sum(axis=2)
    return h.reshape(3*len(h), -1)


def _second_pair(mol, intor, weight):
    ip = mol.intor(intor).reshape(3, 3, mol.nao, mol.nao)
    left = _owner(mol)
    return _complete(left @ (ip * weight) @ left.T)


def _second_coulomb(mol, aux, total, rho):
    block = (0, mol.nbas, 0, mol.nbas, mol.nbas, mol.nbas+aux.nbas)
    both = mol+aux
    owner = _owner(mol)
    ij = both.intor('int3c2e_ipvip1', shls_slice=block)
    pair = np.einsum('xijk,ij,k->xij', ij, total, rho)
    del ij
    ik = both.intor('int3c2e_ip1ip2', shls_slice=block)
    cross = np.einsum('xijk,ij,k->xik', ik, total, rho)
    mixed = owner @ (pair @ owner.T + 2 * cross @ _owner(aux).T)
    return _complete(mixed.reshape(3, 3, mol.natm, mol.natm))


class _DerivativeBasis:
    """Exact Cartesian expansion of the electronic derivatives of each AO."""

    def __init__(self, mol):
        self.cart = cart_mol(mol)
        self.c = mol.cart2sph_coeff()
        self.deriv, self.t = deriv_basis(mol)
        self.residual = projection_residual(mol, self.deriv, self.t)
        if not self.residual < 1.e-10:
            raise ValueError('ADFT: inaccurate Gaussian derivative expansion')


def _overlap_ip(i, j, k):
    # The first derivative acts on center i. Represent either j or k
    # in the derivative basis to obtain a mixed partial. Two minus signs
    # cancel upon changing from electronic to nuclear derivatives.
    a, b = i.nbas, i.nbas+j.nbas
    return (i+j+k).intor('int3c1e_ip1', shls_slice=(0, a, a, b, b, b+k.nbas))


def _second_overlap(first, last, terms):
    """Mixed terms for sum_ijk W_ij a_k <i j k>, W symmetric.

    Transform the contracted weights, keeping only one index derivative
    on the integral tensor. The other derivative uses the l±1 basis.
    """
    i = first.cart
    owner = _owner(i)
    ip = _overlap_ip(i, first.deriv, last.cart)
    pair = sum(np.einsum('xijk,yij,k->xyij', ip, first.c @ w @ first.t, last.c @ a)
               for w, a in terms)
    del ip
    ip = _overlap_ip(i, i, last.deriv)
    cross = sum(np.einsum('xijk,ij,yk->xyik', ip, first.c @ w @ first.c.T, a @ last.t)
                for w, a in terms)
    return _complete(owner @ (pair @ _owner(first.deriv).T + 2*cross @ _owner(last.deriv).T))


def _coulomb(fit, total):
    """RI-J Fock derivative at fixed AO density and Coulomb energy Hessian."""
    mol, aux = fit.mol, fit.jmol
    rho = fit.jfit.fit(fit.j3 @ total.ravel())[1]
    b1 = _first_three(mol, aux, 'int3c2e_ip1')
    metric = _first_pair(aux, 'int2c2e_ip1')
    rhs = np.einsum('xijp,ij->xp', b1, total) - metric @ rho
    drho = fit.jfit.fit(rhs)[1]
    v1 = b1 @ rho + (drho @ fit.j3).reshape(-1, mol.nao, mol.nao)
    del b1
    h = rhs @ drho.T
    h += _second_coulomb(mol, aux, total, rho)
    h -= .5 * _second_pair(aux, 'int2c2e_ip1ip2', np.outer(rho, rho))
    return v1, h


def _exchange(fit, densities, fits):
    """First derivative of Vx and second derivative of Ex at fixed densities."""
    mol, ma, mb = fit.mol, fit.amol, fit.bmol
    o1 = _first_three(mol, ma, 'int3c1e_ip1')
    t1 = _first_three(ma, mb, 'int3c1e_ip1')
    s1 = _first_pair(mb, 'int1e_ipovlp')
    hs = np.zeros((len(o1), len(o1)))
    bb = np.zeros((mb.nao, mb.nao))
    v1, ao_terms, a_terms = [], [], []
    for p, f in zip(densities, fits):
        a, b = f.a, f.b
        q = np.einsum('xijp,ij->xp', o1, p*fit.scale)
        q -= np.einsum('xijp,j,p->xi', t1, a, b)
        r = np.einsum('xijp,i,j->xp', t1, a, a) - s1 @ b
        # f._h uses a whitened B axis. Here q and r use the original basis.
        h = f._h @ fit.low.T
        da = f.response(q - linalg.cho_solve((fit.low, True), r.T).T @ h.T)
        db = linalg.cho_solve((fit.low, True), (r + 2*da @ h).T).T
        hs += q @ da.T - .5 * r @ db.T
        v1.append(CX * ((o1 @ a)*fit.scale) + fit.vx(da))
        ao_terms.append((p*fit.scale, a))
        a_terms.append((np.outer(a, a), b))
        bb += np.outer(b, b)
    del o1, t1
    basis = [_DerivativeBasis(m) for m in (mol, ma, mb)]
    hs += _second_overlap(basis[0], basis[1], ao_terms)
    hs -= .5 * _second_overlap(basis[1], basis[2], a_terms)
    hs += .25 * _second_pair(mb, 'int1e_ipovlpip', bb)
    return np.asarray(v1), CX * hs, max(m.residual for m in basis)


def _transpose(a):
    return a.swapaxes(-2, -1)


def _relax(mf, td, p, fock, s1, f1, curvature_tol):
    """AO spin-density and energy-weighted density response for all coordinates."""
    c, energy, occ, _ = _channels(td)
    response = mf.gen_response()

    def kernel(d):
        return response(2*d[0])[None] if mf._fac == 2 else response(d)

    # The oo part is fixed by orthonormality. Solve for the vo part in
    # the same full charge channel used for excited-state orbital response.
    d = -p[:, None] @ s1 @ p[:, None]
    initial = f1 + kernel(d)
    spaces, rhs = [], []
    for v, cs, es, o in zip(initial, c, energy, occ):
        co, cv = cs[:, o], cs[:, ~o]
        gap = es[~o] - es[o, None]
        if gap.size and np.min(gap) <= 0:
            raise ValueError('ADFT: nonpositive occupied-virtual gap')
        ov = (co.T @ s1 @ cv) * es[o, None] - co.T @ v @ cv
        spaces.append((co, cv, es[o], gap))
        rhs.append(ov.reshape(len(s1), -1))
    b = np.concatenate(rhs, axis=1)
    lowest = np.inf
    if b.shape[1]:
        a, k = _matrices(td)
        h = a+k
        lowest = float(np.linalg.eigvalsh(h)[0])
        if lowest <= curvature_tol:
            raise ValueError('ADFT: singular or unstable orbital response')
        amplitudes = np.linalg.solve(h, b.T).T
        start = 0
        for block, (co, cv, _, gap) in zip(d, spaces):
            end = start + gap.size
            u = amplitudes[:, start:end].reshape(len(s1), *gap.shape)
            half = co @ u @ cv.T
            block += half + _transpose(half)
            start = end

    # Verify CPHF with a separate AO kernel application. Project the
    # occupied-virtual rotation as co^T S dP S cv in the AO metric.
    v1 = f1 + kernel(d)
    s = mf.get_ovlp()
    residual = 0.
    for dp, v, (co, cv, eo, gap) in zip(d, v1, spaces):
        u = (co.T @ s) @ dp @ (s @ cv)
        r = gap*u + co.T @ v @ cv - (co.T @ s1 @ cv)*eo[:, None]
        if not np.isfinite(r).all():
            raise RuntimeError('ADFT Hessian: nonfinite orbital response')
        residual = max(residual, float(abs(r).max(initial=0.)))
    # W = P F P for each spin, including off-diagonal occupied response.
    half = d @ (fock @ p)[:, None]
    dw = half + _transpose(half) + p[:, None] @ v1 @ p[:, None]
    return d, dw, lowest, residual


def _dipole(mol, total, dtotal):
    """Fixed-origin derivative of nuclear plus electronic dipole in atomic units."""
    r = mol.intor('int1e_r', comp=3)
    ip = mol.intor('int1e_irp', comp=9).reshape(3, 3, mol.nao, mol.nao)
    mu = mol.atom_charges()[:, None, None] * np.eye(3)
    mu += 2 * np.einsum('xqij,ij,Aj->Aqx', ip, total, _owner(mol))
    return mu - np.einsum('xij,qij->qx', r, dtotal).reshape(mol.natm, 3, 3)


def _memory(mf, td):
    """Conservative major-array estimate in MB for the dense CPU implementation."""
    fit = mf.fit
    mol, ma, mb = mf.mol, fit.amol, fit.bmol
    n, j, a, b = mol.nao, fit.jmol.nao, ma.nao, mb.nao
    m = 3*mol.natm
    _, _, occ, _ = _channels(td)
    pairs = sum(int(o.sum()) * int((~o).sum()) for o in occ)
    fixed = 3*(n*n*(a+j)+a*a*b) + 28*m*n*n
    first = 3*m*max(n*n*j+j*j, n*n*a+a*a*b+b*b)

    def counts(basis):
        cart, derivative = 0, 0
        for shell in basis._bas:
            ang, k = map(int, shell[[gto.ANG_OF, gto.NCTR_OF]])
            cart += (ang+1)*(ang+2)*k//2
            derivative += ((ang+2)*(ang+3)+ang*(ang+1))*k//2
        return cart, derivative

    nc, nd = counts(mol)
    ac, ad = counts(ma)
    bc, bd = counts(mb)
    second = 4*max(nc*nd*ac, nc*nc*ad, ac*ad*bc, ac*ac*bd, 3*n*n*j)
    return 8.e-6 * (fixed + max(first, second, 12*pairs*pairs))


class AnalyticHessian(lib.StreamObject):
    """AO analytical energy Hessian in Eh/bohr² and dipole derivatives in e."""

    _keys = {'base', 'de', 'dipole_derivatives', 'curvature_tol', 'residual_tol',
             'max_asymmetry', 'max_translation', 'min_curvature', 'response_residual',
             'projection_residual', 'scf_residual', 'estimated_memory_mb'}

    def __init__(self, mf):
        self.base = mf
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.curvature_tol = self.residual_tol = 1.e-7
        self.de = self.dipole_derivatives = None
        self.max_asymmetry = self.max_translation = self.min_curvature = None
        self.response_residual = self.projection_residual = self.scf_residual = None
        self.estimated_memory_mb = None

    def kernel(self):
        self.de = self.dipole_derivatives = None
        mf = self.base
        mol, fac = mf.mol, mf._fac
        if not mf.converged:
            raise ValueError('ADFT: converge the SCF before computing a Hessian')
        if 'get_hcore' in vars(mf) or getattr(mf, 'with_solvent', None) is not None:
            raise NotImplementedError('ADFT Hessian: modified core Hamiltonian or solvent')
        if not (0 < self.curvature_tol < np.inf and 0 < self.residual_tol < np.inf):
            raise ValueError('ADFT Hessian: invalid response tolerances')

        td = mf.TDDFT()
        self.estimated_memory_mb = _memory(mf, td)
        if self.estimated_memory_mb > mf.max_memory:
            raise MemoryError(f'ADFT: analytical Hessian needs about '
                              f'{self.estimated_memory_mb:.0f} MB, exceeding max_memory')
        c, e, _, _ = _channels(td)
        p = mf._spins(mf.make_rdm1())
        fock = np.asarray(mf.get_fock()).reshape(p.shape)
        self.scf_residual = float(abs(_transpose(c) @ fock @ c
                                      - np.array([np.diag(v) for v in e])).max())
        if not self.scf_residual <= self.residual_tol:
            raise ValueError('ADFT Hessian: canonical SCF residual exceeds tolerance')
        total = fac * p.sum(axis=0)
        weighted = fac * (p @ fock @ p).sum(axis=0)
        s1 = _first_pair(mol, 'int1e_ipovlp')
        core = mf.Gradients().hcore_generator(mol)
        h1 = np.concatenate([core(i) for i in range(mol.natm)])
        j1, j2 = _coulomb(mf.fit, total)
        x1, x2, self.projection_residual = _exchange(mf.fit, p, mf._solve(p))
        f1 = h1 + j1 + x1
        d, dw, self.min_curvature, self.response_residual = _relax(
            mf, td, p, fock, s1, f1, self.curvature_tol)
        if not self.response_residual <= self.residual_tol:
            raise RuntimeError('ADFT Hessian: orbital response residual exceeds tolerance')

        core2 = rhf_hess.Hessian(mf).hcore_generator(mol)
        h = rhf_hess.hess_nuc(mol)
        for i, k in np.ndindex(mol.natm, mol.natm):
            h[i, k] += np.einsum('xyij,ij->xy', core2(i, k), total)
        h = h.transpose(0, 2, 1, 3).reshape(len(s1), -1)
        h += j2 + fac*x2 - _second_pair(mol, 'int1e_ipovlpip', weighted)
        h += fac * np.einsum('sxij,syij->xy', f1, d)
        h -= fac * np.einsum('xij,syij->xy', s1, dw)
        self.max_asymmetry = float(abs(h-h.T).max())
        self.max_translation = float(abs(h.reshape(mol.natm, 3, -1).sum(axis=0)).max())
        if not max(self.max_asymmetry, self.max_translation) <= self.residual_tol:
            raise RuntimeError('ADFT Hessian: symmetry or translation residual exceeds tolerance')
        derivative = _dipole(mol, total, fac*d.sum(axis=0))
        charge_error = derivative.sum(axis=0) - mol.charge * np.eye(3)
        if not abs(charge_error).max() <= self.residual_tol:
            raise RuntimeError('ADFT Hessian: dipole translation residual exceeds tolerance')
        self.dipole_derivatives = derivative
        h = .5*(h+h.T)
        self.de = h.reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
        return self.de
