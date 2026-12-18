"""Analytic total nuclear Hessians for isolated restricted TDA roots."""
from numbers import Integral, Real

import numpy as np

from . import _td_response, _tda_integrals, triplet_grad
from ._nuclear_response import _origin
from ._population import array_module

__all__ = ['analyze', 'kernel']


def _product(a, b):
    """Pairwise Frobenius contractions of nuclear derivatives."""
    return a.reshape(len(a), -1) @ b.reshape(len(b), -1).T


def _change(t, d):
    return t @ d+d @ t.transpose(0, 2, 1)


def _potential(mf, p, hybrid, singlet):
    if not hybrid:
        return 2*mf.get_j(mf.mol, p, hermi=0) if singlet else np.zeros_like(p)
    j, k = mf.get_jk(mf.mol, p, hermi=0)
    return 2.*singlet*j-hybrid*k


def _orbitals(mf, o, v, eo, ev, s1, f1):
    """Solve all CP-SCF right hand sides in a parallel occupied/virtual gauge."""
    response = mf.gen_response(singlet=None, hermi=1)
    o1 = -.5*o @ (o.T @ s1 @ o)
    vo = v.T @ s1 @ o
    f = f1 + response(2*(o1 @ o.T+o @ o1.transpose(0, 2, 1)))
    rhs = v.T @ f @ o-vo*eo
    n = vo.shape[1]*vo.shape[2]
    a = np.diag((ev[:, None]-eo).ravel())
    for start in range(0, n, 32):
        b = slice(start, min(start+32, n))
        i = np.arange(n)[b]
        z = v[:, i//len(eo)].T[:, :, None]*o[:, i % len(eo)].T[:, None, :]
        a[b] += (v.T @ response(2*(z+z.transpose(0, 2, 1))) @ o).reshape(len(i), n)
    u = np.linalg.solve(a.T, -rhs.reshape(-1, n).T).T.reshape(vo.shape)
    o1 += v @ u
    v1 = -.5*v @ (v.T @ s1 @ v)-o @ (vo+u).transpose(0, 2, 1)
    f1 += response(2*(o1 @ o.T+o @ o1.transpose(0, 2, 1)))
    error = np.max(abs(v.T @ f1 @ o+(ev[:, None]-eo)*u-vo*eo))
    return o1, v1, f1, float(error)


def _excitation(td, energy, x, rhs, min_gap, root_tol):
    """Reduced resolvent in the complete TDA space, including unsolved roots."""
    rhs = rhs.transpose(0, 2, 1).reshape(len(rhs), -1)
    x = x.T.ravel()
    a = td.gen_vind()[0](np.eye(x.size)).reshape(x.size, x.size)
    if not np.allclose(a, a.T, rtol=0., atol=1e-8):
        raise ValueError('a real symmetric TDA operator is required')
    e, u = np.linalg.eigh(.5*(a+a.T))
    k = np.argmax(abs(x @ u))
    keep = np.arange(len(e)) != k
    gap = float(np.min(abs(e[keep]-e[k]))) if keep.any() else np.inf
    if gap < max(min_gap, 1.e-9):
        raise ValueError('degenerate or insufficiently isolated TDA root')
    if abs(e[k]-energy) > root_tol or abs(x @ u[:, k]) < 1.-1e-7:
        raise ValueError('TDA root inconsistent with the complete response operator')
    # Differentiate the normalized eigenvector in its orthogonal complement.
    projected = rhs @ u[:, keep]
    dx = (projected/(e[k]-e[keep])) @ u[:, keep].T
    residual = dx @ a-e[k]*dx+rhs-np.outer(rhs @ u[:, k], u[:, k])
    return 2*rhs @ dx.T, gap, float(abs(residual).max())


def _stationary(mf, r, p, hybrid, singlet, t, explicit):
    """Second variation with fixed adjoint, metric multiplier and TDA vector."""
    d, z, w = r.ground, r.difference, r.weighted
    s1, h1, z1, p1 = explicit
    d1, r1, q1, w1 = [_change(t, m) for m in (d, z, p, w)]
    mixed = _product(d1+r1, h1)+_product(d1, z1)+2*_product(q1, p1)-_product(w1, s1)
    s = mf.get_ovlp()
    j, k = mf.get_jk(mf.mol, np.stack((d, z)))
    f, fz = j-.5*hybrid*k
    f += mf.get_hcore()
    tp = _potential(mf, p, hybrid, singlet)
    # Bilinear part of C D C^T when C varies linearly with each coordinate.
    for m, op in ((d, f+fz), (z, f), (p, 2*tp), (w, -s)):
        mixed += _product(t @ m, op @ t)
    j, k = mf.get_jk(mf.mol, d1)
    h = _product(d1, j-.5*hybrid*k)
    mixed += _product(r1, j-.5*hybrid*k)
    h += 2*_product(q1, _potential(mf, q1, hybrid, singlet))
    h += mixed+mixed.T
    h += _tda_integrals.second(mf, d, z, p, w, hybrid, singlet)
    return h


def analyze(td, state=1, *, min_gap=1.e-6, block_size=512, root_tol=1.e-7, max_memory=None):
    """Total energy, gradient and Cartesian Hessian for one excited state.

    The one-based root must be isolated in its spin block. min_gap and
    root_tol are in Hartree. max_memory (MB) bounds the estimated dense
    workspace, defaulting to the reference setting. See docs/M3_TDA_HESSIAN.md.
    """
    mf = td._scf
    if max_memory is None:
        max_memory = mf.max_memory
    if (not isinstance(block_size, Integral) or isinstance(block_size, bool) or block_size < 1
            or any(not isinstance(a, Real) or isinstance(a, bool) or not np.isfinite(a) or a <= 0
                   for a in (root_tol, min_gap, max_memory))):
        raise ValueError('use positive tolerances, memory limit and integer block size')
    if array_module(mf.mo_coeff) is not np:
        raise NotImplementedError('requires a CPU reference')
    _, occ, energy, plus, _, tda = _td_response._amplitudes(td, state)
    if not tda:
        raise NotImplementedError('requires a Tamm-Dancoff root')
    if getattr(td, 'wfnsym', None) is not None:
        raise NotImplementedError('use the full TDA space without a symmetry filter')
    mol = mf.mol
    n, m = mol.nao, 3*mol.natm
    if len(occ) != n:
        raise NotImplementedError('requires a complete orbital basis')
    kind, terms = _td_response._functional(mf)
    if kind not in (None, 'LDA', 'GGA') or any(omega for _, omega in terms):
        raise NotImplementedError('requires HF, LDA or GGA with at most global exact exchange')
    hybrid = terms[0][0] if terms else 0.
    work = 8.e-6*(14*n**4+32*m*n*n)
    if kind:
        work += 8.e-6*block_size*(24*m*n+3*m*m+9000)
    if work > max_memory:
        raise MemoryError(f'estimated dense TDA Hessian workspace {work:.1f} MB exceeds max_memory')
    if kind:
        from . import _tda_grid
        _tda_grid.check(mf)
    r = _td_response.solve(td, state, block_size=block_size, root_tol=root_tol, tol=1e-12)
    c, e = mf.mo_coeff, mf.mo_energy
    o, v = c[:, occ > 0], c[:, occ == 0]
    eo, ev = e[occ > 0], e[occ == 0]
    s = mf.get_ovlp()
    if not np.allclose(c.T @ s @ c, np.eye(n), rtol=0., atol=1e-8):
        raise ValueError('nonorthonormal reference orbitals')
    x, p = np.sqrt(2.)*plus, np.sqrt(2.)*r.plus
    with _origin(mol):
        explicit = _tda_integrals.first(mf, r.ground, r.difference, p, hybrid, td.singlet)
        s1, f1, _, p1 = explicit
        f1 = f1.copy()
        if kind:
            f1 += _tda_grid.first(mf, kind, r.ground, block_size)
        o1, v1, f1, cp = _orbitals(mf, o, v, eo, ev, s1, f1)
        t = (o1 @ o.T+v1 @ v.T) @ s
        trans = _potential(mf, p, hybrid, td.singlet)
        trans1 = p1+_potential(mf, _change(t, p), hybrid, td.singlet)
        h = _stationary(mf, r, p, hybrid, td.singlet, t, explicit)
        if kind:
            hxc, txc, txc1 = _tda_grid.second(mf, r, p, td.singlet, t, block_size)
            h += hxc
            trans += txc
            trans1 += txc1
        # Differentiate Fvv X - X Foo + V^T T(P) O at fixed X. Within
        # each orbital block only the metric changes the MO frame.
        foo = o.T @ f1 @ o - .5*(eo[:, None]+eo)*(o.T @ s1 @ o)
        fvv = v.T @ f1 @ v - .5*(ev[:, None]+ev)*(v.T @ s1 @ v)
        rhs = fvv @ x-x @ foo+v.T @ trans1 @ o+v.T @ trans @ o1+v1.transpose(0, 2, 1) @ trans @ o
        response, gap, cptd = _excitation(td, energy, x, rhs, min_gap, root_tol)
    h += response
    asymmetry = float(abs(h-h.T).max())
    if not np.isfinite(h).all() or not np.isfinite(cp+cptd) or max(cp, cptd, asymmetry) > 1e-7:
        raise RuntimeError(f'inconsistent TDA Hessian or response residual {asymmetry=} {cp=} {cptd=}')
    hessian = (.5*(h+h.T)).reshape(mol.natm, 3, mol.natm, 3).transpose(0, 2, 1, 3)
    gradient = triplet_grad._contract(td, r, block_size)[0]
    return dict(hessian=hessian, gradient=gradient, energy=mf.e_tot+energy, excitation=energy, backend='cpu',
                state=int(state), spin='singlet' if td.singlet else 'triplet', separation=gap,
                root_residual=r.root_residual, orbital_residual=r.orbital_residual,
                cpscf_residual=cp, cptda_residual=cptd, asymmetry=asymmetry, workspace_mb=work)


def kernel(td, state=1, **kwargs):
    """Return (atom, atom, xyz, xyz) total second derivatives in Hartree/bohr²."""
    return analyze(td, state, **kwargs)['hessian']
