"""Spin-conserving DF-UCCSD EOM-EE absorption, with or without CVS.

Both transition directions use the unrelaxed CCSD ground state. See
docs/M3_UEOM_PROPERTIES.md for the density convention and validation.
"""
import numpy as np


def _densities(t1, t2, l1, l2, r1, r2, x1, x2, r0, gamma, einsum):
    """Return <0|q+ p|k> and <k|q+ p|0> in active spin blocks [p,q].

    gamma is the unsymmetrized CCSD density without the reference.
    The T-directional derivative accounts for the commutator with R.
    The other ordering contains r0 Lambda and the singles part of
    Lambda_2 R_1. The reference cancels by ground-state orthogonality.
    """
    g = _right_density(t1, t2, l1, l2, r1, r2, r0, gamma, einsum)
    h = gamma(t1, t2, x1, x2)
    for b, t in zip(h, t1):
        b[len(t):, :len(t)] -= t.T
    return g, h


def _right_density(t1, t2, l1, l2, r1, r2, r0, gamma, einsum, *, excited=False):
    """Ordered density for an orthogonal excited ket and a general bra.

    In the excited case L replaces Lambda and the reference bra has zero
    weight. Hence the commutator term from the bare reference is absent.
    """
    za = einsum('ijab,jb->ia', l2[0], r1[0]) + einsum('ijab,jb->ia', l2[1], r1[1])
    zb = einsum('ijab,jb->ia', l2[2], r1[1]) + einsum('ijab,ia->jb', l2[1], r1[0])
    z1 = (za + r0*l1[0], zb + r0*l1[1])
    g = gamma(t1, t2, z1, tuple(r0*a for a in l2))
    # gamma(T,0) has only one nonzero block, T1 transposed.
    for a, t in zip(g, t1):
        a[len(t):, :len(t)] -= t.T

    # The raw density is at most quadratic in T. Polarization at +/-R
    # gives the exact coefficient of R without a small difference step.
    for sign in (1, -1):
        u1 = tuple(t + sign*r for t, r in zip(t1, r1))
        u2 = tuple(t + sign*r for t, r in zip(t2, r2))
        for a, d in zip(g, gamma(u1, u2, l1, l2)):
            a += (.5 * sign) * d
        del u1, u2
    if excited:
        for a, r in zip(g, r1):
            a[len(r):, :len(r)] -= r.T
    return g


def _dipoles(cc):
    import cupy as cp
    mol = cc.mol
    charges = mol.atom_charges()
    with mol.with_common_orig(charges @ mol.atom_coords() / charges.sum()):
        ao = cp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    mo = [cp.asarray(c[:, mask]) for c, mask in zip(cc.mo_coeff, cc.get_frozen_mask())]
    return tuple(c.T @ ao @ c for c in mo)


def _properties(cc, energies, right, left, with_density):
    import cupy as cp
    from electrolites import dfuccsd_grad, dfueom
    from electrolites.dfuccsd import _ein

    if (getattr(cc, '_lambda_kind', None) != 'ccsd' or not cc.converged_lambda
            or cc.l1 is None or cc.l2 is None):
        cc.solve_lambda()
    if not cc.converged_lambda:
        raise RuntimeError('ground-state UCCSD Lambda did not converge')
    t1, t2, l1, l2 = (tuple(cp.asarray(v) for v in a) for a in
                      (cc.t1, cc.t2, cc.l1, cc.l2))
    lam = dfueom.amplitudes_to_vector(l1, l2)
    dip = _dipoles(cc)

    def gamma(*args):
        return dfuccsd_grad.gamma1(*args, symmetrize=False)

    def contract(d):
        return cp.asnumpy(sum(cp.einsum('xpq,qp->x', m, a) for m, a in zip(dip, d)))

    r0, mu_0k, mu_k0 = [], [], []
    dm_0k, dm_k0 = [], []
    for rv, lv in zip(right, left):
        v = cp.asarray(rv)
        r1, r2 = dfueom.vector_to_amplitudes(v, cc.nmo, cc.nocc)
        x1, x2 = dfueom.vector_to_amplitudes(cp.asarray(lv), cc.nmo, cc.nocc)
        r0.append(-float(lam @ v))
        g, h = _densities(t1, t2, l1, l2, r1, r2, x1, x2, r0[-1], gamma, _ein)
        mu_0k.append(contract(g))
        mu_k0.append(contract(h))
        if with_density:
            dm_0k.append(tuple(map(cp.asnumpy, g)))
            dm_k0.append(tuple(map(cp.asnumpy, h)))
    f = (2./3) * energies * np.einsum('kx,kx->k', mu_0k, mu_k0)
    out = dict(e=energies, right=right, left=left, f=f, r0=np.asarray(r0),
               mu_0k=np.asarray(mu_0k), mu_k0=np.asarray(mu_k0))
    if with_density:
        out['dm_0k'] = tuple(map(np.stack, zip(*dm_0k)))
        out['dm_k0'] = tuple(map(np.stack, zip(*dm_k0)))
    return out


def _eigenpairs(cc, nroots, core, koopmans, guess, conv_tol):
    from electrolites import cvs, dfueom
    from electrolites.ueom_dyson import _pair

    dfueom._check_nroots(nroots)
    if isinstance(nroots, bool) or not np.isfinite(conv_tol) or conv_tol <= 0:
        raise ValueError('positive nroots and finite positive conv_tol required')
    if not cc.converged:
        raise RuntimeError('converge DFUCCSD before computing EE properties')
    eom = cc.EOMEESpinKeep()
    eom.conv_tol = conv_tol
    eom.conv_tol_residual = 1e-9
    p = None if core is None else cvs.space(cc, core, 'EE')
    if nroots > (eom.vector_size() if p is None else p.size):
        raise ValueError('more roots requested than the EE dimension')
    imds = eom.make_imds()
    diag = eom.get_diag(imds)

    def solve(left, guesses, h=None):
        target = koopmans and not left
        result = None
        if p is not None:
            result = cvs._run(eom, p, nroots, left, target, guesses, imds=h, diag=diag)
            e, v, conv = result.energies, result.vectors, result.converged
        else:
            e, v = eom.kernel(nroots, guess=guesses, koopmans=target,
                              left=left, imds=h, diag=diag)
            conv = eom.converged
        if not np.all(conv):
            side = 'left' if left else 'right'
            raise RuntimeError(f'{side} EOM-EE roots did not converge')
        return np.atleast_1d(e), np.atleast_2d(v), result

    er, right, roots = solve(False, guess, imds)
    del imds
    el, left, _ = solve(True, right)
    diag = eom = None
    left = _pair(er, right, el, left)
    return er, right, left, roots


def _solve(cc, nroots, core, koopmans, guess, conv_tol, with_density):
    er, right, left, roots = _eigenpairs(cc, nroots, core, koopmans, guess, conv_tol)
    return _properties(cc, er, right, left, with_density), roots


def kernel(cc, nroots=1, *, core=None, koopmans=False, guess=None,
           conv_tol=1e-11, with_density=False):
    """Solve for both sets of EE roots and return a property dictionary."""
    from electrolites.eom_gpu import _on_pool
    return _on_pool(_solve)(cc, nroots, core, koopmans, guess, conv_tol, with_density)[0]
