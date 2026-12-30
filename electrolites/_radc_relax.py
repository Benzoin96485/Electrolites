"""Orbital response and integral derivatives for the restricted ADC Lagrangian."""
from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from . import _charged_host, _cvs_orbitals, cc_family_grad
from ._population import host
from ._radc_response import densities


def _gpu_fit(adc, mf, active, gradient):
    """Derivative of (pq|P) J^-1_PQ (Q|rs), including the metric term."""
    import cupy as cp
    from . import dfmp2_grad

    aux = adc.with_df.auxmol
    ri = dfmp2_grad._RI(mf.mol, aux)
    if ri.low.shape[1] != aux.nao:
        raise NotImplementedError('ADC derivatives require a full-rank Coulomb fit')
    c = cp.asarray(mf.mo_coeff)
    ca = c[:, active]
    raw = ri.raw(c, ca)
    fit = ri.fit(raw[active])[1]
    bar = cc_family_grad._FittedBar([fit], True)

    def contract():
        g = bar.finish()[0]
        x = cp.zeros((c.shape[1],)*2)
        x[:, active] = 2*cp.einsum('rqP,pqP->rp', raw, g)
        energy = .25*float(cp.trace(x))
        de = None
        if gradient:
            n = aux.nao
            metric = fit.reshape(-1, n).T @ g.reshape(-1, n)
            de = dfmp2_grad.nonsep_grad(mf.mol, aux, ca, ca, .5*g.transpose(2, 0, 1),
                                        .5*metric)
        return x, de, energy
    return bar, contract


def _two_body(adc, mf, active, gradient, xp):
    """Reuse the packed exact AO or fitted three-index gradient contractor."""
    if xp is not np and adc.with_df is not None:
        bar, contract = _gpu_fit(adc, mf, active, gradient)
        convert = xp.asarray
    else:
        # The shared host contractor expects the frozen columns first.
        # This permutation includes frozen virtuals and arbitrary core lists.
        frozen = np.flatnonzero(~adc.get_frozen_mask())
        order = np.concatenate((frozen, active))
        ref = SimpleNamespace(mol=adc.mol, frozen=len(frozen),
                              c=[adc._scf.mo_coeff[:, order]])
        bar, finish = _charged_host._derivative(adc, False, ref, (len(active),), gradient)
        convert = host

        def contract():
            xs, de, energy = finish()
            inv = np.argsort(order)
            # The host contractor returns a single spin of the orbital derivative.
            return xp.asarray(2*xs[0][np.ix_(inv, inv)]), de, energy

    ranges = {'o': slice(0, adc._nocc), 'v': slice(adc._nocc, len(active))}

    def add(key, value, start=0):
        _, q, r, s = (ranges[k] for k in key)
        # All ADC blocks start with an occupied orbital. The ovvv
        # derivative is emitted in slabs to limit temporary storage.
        p = slice(start, start+len(value))
        bar.add(0, p, q, 0, r, s, convert(value))
    return add, contract


def _rhf_response(mf, c, n, xp):
    if xp is not np:
        from .dfmp2_grad import _rhf_response as response
        return response(mf, c, c[:, :n], c[:, n:])

    def gop(d):
        return c.T @ mf.get_veff(dm=c @ d @ c.T) @ c

    def vop(x):
        a = c[:, n:] @ x @ c[:, :n].T
        return c[:, n:].T @ mf.get_veff(dm=a+a.T) @ c[:, :n]

    return gop, vop


def _solve(gap, vop, rhs, tol, xp):
    """Symmetric RHF Z equation, checked against the unpreconditioned residual."""
    def apply(x):
        return gap*x + 2*vop(x)

    norm = float(xp.linalg.norm(rhs))
    if norm <= tol:
        return xp.zeros_like(rhs), norm
    if xp is np:
        shape = (gap.size, gap.size)
        op = LinearOperator(shape, matvec=lambda x: apply(x.reshape(gap.shape)).ravel(),
                            dtype=float)
        pre = LinearOperator(shape, matvec=lambda x: x/gap.ravel(), dtype=float)
        z, info = cg(op, rhs.ravel(), M=pre, rtol=tol/max(1., norm), atol=0., maxiter=120)
        if info:
            raise RuntimeError('RHF Z-vector did not converge')
        z = z.reshape(gap.shape)
    else:
        from .dfmp2_grad import _pcg
        z, _ = _pcg(apply, rhs, 1/gap, tol=tol/max(1., norm), max_cycle=120)
    residual = float(xp.linalg.norm(apply(z)-rhs))
    if not residual <= tol:
        raise RuntimeError(f'RHF Z-vector residual {residual:.3g} exceeds {tol:.3g}')
    return z, residual


def _orbital(mf, active, core, oo, vv, x, tol, xp):
    """Spin-summed relaxed density and energy-weighted density beyond RHF."""
    c, e = xp.asarray(mf.mo_coeff), xp.asarray(mf.mo_energy)
    n, o = mf.mol.nelectron//2, len(oo)
    d = xp.zeros_like(x)
    occ, vir = active[:o], active[o:]
    d[np.ix_(occ, occ)], d[np.ix_(vir, vir)] = oo, vv
    # Stationarity for rotations that change a selected orbital space.
    # Within each invariant block use d from the amplitude Lagrangian
    # directly, including in a degenerate occupied or virtual manifold.
    for space, fixed in ((occ, np.setdiff1d(np.arange(n), occ)),
                         (vir, np.setdiff1d(np.arange(n, len(e)), vir)),
                         (np.setdiff1d(occ, core), core)):
        if len(fixed) and len(space):
            if float(abs(e[fixed, None]-e[space]).min()) < 1.e-7:
                raise ValueError('frozen or CVS projector splits nearly degenerate orbitals')
            _cvs_orbitals.relax(d, x, e, (fixed, space))

    gop, vop = _rhf_response(mf, c, n, xp)
    rhs = -.5*(x[n:, :n]-x[:n, n:].T)-2*gop(d)[n:, :n]
    z, residual = _solve(e[n:, None]-e[:n], vop, rhs, tol, xp)
    d[n:, :n], d[:n, n:] = z, z.T
    total = x + 2*e[:, None]*d
    total[:, :n] += 4*gop(d)[:, :n]
    w = .25*(total+total.T)
    skew = float(abs(total-total.T).max())
    return d, c @ w @ c.T, residual, skew


def _separable(mf, dm, d, w, xp):
    """RHF gradient plus linearized one-electron, overlap and J/K terms."""
    if xp is np:
        return cc_family_grad._separable_gradient(
            mf, mf, mf.make_rdm1()[None], dm[None], w+mf.nuc_grad_method().make_rdm1e())
    from . import dfmp2_grad
    from pyscf.grad import rhf

    gs = mf.nuc_grad_method()
    g = host(gs.grad_elec()) + rhf.grad_nuc(mf.mol)
    g += host(gs._hcore_energy(dm, w))
    g += dfmp2_grad._jk_cross(mf, gs, mf.make_rdm1(), dm, 1., None, d)
    return g


def response(adc, mf, g, denominator, excluded, core, vectors, gradient, z_tol, xp,
             reference_t=None):
    """Return spin-summed AO response densities, gradient and diagnostics."""
    active = np.flatnonzero(adc.get_frozen_mask())
    add, contract = _two_body(adc, mf, active, gradient, xp)
    t = xp.asarray(adc._adc_es.t2[0])
    oo, vv = densities(t, g, denominator, excluded, adc.method_type, vectors, add, xp,
                       reference_t)
    x, de, ev = contract()
    del add, contract
    eps = xp.asarray(adc._adc_es.mo_energy)
    o = len(oo)
    energy = ev + float(eps[:o] @ oo.diagonal() + eps[o:] @ vv.diagonal())
    d, w, residual, skew = _orbital(mf, active, core, oo, vv, x, z_tol, xp)
    dm = mf.mo_coeff @ d @ mf.mo_coeff.T
    if gradient:
        de += _separable(mf, dm, d, w, xp)
    return host(mf.make_rdm1()+dm), de, energy, residual, skew
