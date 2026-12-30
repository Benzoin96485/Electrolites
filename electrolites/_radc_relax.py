"""Orbital response and integral derivatives for the restricted ADC Lagrangian."""
from types import SimpleNamespace

import numpy as np
from scipy.sparse.linalg import LinearOperator, cg

from . import _charged_host, _cvs_orbitals, cc_family_grad
from ._population import host
from ._radc_response import densities


def _gpu_fit(adc, mf, active, gradient, restricted):
    """Derivative of (pq|P) J^-1_PQ (Q|rs), including the metric term."""
    import cupy as cp
    from . import dfmp2_grad

    aux = adc.with_df.auxmol
    ri = dfmp2_grad._RI(mf.mol, aux)
    if ri.low.shape[1] != aux.nao:
        raise NotImplementedError('ADC derivatives require a full-rank Coulomb fit')
    c = [cp.asarray(mf.mo_coeff)] if restricted else [cp.asarray(x) for x in mf.mo_coeff]
    ca = [x[:, mask] for x, mask in zip(c, active)]
    raw = [ri.raw(x, y) for x, y in zip(c, ca)]
    fit = [ri.fit(x[mask])[1] for x, mask in zip(raw, active)]
    bar = cc_family_grad._FittedBar(fit, restricted)

    def contract():
        xs, de, energy = [], None, 0.
        for k, g in enumerate(bar.finish()):
            x = cp.zeros((c[k].shape[1],)*2)
            x[:, active[k]] = 2*cp.einsum('rqP,pqP->rp', raw[k], g)
            xs.append(x)
            energy += .25*float(cp.trace(x))
            if gradient:
                n = aux.nao
                metric = fit[k].reshape(-1, n).T @ g.reshape(-1, n)
                part = dfmp2_grad.nonsep_grad(mf.mol, aux, ca[k], ca[k],
                                              .5*g.transpose(2, 0, 1), .5*metric)
                de = part if de is None else de+part
        return xs, de, energy
    return bar, contract


def _contractor(adc, mf, active, gradient, xp, *, restricted):
    """Shared packed exact or fitted contractor for one or two spin blocks."""
    if xp is not np and adc.with_df is not None:
        bar, contract = _gpu_fit(adc, mf, active, gradient, restricted)
        return bar, contract, xp.asarray
    # The host contractor skips a common frozen prefix. Extra frozen
    # orbitals of either spin follow its active columns with zero adjoints.
    masks = adc.get_frozen_mask()
    coeff = adc._scf.mo_coeff
    if restricted:
        masks, coeff = [masks], [coeff]
    frozen = [np.flatnonzero(~m) for m in masks]
    nf = min(map(len, frozen))
    order = [np.concatenate((f[:nf], a, f[nf:])) for f, a in zip(frozen, active)]
    ref = SimpleNamespace(mol=adc.mol, frozen=nf,
                          c=[c[:, indices] for c, indices in zip(coeff, order)])
    nmo = tuple(len(row)-nf for row in order)
    bar, finish = _charged_host._derivative(adc, not restricted, ref, nmo, gradient)

    def contract():
        xs, de, energy = finish()
        # The restricted host contractor returns a single spin.
        if restricted:
            xs[0] *= 2
        restored = []
        for x, row in zip(xs, order):
            inv = np.argsort(row)
            restored.append(xp.asarray(x[np.ix_(inv, inv)]))
        return restored, de, energy
    return bar, contract, host


def _two_body(adc, mf, active, gradient, xp):
    bar, finish, convert = _contractor(adc, mf, [active], gradient, xp, restricted=True)

    def contract():
        xs, de, energy = finish()
        return xs[0], de, energy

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


def _solve(gap, vop, rhs, tol, xp, *, restricted=True):
    """Symmetric HF Z equation, checked against the unpreconditioned residual."""
    def apply(x):
        return gap*x + (2 if restricted else 1)*vop(x)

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
            raise RuntimeError('HF Z-vector did not converge')
        z = z.reshape(gap.shape)
    else:
        from .dfmp2_grad import _pcg
        z, _ = _pcg(apply, rhs, 1/gap, tol=tol/max(1., norm), max_cycle=120)
    residual = float(xp.linalg.norm(apply(z)-rhs))
    if not residual <= tol:
        raise RuntimeError(f'HF Z-vector residual {residual:.3g} exceeds {tol:.3g}')
    return z, residual


def _projectors(d, x, e, n, occ, vir, core):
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


def _orbital(mf, active, core, oo, vv, x, tol, xp, *, expected_skew=None):
    """Spin-summed relaxed density and energy-weighted density beyond RHF."""
    c, e = xp.asarray(mf.mo_coeff), xp.asarray(mf.mo_energy)
    n, o = mf.mol.nelectron//2, len(oo)
    d = xp.zeros_like(x)
    occ, vir = active[:o], active[o:]
    d[np.ix_(occ, occ)], d[np.ix_(vir, vir)] = oo, vv
    _projectors(d, x, e, n, occ, vir, core)
    gop, vop = _rhf_response(mf, c, n, xp)
    rhs = -.5*(x[n:, :n]-x[:n, n:].T)-2*gop(d)[n:, :n]
    z, residual = _solve(e[n:, None]-e[:n], vop, rhs, tol, xp)
    d[n:, :n], d[:n, n:] = z, z.T
    total = x + 2*e[:, None]*d
    total[:, :n] += 4*gop(d)[:, :n]
    w = .25*(total+total.T)
    # In a fixed, parallel-transported excitation basis a superposition of
    # different roots has a known antisymmetric orbital derivative. Only
    # the residual of this identity should vanish. The symmetric overlap
    # response above remains unchanged.
    skew = total-total.T
    if expected_skew is not None:
        skew -= expected_skew
    skew = float(abs(skew).max())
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
             reference_t=None, *, expected_skew=None):
    """Return spin-summed AO response densities, gradient and diagnostics.

    expected_skew targets X-X.T in the full MO basis for a mixed
    Rayleigh derivative. It affects only the orbital residual. Gradients
    always use the symmetric AO metric connection.
    """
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
    d, w, residual, skew = _orbital(mf, active, core, oo, vv, x, z_tol, xp,
                                    expected_skew=expected_skew)
    dm = mf.mo_coeff @ d @ mf.mo_coeff.T
    if gradient:
        de += _separable(mf, dm, d, w, xp)
    return host(mf.make_rdm1()+dm), de, energy, residual, skew
