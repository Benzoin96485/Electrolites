"""Coupled UHF orbital response for spin-resolved ADC(2) energies."""
import numpy as np

from . import cc_family_grad
from ._population import host
from ._radc_relax import _contractor, _projectors, _solve
from ._uadc_response import densities


def _two_body(adc, mf, active, gradient, xp):
    bar, contract, convert = _contractor(adc, mf, active, gradient, xp, restricted=False)
    ranges = [dict(o=slice(0, o), v=slice(o, len(a))) for o, a in zip(adc._nocc, active)]

    def add(s, left, u, right, value, start=0):
        # Each emitted block starts on an occupied MO, possibly in a slab.
        p, q = slice(start, start+len(value)), ranges[s][left[1]]
        r, t = (ranges[u][k] for k in right)
        bar.add(s, p, q, u, r, t, convert(value))
    return add, contract


def _uhf_response(mf, c, nelec, xp):
    co = [a[:, :n] for n, a in zip(nelec, c)]
    cv = [a[:, n:] for n, a in zip(nelec, c)]
    if xp is not np:
        from .dfmp2_grad import _uhf_response as response
        return response(mf, c, co, cv)

    def gop(ds):
        dm = np.stack([a @ d @ a.T for a, d in zip(c, ds)])
        return [a.T @ v @ a for a, v in zip(c, mf.get_veff(dm=dm))]

    def vop(z):
        dm = np.stack([a @ x @ i.T for a, x, i in zip(cv, z, co)])
        vs = mf.get_veff(dm=dm+dm.transpose(0, 2, 1))
        return [a.T @ v @ i for a, v, i in zip(cv, vs, co)]
    return gop, vop


def _orbital(mf, active, core, oo, vv, xs, tol, xp, *, expected_skew=None):
    nocc = mf.nelec
    c, e = [list(map(xp.asarray, data)) for data in (mf.mo_coeff, mf.mo_energy)]
    ds = []
    for s, n in enumerate(nocc):
        d = xp.zeros_like(xs[s])
        o = len(oo[s])
        occ, vir = active[s][:o], active[s][o:]
        d[np.ix_(occ, occ)], d[np.ix_(vir, vir)] = oo[s], vv[s]
        _projectors(d, xs[s], e[s], n, occ, vir, core[s])
        ds.append(d)
    gop, vop = _uhf_response(mf, c, nocc, xp)
    v = gop(ds)
    rhs = [-.5*(x[n:, :n]-x[:n, n:].T)-a[n:, :n] for x, a, n in zip(xs, v, nocc)]
    gaps = [eps[n:, None]-eps[:n] for eps, n in zip(e, nocc)]

    def pack(pair):
        return xp.concatenate([x.ravel() for x in pair])

    def unpack(vec):
        k = gaps[0].size
        return [vec[:k].reshape(gaps[0].shape), vec[k:].reshape(gaps[1].shape)]

    z, residual = _solve(pack(gaps), lambda x: pack(vop(unpack(x))), pack(rhs),
                         tol, xp, restricted=False)
    for n, d, block in zip(nocc, ds, unpack(z)):
        d[n:, :n], d[:n, n:] = block, block.T
    w, skew = 0., 0.
    for s, (x, eps, d, a, v, n) in enumerate(zip(xs, e, ds, c, gop(ds), nocc)):
        q = x + 2*eps[:, None]*d
        q[:, :n] += 2*v[:, :n]
        w += .25*a @ (q+q.T) @ a.T
        # Root mixtures require the spin-specific commutator for active
        # orbital rotations. Ordinary stationary roots have zero target.
        error = q-q.T
        if expected_skew is not None:
            error -= expected_skew[s]
        skew = float(np.maximum(skew, float(abs(error).max())))
    return ds, w, residual, skew


def _separable(mf, dm, d, w, xp):
    if xp is np:
        whf = mf.nuc_grad_method().make_rdm1e()
        return cc_family_grad._separable_gradient(mf, mf, mf.make_rdm1(), dm, w+sum(whf))
    from . import dfmp2_grad
    from pyscf.grad import rhf

    gs = mf.nuc_grad_method()
    de = host(gs.grad_elec()) + rhf.grad_nuc(mf.mol)
    de += host(gs._hcore_energy(dm.sum(0), w))
    de += dfmp2_grad._jk_cross_u(mf, gs, xp.asarray(mf.make_rdm1()), dm, 1., d)
    return de


def response(adc, mf, t, g, den, excluded, core, vectors, gradient, z_tol, xp, reference_t,
             *, expected_skew=None):
    """Return relaxed AO spin densities, nuclear gradient and diagnostics.

    expected_skew targets X-X.T in each full spin MO basis for a mixed
    Rayleigh derivative. It affects only the orbital residual. Gradients
    always use the symmetric AO metric connection.
    """
    active = [np.flatnonzero(a) for a in adc.get_frozen_mask()]
    add, contract = _two_body(adc, mf, active, gradient, xp)
    oo, vv = densities(t, g, den, excluded, adc._adc_es.method_type, vectors,
                       add, xp, reference_t)
    xs, de, energy = contract()
    del add, contract
    for eps, h, p in zip((adc._adc_es.mo_energy_a, adc._adc_es.mo_energy_b), oo, vv):
        energy += float(eps[:len(h)] @ h.diagonal() + eps[len(h):] @ p.diagonal())
    ds, w, residual, skew = _orbital(mf, active, core, oo, vv, xs, z_tol, xp,
                                     expected_skew=expected_skew)
    dm = xp.stack([a @ d @ a.T for a, d in zip(mf.mo_coeff, ds)])
    if gradient:
        de += _separable(mf, dm, ds, w, xp)
    return host(xp.asarray(mf.make_rdm1())+dm), de, energy, residual, skew
