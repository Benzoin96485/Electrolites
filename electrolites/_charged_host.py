"""Molecular EOM-CCSD response with PySCF amplitudes.

This host path intentionally uses explicit active-space two-body densities.
The DFCCSD/DFUCCSD device path instead contracts directly with DF factors.
"""

from copy import copy
from functools import partial
from types import SimpleNamespace

import numpy as np
from pyscf import lib
from pyscf.cc import ccsd_lambda, ccsd_rdm, uccsd_lambda, uccsd_rdm

from . import cc_family_grad as grad
from . import _charged_space as space


def spectator(mc, sector, u):
    """A zero MO column leaves the physical Fock, ERIs and HF density intact."""
    m = copy(mc)
    ip = sector == 'IP'

    def pad(c, o):
        i = len(o) if ip else np.count_nonzero(o)
        occ = 0.0 if ip else 1.0 if u else 2.0
        return np.insert(c, i, 0.0, axis=1), np.insert(o, i, occ)

    if u:
        m.mo_coeff, m.mo_occ = map(
            np.array, zip(*(pad(c, o) for c, o in zip(mc.mo_coeff, mc.mo_occ)))
        )
    else:
        m.mo_coeff, m.mo_occ = pad(mc.mo_coeff, mc.mo_occ)
    eris = m.ao2mo()

    # Only the Jacobi denominator uses mo_energy. Give the spectator
    # a nonzero preconditioning gap even when a physical MO has zero energy.
    def shift(e, o):
        y = e.copy()
        y[-1 if ip else o - 1] = abs(e).max() + 1 if ip else -abs(e).max() - 1
        return y

    eris.mo_energy = (
        tuple(shift(e, o) for e, o in zip(eris.mo_energy, m.nocc))
        if u
        else shift(eris.mo_energy, m.nocc)
    )
    return m, eris


def denominators(mc, eris, u):
    def singles(e, o):
        return e[:o, None] - (e[None, o:] + mc.level_shift)

    def doubles(a, b):
        return lib.direct_sum('ia+jb->ijab', a, b)

    if u:
        a, b = (singles(e, o) for e, o in zip(eris.mo_energy, mc.nocc))
        return a, b, doubles(a, a), doubles(a, b), doubles(b, b)
    a = singles(eris.mo_energy, mc.nocc)
    return a, doubles(a, a)


def action(mc, eris, u, x, left):
    """Unpreconditioned homogeneous adjoint action at arbitrary amplitudes."""
    lam = uccsd_lambda if u else ccsd_lambda
    den = denominators(mc, eris, u)
    imds = lam.make_intermediates(mc, *space.parts(x), eris)

    def step(y):
        return space.flat(lam.update_lambda(mc, *space.parts(x), *space.parts(y), eris, imds), u)

    a = step(left)
    b = step(tuple(np.zeros_like(v) for v in left))
    return tuple(d * (z - w - q) for d, z, w, q in zip(den, a, b, left))


def _solve(mc, eris, u, tol, src):
    lam = uccsd_lambda if u else ccsd_lambda
    if src is not None:
        delta = tuple(q / d for q, d in zip(src, denominators(mc, eris, u)))

    def update(*args):
        y = lam.update_lambda(*args)
        if src is None:
            return y
        return space.parts(tuple(a + b for a, b in zip(space.flat(y, u), delta)))

    conv, l1, l2 = ccsd_lambda.kernel(
        mc,
        eris,
        max_cycle=mc.max_cycle,
        tol=tol,
        verbose=mc.verbose,
        fintermediates=lam.make_intermediates,
        fupdate=update,
    )
    if not conv:
        raise RuntimeError('EOM gradient: CC multiplier did not converge')
    return space.flat((l1, l2), u)


def _response(mc, eris, u, sector, right, left, omega, tol, jr1=None):
    t = space.flat((mc.t1, mc.t2), u)
    if sector is None:
        return mc, t, _solve(mc, eris, u, tol, None)
    if sector == 'EE':
        from .eom_grad import _source

        src = _source(
            partial(action, mc, eris, u), t, space.flat(right, u), space.flat(left, u),
            omega, np.einsum, jr1=jr1,
        )
        return mc, t, _solve(mc, eris, u, tol, src)
    x = space.extend(t, sector, right)
    dual = space.extend(t, sector, left, dual=True)
    m, aug = spectator(mc, sector, u)
    sigma = None if jr1 is None else space.ip_singles(x, jr1)
    src = space.source(t, x, dual, partial(action, m, aug, u), np.einsum, omega, jr1=sigma)
    del aug
    z = _solve(mc, eris, u, tol, src)
    space.put_multiplier(dual, z)
    return m, x, dual


def _derivative(mc, u, ref, nmo, gradient):
    """Return an accumulator and its AO derivative contractor."""
    df = getattr(mc, 'with_df', None)
    if df is None:
        # _ExactBar.add packs both permutations of each MO pair. Zero
        # stride templates avoid allocating an extra set of integrals.
        idx = []
        for n in nmo:
            i, j = np.tril_indices(n)
            k = np.empty((n, n), dtype=int)
            k[i, j] = k[j, i] = np.arange(len(i))
            idx.append(k)
        pairs = ((0, 0), (0, 1), (1, 1)) if u else ((0, 0),)
        sizes = [n * (n + 1) // 2 for n in nmo]
        eri = {(s, t): np.broadcast_to(0.0, (sizes[s], sizes[t])) for s, t in pairs}
        bar = grad._ExactBar(SimpleNamespace(eri=eri, idx=idx), not u)
        return bar, lambda: grad._ExactDerivative(ref.mol, bar, ref.c, ref.frozen).contract(
            gradient
        )
    b = [[] for c in ref.c]
    for block in df.loop():
        ao = lib.unpack_tril(block)
        for seq, c in zip(b, ref.c):
            seq.append(c.T @ ao @ c)
    b = [np.concatenate(seq).transpose(1, 2, 0).copy() for seq in b]
    if b[0].shape[-1] != df.auxmol.nao:
        raise NotImplementedError('EOM gradient requires a full rank correlation fit')
    bar = grad._FittedBar([a[ref.frozen :, ref.frozen :] for a in b], not u)
    return bar, lambda: grad._FittedDerivative(
        ref.mol, df.auxmol, bar, b, ref.c, ref.frozen
    ).contract(gradient)


def _densities(mc, u, sector, m, t, dual, bar, ee=None):
    rdm = uccsd_rdm if u else ccsd_rdm

    def build(x, y):
        args = m, *space.parts(x), *space.parts(y)
        g = rdm.make_rdm1(*args, with_frozen=False, with_mf=False)
        g2 = rdm.make_rdm2(*args, with_frozen=False, with_dm1=False)
        return (*g, *g2) if u else (g, g2)

    blocks = build(t, dual)
    if ee is not None:
        from .eom_grad import _polarize

        blocks = _polarize(build, t, *ee, blocks)
        sector = None  # No spectator column to remove.
    gamma, gamma2 = (blocks[:2], blocks[2:]) if u else blocks
    nmo = mc.nmo if u else (mc.nmo,)
    no = mc.nocc if u else (mc.nocc,)
    keep = [space.keep(o, n, sector) if sector else np.arange(n) for n, o in zip(nmo, no)]
    oo, vv = [], []
    for a, k, o in zip(gamma if u else (gamma,), keep, no):
        d = a[np.ix_(k, k)] / (1 if u else 2)
        oo.append(d[:o, :o])
        vv.append(d[o:, o:])
    pairs = ((0, 0), (0, 1), (1, 1)) if u else ((0, 0),)
    for (s, v), g in zip(pairs, gamma2 if u else (gamma2,)):
        i, j = keep[s], keep[v]
        p, q = slice(0, len(i)), slice(0, len(j))
        x = g[np.ix_(i, i, j, j)] if sector else g
        if s == v:
            x *= 0.5
        bar.add(s, p, p, v, q, q, x)
    return oo, vv


def response(mc, eris, u, sector, right, left, omega, tol, *, gradient=True,
             jr1=None, core=None):
    mf = mc._scf
    nf = mc.frozen or 0
    ref = SimpleNamespace(
        mol=mc.mol,
        frozen=nf,
        c=mc.mo_coeff if u else (mc.mo_coeff,) * 2,
        eps=mf.mo_energy if u else (mf.mo_energy,) * 2,
        nocc=tuple(k + nf for k in mc.nocc) if u else (mc.nocc + nf,) * 2,
    )
    nmo = mc.nmo if u else (mc.nmo,)
    m, t, dual = _response(mc, eris, u, sector, right, left, omega, tol, jr1)
    bar, contract = _derivative(mc, u, ref, nmo, gradient)
    ee = (space.flat(right, u), space.flat(left, u)) if sector == 'EE' else None
    oo, vv = _densities(mc, u, sector, m, t, dual, bar, ee)
    del t, dual
    x, de, e = contract()
    weight = 1 if u else 2
    for a, b, eps, n in zip(oo, vv, ref.eps, ref.nocc):
        e += weight * float(eps[nf:n] @ a.diagonal() + eps[n:] @ b.diagonal())
    if core is not None:
        from ._cvs_orbitals import relax

        for a, y, eps, n, split in zip(oo, x, ref.eps, ref.nocc, core):
            # x here contains only dE(2)/dU, per spin.
            relax(a, y[nf:n, nf:n], eps[nf:n], split, offset=nf)
    d, total, residual = grad._relax(mf, ref, oo, vv, x, True, tol)
    if residual > max(10 * tol, 1e-7):
        raise RuntimeError(f'EOM CPHF residual {residual:.2e} is too large')
    if gradient:
        da = np.array([a @ y @ a.T for a, y in zip(ref.c, d)] * weight)
        p = np.array([a[:, :n] @ a[:, :n].T for a, n in zip(ref.c, ref.nocc)])
        w = sum(
            weight * ((a[:, :n] * eps[:n]) @ a[:, :n].T + 0.25 * a @ (z + z.T) @ a.T)
            for a, eps, n, z in zip(ref.c, ref.eps, ref.nocc, total)
        )
        de = de + grad._separable_gradient(mf, ref, p, da, w)
    dm1 = (
        tuple(a + np.diag(o) for a, o in zip(d, mc.mo_occ)) if u else 2 * d[0] + np.diag(mc.mo_occ)
    )
    return de, dm1, float(e - mc.e_corr - omega)
