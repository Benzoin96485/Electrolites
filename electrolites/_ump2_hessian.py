"""Dense UMP2 force constants and mixed coordinate/field derivatives."""
from numbers import Real
from types import SimpleNamespace

import numpy as np
from pyscf import df, lib, scf

from ._hf1e import core_only, stationary_fock
from ._population import host, real_array
from .dlpno._second import Jet, einsum, solve
from .dlpno._second_driver import from_directions
from .dlpno._second_integrals import Interactions, OneElectron
from .dlpno._ump2_orbitals import UOrbitals
from .dlpno_ump2 import _reference
from .mp2_polar import _frozen_masks


def _array(xp, x):
    return Jet(xp.asarray(x.v), xp.asarray(x.d), xp.asarray(x.h))


def _virtual(c, cv, overlap):
    """Project the original virtual frame and orthonormalize at the identity."""
    a = cv-c @ (c.T @ overlap @ cv)
    m = a.T @ overlap @ a
    x = Jet(np.eye(len(m)), -.5*m.d, .75*m.d @ m.d-.5*m.h)
    return a @ x


def _mo(xp, change, cv, active, overlap):
    co = _array(xp, change.c[:, active])
    v = _array(xp, _virtual(change.c, cv, overlap))
    f = _array(xp, change.f)
    return SimpleNamespace(o=co, v=v, oo=co.T @ f @ co, vv=v.T @ f @ v)


def _ao_pairs(xp, spaces, g):
    """Transform (pq|rs) one index at a time, retaining both responses."""
    g = _array(xp, g)
    halves = {}

    def integrals(i, j):
        if i not in halves:
            a = spaces[i]
            u = einsum('pqrs,pi->iqrs', g, a.o)
            halves[i] = einsum('iqrs,qa->iars', u, a.v)
        b = spaces[j]
        w = einsum('iars,rj->iajs', halves[i], b.o)
        return einsum('iajs,sb->iajb', w, b.v)

    return integrals


def _ri_pairs(xp, spaces, fit):
    """Form occupied-virtual products on both sides of the full inverse metric."""
    b, metric = [_array(xp, t) for t in fit]
    naux = len(metric)
    products, solved = {}, {}

    def transform(i):
        if i not in products:
            x = spaces[i]
            w = einsum('pqP,pi->iqP', b, x.o)
            products[i] = einsum('iqP,qa->iaP', w, x.v).reshape(-1, naux)
        return products[i]

    def integrals(i, j):
        if j not in solved:
            solved[j] = solve(metric, transform(j).T)
        shape = tuple(x.shape[1] for k in (i, j) for x in (spaces[k].o, spaces[k].v))
        return (transform(i) @ solved[j]).reshape(shape)

    return integrals


def _pair(xp, k, a, b, same):
    """Stationary energy and derivatives of one ordered spin class.

    D is occupied minus virtual Fock on each electron. Its unperturbed
    representation is diagonal. Both derivatives are full matrices.
    """
    def difference(x):
        return xp.diag(x.oo.v)[:, None]-xp.diag(x.vv.v)

    gap = difference(a)[:, :, None, None] + difference(b)[None, None]
    if same:
        k = k-k.transpose(0, 3, 2, 1)
    t = k.v/gap

    def action(order):
        oo, vv = getattr(a.oo, order), getattr(a.vv, order)
        uu, ww = getattr(b.oo, order), getattr(b.vv, order)
        return (xp.einsum('ik,kajb->iajb', oo, t)-xp.einsum('ac,icjb->iajb', vv, t)
                + xp.einsum('jk,iakb->iajb', uu, t)-xp.einsum('bc,iajc->iajb', ww, t))

    # D T' = K' - D' T. Stationarity removes the second amplitude derivative.
    rhs = k.d-action('d')
    value = (t*k.v).sum()
    d = (t*(k.d+rhs)).sum()
    h = (t*(2*k.h-action('h'))).sum()+2*(rhs*(rhs/gap)).sum()
    return host(xp.stack((value, d, h)))*(.25 if same else 1.)


def _check_metric(fit):
    if fit is not None:
        w = np.linalg.eigvalsh(fit.metric)
        if not len(w) or w[0] <= max(1.e-10, 1.e-12*w[-1]):
            raise ValueError('UMP2 derivatives require a full-rank fitting metric')


def _directions(mol, directions, fields):
    if directions is None:
        v = np.eye(3*mol.natm).reshape(-1, mol.natm, 3)
    else:
        v = real_array(np, host(directions), 'displacements')
        if v.ndim == 2:
            v = v[None]
        if v.ndim != 3 or not len(v) or v.shape[1:] != (mol.natm, 3):
            raise ValueError('provide (n, natm, 3) displacements')
    f = np.zeros((len(v), 3)) if fields is None else real_array(np, host(fields), 'electric fields')
    if f.shape != (len(v), 3):
        raise ValueError('provide one electric field per displacement')
    return v, f


def directional(mf, directions=None, *, fields=None, frozen=0, auxbasis=None, c_os=1., c_ss=1.,
                backend=None, gradient_only=False):
    """Joint nuclear and electric response of an unrestricted MP2 energy."""
    gpu = hasattr(mf.mo_coeff[0], '__cuda_array_interface__') if mf.converged else False
    if backend is None:
        backend = 'cupy' if gpu else 'numpy'
    if backend == 'numpy':
        xp = np
    elif backend == 'cupy':
        import cupy as xp
    else:
        raise ValueError("backend must be 'numpy' or 'cupy'")
    if (hasattr(mf, 'xc') or getattr(mf, 'mm_mol', None) is not None
            or getattr(mf, 'with_x2c', None) is not None or mf.mol.has_ecp_soc()
            or getattr(mf.mol, 'pseudo', None)):
        raise NotImplementedError('requires a bare molecular HF reference with at most scalar ECPs')
    mf, fock, nocc = _reference(mf)
    mol = mf.mol
    if not np.allclose(mf.get_hcore(), scf.hf.get_hcore(mol), atol=1.e-10, rtol=1.e-12):
        raise NotImplementedError('requires the bare core Hamiltonian')
    if gpu and not np.allclose(stationary_fock(mf, dm=mf.make_rdm1()), fock, atol=1.e-8, rtol=0.):
        raise ValueError('host SCF does not reproduce the device Fock')
    v, fields = _directions(mol, directions, fields)
    if any(not isinstance(a, Real) or not np.isfinite(a) for a in (c_os, c_ss)):
        raise ValueError('expected finite real spin scale factors')
    masks = _frozen_masks(frozen, nocc)
    active = [np.flatnonzero(~m) for m in masks]
    base = SimpleNamespace(mf=mf, s=np.asarray(mf.get_ovlp()), fock=fock, nocc=nocc, mol=mol)
    if any(c.shape[0] != c.shape[1] or not np.allclose(
            c.T @ base.s @ c, np.eye(c.shape[1]), atol=1.e-8, rtol=0.) for c in mf.mo_coeff):
        raise ValueError('expected a complete S-orthonormal UHF basis')
    if not np.isfinite(mf.mo_energy).all():
        raise ValueError('expected finite orbital energies')
    u = UOrbitals(base, frozen=masks)
    # In RI mode the Cartesian pairs can exceed the AO fit workspace.
    # One class at a time, including jets, the gap, T and D responses.
    npair = max(len(a)*v.shape[1] for a, v in zip(active, u.cv))
    estimate = 8.e-6*16*npair**2
    if estimate > mf.max_memory-lib.current_memory()[0]:
        raise MemoryError(f'Dense UMP2 pairs need about {estimate:.0f} MB of working memory')
    residual = max(float(abs(c.T @ f @ c-np.diag(e)).max())
                   for c, f, e in zip(mf.mo_coeff, fock, mf.mo_energy))
    ao = OneElectron(mf)
    aux = None
    if auxbasis is not None:
        fit = df.addons.make_auxbasis(mol, mp2fit=True) if auxbasis == 'auto' else auxbasis
        aux = df.addons.make_auxmol(mol, fit)
    jk = None if core_only(mf) else Interactions(mf, aux)
    if jk is not None:
        _check_metric(jk.fit)
        _check_metric(jk.correlation)
    eri = None
    if jk is not None and aux is None:
        eri = mol.intor('int2e', aosym='s1')
    charges, coords = mol.atom_charges(), mol.atom_coords()
    dm = np.asarray(mf.make_rdm1())
    energies = {}

    def evaluate(i, j, info):
        motion = v[i] if i == j else v[i]+v[j]
        field = fields[i] if i == j else fields[i]+fields[j]
        overlap, r, (dh, d2h), (dn, d2n) = ao.along(motion)
        dh += np.einsum('x,xij->ij', field, u.r)
        d2h += 2*np.einsum('x,xij->ij', field, r[0])
        dn -= charges @ coords @ field
        d2n -= 2*charges @ motion @ field
        direct = jk.exact.along(motion) if eri is not None else None
        pot = jk.potential(motion, dm, exact=direct) if jk is not None else None
        mo, ref = u.respond(dh, info, overlap, r, d2h=d2h, jk=pot, nuclear=(dn, d2n))
        d, h = dict(reference=ref[0]), dict(reference=ref[1])
        if jk is not None:
            s = Jet(base.s, *overlap)
            spaces = [_mo(xp, o, cv, a, s) for o, cv, a in zip(mo, u.cv, active)]
            integrals = (_ao_pairs(xp, spaces, Jet(eri, *direct)) if eri is not None else
                         _ri_pairs(xp, spaces, jk.correlation.along(motion)))
        for left, right, label in ((0, 0, 'aa'), (0, 1, 'ab'), (1, 1, 'bb')):
            same = left == right
            values = np.zeros(3)
            if all(min(len(active[k]), u.cv[k].shape[1]) > int(same) for k in (left, right)):
                k = integrals(left, right)
                values = _pair(xp, k, spaces[left], spaces[right], same)
            if not np.isfinite(values).all():
                raise RuntimeError(f'nonfinite {label} MP2 response')
            energies[label], d[label], h[label] = values*(c_ss if same else c_os)
        return d, h

    if gradient_only:
        return np.array([sum(evaluate(i, i, {})[0].values()) for i in range(len(v))])
    # The last two entries hold optional local-pair decompositions.
    g, h, details, _, _ = from_directions(len(v), evaluate)
    return dict(gradient=sum(g.values()), hessian=sum(h.values()), gradients=g, components=h,
                canonical_residual=residual,
                correlation=energies, e_corr=float(sum(energies.values())), diagnostics=details,
                backend='cpu' if xp is np else 'gpu', frozen=tuple(np.flatnonzero(m) for m in masks),
                response_residual=max(t[k]['residual'] for t in details
                                      for k in ('ucphf', 'ucphf_second')))
