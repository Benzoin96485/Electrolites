"""Analytic gradients, relaxed AO density and dipole of ground-state CC2.

This differentiates the converged electronic energy including the HF orbital
equations. The fixed-orbital perturbation operator of cc2_response has a
different doubles term. See docs/M6_CC2_GRAD.md for the Lagrangian.
"""
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from pyscf import ao2mo, df
from pyscf.data import nist

from . import cc2_response as response
from . import cc_triples as ct
from ._nuclear_response import _coupled
from ._polar_response import _orbitals
from ._population import host

__all__ = ['Result', 'kernel']

_e = ct._ein


@dataclass
class Result:
    """Host outputs in atomic units. dm1 is spin-resolved with two AO blocks."""
    e_tot: float
    e_corr: float
    e_density: float
    dm1: np.ndarray
    dipole: np.ndarray
    bare_dipole: np.ndarray
    fixed_dipole: np.ndarray
    de: np.ndarray | None
    amplitude_residual: float
    adjoint_residual: float
    orbital_residual: float
    backend: str
    solver: str

    @property
    def residual(self):
        return max(self.amplitude_residual, self.adjoint_residual, self.orbital_residual)

    @property
    def dipole_debye(self):
        return self.dipole*nist.AU2DEBYE


def _sym(x):
    return .5*(x+x.swapaxes(0, 1))


class _Density:
    """Derivatives of E + L1 R1 + L2 R2 / 4 at fixed amplitudes.

    Bare G and F are treated as independent arguments. For an arbitrary
    symmetric matrix factor B, factors(B) is the full derivative with
    respect to B when G = B B^T, linear in B. This also acts on a batch
    of AO pair selectors, with no derivative of a pivoted factorization.
    """

    def __init__(self, cc, lengths):
        self.xp, self.n = cc.xp, cc.no
        self.nmo = sum(cc.t1.shape)
        self.t1, self.t2 = cc.t1, cc.t2
        self.l1, self.l2 = cc.l1, cc.l2
        self.idx = response._index(lengths, cc.xp)
        t, u, a, lam, n = cc.t1, cc.t2, cc.l1, cc.l2, cc.no
        # H = (1-T1) (F+G[T1]) (1+T1). The singles equation contracts
        # H_vo and H_ov, while the orbital energies in R2 use bare F.
        v = self.left = cc.xp.eye(self.nmo)
        w = self.right = v.copy()
        v[n:, :n] = -t.T
        w[n:, :n] = t.T
        h = cc.xp.zeros_like(v)
        h[n:, :n] = a.T
        h[:n, n:] = _e('ia,ijab->jb', a, u)
        self.dressed = v.T @ h @ w.T
        gamma = self.dressed.copy()
        gamma[:n, n:] += t
        gamma[n:, n:] += .5*_e('ijab,ijac->bc', lam, u)
        gamma[:n, :n] -= .5*_e('ijab,ikab->kj', lam, u)
        self.gamma = self.split(_sym(gamma))

    def split(self, x):
        return [x[self.xp.ix_(i, i)] for i in self.idx]

    def factors(self, parts):
        """Map the two collinear spin factors to their symmetric adjoints."""
        b = response._blocks(self.xp, parts, self.idx)
        n, h = self.n, self.dressed
        t, u, a = self.t1, self.t2, self.l1
        ov = b[:n, n:]
        j = _e('iaP,ia->P', ov, t)
        y = response._sum_ov(u, ov)

        # H's mean field G[T1], including both vertices of the exchange.
        g = h[:, :, None]*j
        g[:n, n:] += t[:, :, None]*_e('pq,pqP->P', h, b)
        g[:, n:] -= _e('piP,ia->paP', _e('pq,iqP->piP', h, b[:n]), t)
        g[:n] -= _e('aqP,ia->iqP', _e('pq,paP->aqP', h, b[:, n:]), t)

        # E_corr: T2 and both direct and exchange T1 products.
        g[:n, n:] += y+t[:, :, None]*j
        g[:n, n:] -= _e('ijP,ja->iaP', _e('ib,jbP->ijP', t, ov), t)

        # D = (1-T1) B (1+T1), and Y = T2 B_ov.
        d = _e('ip,pqP->iqP', self.left, b)
        d = _e('iqP,qj->ijP', d, self.right)
        z = _e('ia,acP->icP', a, d[n:, n:])-_e('ia,kiP->kaP', a, d[:n, :n])
        g[:n, n:] += response._sum_ov(u, z)
        dual = self.xp.zeros_like(d)
        dual[n:, n:] = _e('ia,icP->acP', a, y)
        dual[:n, :n] = -_e('ia,kaP->kiP', a, y)
        vo = d[n:, :n].swapaxes(0, 1)
        dual[n:, :n] = response._sum_ov(self.l2, vo).swapaxes(0, 1)
        g += _e('ip,ijP->pjP', self.left, _e('ijP,qj->iqP', dual, self.right))
        return self.split(_sym(g))


def _exact(mol, density, c, nf, gradient, max_memory):
    """Exact d(pq|rs), one shell block at a time. No AO four-index density."""
    xp, n = density.xp, mol.nao
    ca = [a[:, nf:] for a in c]
    x = [xp.zeros((n, n)) for _ in c]
    de = xp.zeros((mol.natm, 3))
    # Each row spans n AO pairs. Bound the live spin-orbital factors
    # including the dressed factors and their adjoints.
    per = 8*n*(14*density.nmo**2+12*n*n)
    free = min(ct._free(xp, max_memory), max_memory*1.e6)
    loc = mol.ao_loc
    nmin = int(np.diff(loc).max())
    if nmin*per > free:
        raise MemoryError('insufficient memory for one shell of exact CC2 derivatives')
    nmax = max(nmin, int(min(256.e6, .5*free)/per))
    for ia, (s0, s1, _, _) in enumerate(mol.aoslice_by_atom()):
        for start, stop, _ in ao2mo.outcore.balance_partition(loc, nmax, s0, s1):
            p, q = loc[start], loc[stop]
            shls = (start, stop, 0, mol.nbas, 0, mol.nbas, 0, mol.nbas)
            k = (q-p)*n
            probes = [_sym(_e('mi,nj->ijmn', a[p:q], a).reshape(a.shape[1], a.shape[1], k))
                      for a in ca]
            bar = density.factors(probes)
            eri = xp.asarray(mol.intor('int2e', shls_slice=shls)).reshape(k, n, n)
            pair = 0.
            for mat, full, act, y in zip(x, c, ca, bar):
                v = full.T @ eri @ act
                mat[:, nf:] += 2*_e('kpr,qrk->pq', v, y)
                if gradient:
                    pair = pair + act @ y.transpose(2, 0, 1) @ act.T
            if gradient:
                # Four equivalent AO centers and 1/2 from G = B B^T.
                deriv = xp.asarray(mol.intor('int2e_ip1', comp=3, shls_slice=shls))
                de[ia] -= 2*(deriv.reshape(3, -1) @ pair.ravel())
    return x, host(de) if gradient else None


def _fitted_factors(density, parts, out, max_memory):
    """The adjoint is linear and local in P, so batch over auxiliary AOs."""
    per = 8*14*density.nmo**2
    free = min(ct._free(density.xp, max_memory), max_memory*1.e6)
    if per > free:
        raise MemoryError('insufficient memory for reference integral derivatives')
    size = max(1, int(min(256.e6, .5*free)/per))
    for start in range(0, parts[0].shape[-1], size):
        block = slice(start, start+size)
        for y, z in zip(out, density.factors([a[:, :, block] for a in parts])):
            y[:, :, block] = z


def _fitted(mf, density, c, nf, auxbasis, gradient, max_memory):
    """Contract the raw three-center and inverse Coulomb metric derivatives."""
    xp, mol = density.xp, mf.mol
    aux = df.make_auxmol(mol, df.make_auxbasis(mol, mp2fit=True)
                          if auxbasis == 'auto' else auxbasis)
    size = 8.*aux.nao*(14*mol.nao**2+10*aux.nao)
    if size > min(ct._free(xp, max_memory), max_memory*1.e6):
        raise MemoryError('insufficient memory for fitted integral derivatives')
    if xp is np:
        from .cc_family_grad import _FittedBar, _FittedDerivative
        b = ct._three_index(mf, c, auxbasis, xp, None, max_memory)
        if b[0].shape[-1] != aux.nao:
            raise ValueError('linearly dependent CC2 fitting metric')
        bar = _FittedBar([a[nf:, nf:] for a in b], False)
        _fitted_factors(density, bar.b, bar.y, max_memory)
        x, de, _ = _FittedDerivative(mol, aux, bar, b, c, nf).contract(gradient)
        return x, de

    from .dfmp2_grad import _AO3c, _RI
    ri = _RI(mol, aux)
    if ri.low.shape[1] != aux.nao:
        raise ValueError('linearly dependent CC2 fitting metric')
    ca = [a[:, nf:] for a in c]
    fit = [ri.fit(ri.raw(a, a))[1] for a in ca]
    bar = [xp.empty_like(b) for b in fit]
    _fitted_factors(density, fit, bar, max_memory)
    x = []
    de = np.zeros((mol.natm, 3)) if gradient else None
    if gradient:
        kernel = _AO3c(mol, aux)
    for full, act, z, g in zip(c, ca, fit, bar):
        mat = xp.zeros((len(full), len(full)))
        mat[:, nf:] = 2*_e('prP,qrP->pq', ri.raw(full, act), g)
        x.append(mat)
        if gradient:
            gt = z.reshape(-1, aux.nao).T @ g.reshape(-1, aux.nao)
            gamk = kernel.to_kernel(xp.ascontiguousarray(.5*g.transpose(2, 0, 1)))
            gtk = kernel.to_kernel(kernel.to_kernel(.5*gt).T).T
            de += kernel.grad(act, act, gamk, gtk)
    return x, de


def _response(mf, xp):
    """Preserve linearity even for small signed GPU DF response densities."""
    response = mf.gen_response(hermi=1)
    if xp is np or getattr(mf, 'with_df', None) is None:
        return response
    # Plain arrays are re-factorized with an absolute 1e-8 eigenvalue
    # cutoff in GPU4PySCF 1.8.1. Supply D = D I^T without that truncation.
    from gpu4pyscf.df.df_jk import _make_factorized_dm
    uhf = mf.mo_coeff.ndim == 3
    eye = xp.eye(mf.mol.nao)
    if uhf:
        eye = xp.stack((eye, eye))

    def kernel(dm):
        # A leading spin axis on the UHF factors needs a batch axis, too.
        block = dm[:, None] if uhf and dm.ndim == 3 else dm
        return response(_make_factorized_dm(block, eye, symmetrize=0)).reshape(dm.shape)

    return kernel


def _relax(mf, density, c, eps, nocc, nf, x, tol, max_cycle):
    """Enforce HF stationarity and the frozen-active occupied constraints."""
    xp = density.xp
    spaces = _orbitals(mf, xp)
    restricted = spaces[3]
    spins = range(1 if restricted else 2)
    kernel = _response(mf, xp)

    def potential(dm):
        ao = xp.stack([c[s] @ dm[s] @ c[s].T for s in spins])
        if restricted:
            g = (xp.asarray(kernel(2*ao[0])),)
        else:
            g = xp.asarray(kernel(ao))
        return [c[s].T @ g[s] @ c[s] for s in spins]

    # In the restricted case each input density and MO derivative
    # represents one of two identical spin contributions.
    d, e = [], 0.
    for s in spins:
        n, en = nocc[s], eps[s]
        g = xp.zeros_like(x[s])
        g[nf:, nf:] = density.gamma[s]
        e += float(en @ g.diagonal()+.25*xp.trace(x[s]))
        if nf and n > nf:
            sub = slice(nf, n)
            gap = en[:nf, None]-en[None, sub]
            z = -.5*(x[s][:nf, sub]-x[s][sub, :nf].T)/gap
            g[:nf, sub], g[sub, :nf] = z, z.T
        d.append(g)
    if restricted:
        e *= 2.

    rhs = []
    for s, f in enumerate(potential(d)):
        n = nocc[s]
        a = x[s]+2*eps[s][:, None]*d[s]
        rhs.append((.5*(a-a.T)[n:, :n]+f[n:, :n])[None])
    if any(r.size for r in rhs):
        z, _, residual = _coupled(mf, spaces, rhs, xp, tol, max_cycle, kernel=kernel)
        for s in spins:
            n = nocc[s]
            d[s][n:, :n] += z[s][0]
            d[s][:n, n:] += z[s][0].T
    else:
        residual = 0.
    # The symmetric part of dL/dU, with C -> C(I+U), multiplies
    # -S'/2. Its antisymmetric part must vanish in ALL orbital blocks.
    w = []
    for s, f in enumerate(potential(d)):
        n = nocc[s]
        a = x[s]+2*eps[s][:, None]*d[s]
        a[:, :n] += 2*f[:, :n]
        residual = max(residual, float(abs(.5*(a-a.T)).max()))
        w.append(.5*_sym(a))
    if not residual < max(5.e-8, 20*tol):
        raise RuntimeError(f'nonstationary orbital Lagrangian ({residual:.3g} Eh)')
    copies = 2 if restricted else 1
    return d*copies, w*copies, e, residual


def _separable(mf, c, eps, nocc, d, dm, w, xp):
    """HF gradient plus h, overlap and the SCF J/K cross term."""
    mol = mf.mol
    wao = sum(a @ m @ a.T for a, m in zip(c, w))
    if xp is np:
        from .cc_family_grad import _separable_gradient
        from types import SimpleNamespace
        p = np.stack([a[:, :n] @ a[:, :n].T for a, n in zip(c, nocc)])
        for a, e, n in zip(c, eps, nocc):
            wao += (a[:, :n]*e[:n]) @ a[:, :n].T
        return _separable_gradient(mf, SimpleNamespace(mol=mol), p, dm, wao)

    from . import dfmp2_grad
    g = mf.nuc_grad_method()
    p = xp.asarray(mf.make_rdm1())
    de = np.asarray(host(g.kernel()))
    de += host(g._hcore_energy(dm.sum(axis=0), wao))
    if p.ndim == 2:
        de += dfmp2_grad._jk_cross(mf, g, p, dm.sum(axis=0), 1., None, d[0]+d[1])
    else:
        de += dfmp2_grad._jk_cross_u(mf, g, p, dm, 1., d)
    return de


def _reference(mf, frozen, device):
    """Validate the full MO space, including orbitals frozen in CC2."""
    from .mp2_polar import _check_orbitals
    from .multipole import _check
    gpu, restricted = ct._check_reference(mf)
    _check(mf)
    if getattr(mf, 'only_dfj', False):
        raise NotImplementedError('CC2 gradients require full DF-JK or exact HF')
    if (getattr(mf, 'disp', None) or getattr(mf, 'with_pressure', None) is not None
            or getattr(mf, 'field_components', None) is not None):
        raise NotImplementedError('unmodified vacuum HF required')
    if not np.isfinite(float(mf.e_tot)):
        raise ValueError('nonfinite SCF energy')
    if not isinstance(frozen, Integral) or isinstance(frozen, bool) or frozen < 0:
        raise ValueError('frozen must be a nonnegative integer')
    occ = np.atleast_2d(host(mf.mo_occ))
    if occ.shape[1] != mf.mol.nao:
        raise NotImplementedError('CC2 gradients need a complete MO space')
    if (np.diff(occ, axis=-1) > 0).any():
        raise ValueError('occupied orbitals must precede virtual orbitals')
    nelec = (np.array([occ.sum()//2]*2) if restricted else occ.sum(axis=1))
    if tuple(nelec) != tuple(mf.mol.nelec):
        raise ValueError('inconsistent electron count')
    nocc = [int(np.count_nonzero(o)) for o in occ]
    if frozen > min(nocc) or frozen >= max(nocc):
        raise ValueError('invalid doubly occupied frozen core')
    if device == 'gpu' and not gpu:
        if mf.mol.nelectron == 1 and any(t.__name__ == 'HF1e' for t in type(mf).__mro__):
            # PySCF uses a special core-only solver. GPU4PySCF 1.8.1
            # has no matching uhf.HF1e class. Transfer the converged
            # two-spin arrays through the ordinary UHF interface.
            from pyscf import lib
            from pyscf.scf import uhf
            fit = getattr(mf, 'with_df', None)
            mf = lib.view(mf.undo_df() if fit is not None else mf, uhf.UHF)
            if fit is not None:
                mf = mf.density_fit(with_df=fit)
        mf = mf.to_gpu()
    elif device == 'cpu' and gpu:
        mf = mf.to_cpu()
    if mf.mol.nelectron == 1:
        mf = response._single_electron(mf)
    xp = ct.array_module(mf.mo_coeff)
    c, eps = xp.asarray(mf.mo_coeff), xp.asarray(mf.mo_energy)
    if restricted:
        c, eps, nocc = [c]*2, [eps]*2, nocc*2
    overlap = xp.asarray(mf.get_ovlp())
    for a, e, n in zip(c, eps, nocc):
        if not bool(xp.isfinite(e).all()) or not bool(xp.isfinite(a).all()):
            raise ValueError('nonfinite orbitals')
        if not float(abs(a.T @ overlap @ a-xp.eye(len(e))).max()) < 1.e-7:
            raise ValueError('orthonormal orbitals required')
        if n and n < len(e) and not float(e[n:].min()-e[:n].max()) > 1.e-8:
            raise ValueError('positive occupied-virtual gaps required')
        if frozen and n > frozen and float(e[frozen:n].min()-e[:frozen].max()) < 1.e-3:
            raise ValueError('degenerate or unordered frozen-active occupied boundary')
    if not _check_orbitals(mf, xp) < 1.e-5:
        raise ValueError('canonical converged orbitals required including the frozen core')
    return mf, c, eps, nocc


def kernel(mf, *, frozen=0, auxbasis=None, device=None, gradient=True, tol=1.e-10,
           z_tol=1.e-10, max_cycle=100, max_space=72, max_memory=None, solver='auto'):
    """Ground-state CC2 relaxed density, dipole and optional nuclear gradient.

    frozen counts the lowest occupied orbitals per spin. auxbasis=None
    selects conventional Coulomb integrals and 'auto' the MP2 fit. device
    can follow the SCF (None), or select 'cpu' or 'gpu'. For gradients
    the SCF response and CC2 use the same device. All units are atomic.
    """
    if not isinstance(z_tol, Real) or isinstance(z_tol, bool) or not 0 < z_tol < 1.:
        raise ValueError('z_tol must be positive and below one')
    mf, c, eps, nocc = _reference(mf, frozen, device)
    with mf.mol.with_common_orig((0, 0, 0)):
        q = response.CC2(mf, frozen=frozen, auxbasis=auxbasis, device=device, tol=tol,
                         max_cycle=max_cycle, max_space=max_space, max_memory=max_memory,
                         solver=solver)
    xp, mol = q.cc.xp, mf.mol
    lengths = [(n-frozen, len(e)-n) for n, e in zip(nocc, eps)]
    density = _Density(q.cc, lengths)
    info = dict(e_tot=q.e_tot, fixed_dipole=q.dipole, amplitude_residual=q.cc.amplitude_error,
                adjoint_residual=q.adjoint_residual, backend=q.backend, solver=q.solver)
    ec = q.e_tot-float(mf.e_tot)
    # Release the Jacobian and perturbation vectors before AO derivatives.
    q.cc.direct = None  # break the cycle between Folded and _Equations
    del q
    if max_memory is None:
        max_memory = mf.max_memory
    if auxbasis is None:
        x, de = _exact(mol, density, c, frozen, gradient, max_memory)
    else:
        x, de = _fitted(mf, density, c, frozen, auxbasis, gradient, max_memory)
    d, w, energy, residual = _relax(mf, density, c, eps, nocc, frozen, x, z_tol, max_cycle)
    if not abs(energy-ec) < max(2.e-8, 20*tol):
        raise RuntimeError(f'CC2 density and energy differ by {energy-ec:.3g} Eh')
    dm = xp.stack([a @ y @ a.T for a, y in zip(c, d)])
    if gradient:
        de += _separable(mf, c, eps, nocc, d, dm, w, xp)
    ref = xp.stack([a[:, :n] @ a[:, :n].T for a, n in zip(c, nocc)])
    total = host(ref+dm)
    with mol.with_common_orig((0, 0, 0)):
        r = mol.intor_symmetric('int1e_r', comp=3)

    def dipole(dm):
        return mol.atom_charges() @ mol.atom_coords()-_e('xij,ij->x', r, dm)

    # The pre-Z density of the orbital-relaxed Lagrangian contains the
    # bare doubles commutator. The fixed-orbital CC2 model dresses it.
    bare = ref.sum(axis=0)
    for a, g in zip(c, density.gamma):
        bare += a[:, frozen:] @ g @ a[:, frozen:].T
    return Result(e_corr=ec, e_density=energy, dm1=total, dipole=dipole(total.sum(axis=0)),
                  bare_dipole=dipole(host(bare)), de=de, orbital_residual=residual, **info)
