"""Magnetic response of density-fitted MP2 and double hybrids (D04).

Orbital shieldings, EPR g and hyperfine tensors and electric field gradients of
E(SCF) + c_os E_os + c_ss E_ss, for RHF/RKS and UHF/UKS references on the CPU
or the GPU. A magnetic perturbation is purely imaginary to first order. All
arrays below are the real factors: symmetric for the unperturbed and
antisymmetric for the first-order density and Fock matrices.
See docs/M3_MP2_MAGNETIC.md for equations and conventions.

    from electrolites import mp2_magnetic
    r = mp2_magnetic.shielding(mf, auxbasis='def2-svp-ri', frozen=1)
    r['total'], r['isotropic']
"""
from types import SimpleNamespace

import numpy as np
from pyscf import df
from pyscf.data import nist

from . import nmr
from ._nuclear_response import _coupled
from ._population import host
from .mp2_polar import _comm, _Fitted, _relax, _setup as _polar_setup

__all__ = ['shielding', 'relaxed_density', 'g_tensor', 'hyperfine', 'hyperfine_gauge', 'efg']

_WORDS = 1.2e8      # size of one batch of AO three-index integrals in doubles


class _London(_Fitted):
    """Fitted integrals together with their London derivative.

    The orbital pair carries the phase of the field, the auxiliary functions
    none, so the metric is constant.
    """

    def __init__(self, mol, auxbasis, xp):
        super().__init__(mol, auxbasis, xp)
        self.mol = mol
        self.auxmol = self.df.auxmol if xp is np else self.ri.auxmol
        # B = (pq|Q) factor, as in the unperturbed integrals
        if xp is not np:
            u = self.ri._u
            self.factor = xp.linalg.inv(self.ri.low).T if u is None else u
            return
        j2c = self.auxmol.intor('int2c2e', hermi=1)
        try:
            low = np.linalg.cholesky(j2c)
            self.factor = np.linalg.inv(low).T
        except np.linalg.LinAlgError:
            self.factor = df.incore._eig_decompose(mol, j2c, df.incore.LINEAR_DEP_THR).T

    def batches(self, london=True):
        """Auxiliary range, (ij|Q) as [i, j, Q] and its derivative [field, i, j, Q]."""
        mol, aux, xp = self.mol, self.auxmol, self.xp
        loc = aux.ao_loc_nr()
        size = max(1, int(_WORDS/(4*mol.nao**2)))
        start = 0
        while start < aux.nbas:
            stop = max(start+1, int(np.searchsorted(loc, loc[start]+size, side='right'))-1)
            shells = (0, mol.nbas, 0, mol.nbas, start, stop)

            def integrals(name, comp):
                return xp.asarray(df.incore.aux_e2(mol, aux, name, 's1', comp, shls_slice=shells))
            yield (slice(loc[start], loc[stop]), integrals('int3c2e', 1),
                   -integrals('int3c2e_ig1', 3) if london else None)
            start = stop

    def derivative(self, c1, c2, b):
        """Fitted derivative [field, p, q, Q] of (c1 c2|Q). b is the unperturbed [p, q, Q]."""
        xp = self.xp
        raw = xp.empty((4, c1.shape[1], c2.shape[1], self.auxmol.nao))
        for q, v, g in self.batches():
            for out, x in zip(raw, (v, *g)):
                half = xp.tensordot(c1, x, axes=(0, 0))
                out[:, :, q] = xp.tensordot(half, c2, axes=(1, 0)).transpose(0, 2, 1)
        if b.size and float(abs(raw[0] @ self.factor-b).max()) > 1e-8:
            raise RuntimeError('inconsistent factorization of the auxiliary metric')
        return raw[1:] @ self.factor

    def contract(self, plain, london=None):
        """[r, k] = sum_sQ (rs|Q) plain[n][s, k, Q] (+ derivative with london[s, k, Q])."""
        xp, out = self.xp, 0.
        for q, v, g in self.batches(london is not None):
            nao = len(v)
            v = v.reshape(nao, -1)
            part = [v @ xp.ascontiguousarray(x[:, :, q].transpose(0, 2, 1)).reshape(v.shape[1], -1)
                    for x in plain]
            if london is not None:
                x = xp.ascontiguousarray(london[:, :, q].transpose(0, 2, 1)).reshape(v.shape[1], -1)
                part = [p + a.reshape(nao, -1) @ x for p, a in zip(part, g)]
            out = out+xp.stack(part)
        return out


def _amplitude_response(pair, b, b1, foo, fvv, doo, dvv, y):
    """Add the first-order densities and three-index density of one spin pair.

    b1, foo and fvv are the first-order integrals [i, a, Q] and Fock blocks.
    """
    xp, s, r = pair.xp, pair.s, pair.r
    no, nv, mo, mv = pair.shape
    naux = b[s].shape[2]
    fac = 2. if s == r else 1.
    t = pair.t

    def flat(x):
        return x.reshape(-1, naux)

    aoo, avv = xp.zeros_like(foo[s]), xp.zeros_like(fvv[s])
    boo, bvv = xp.zeros_like(foo[r]), xp.zeros_like(fvv[r])
    for p, q in pair.blocks(1):
        n, tb = q-p, t[p:q]
        k = flat(b1[s][p:q]) @ flat(b[r]).T + flat(b[s][p:q]) @ flat(b1[r]).T
        k = k.reshape(tb.shape)
        k += (foo[s][p:q] @ t.reshape(no, -1)).reshape(tb.shape)
        k += xp.matmul(fvv[s], tb.reshape(n, nv, -1)).reshape(tb.shape)
        k += xp.matmul(foo[r], tb)
        k -= tb @ fvv[r]
        k = pair.tilde(k/pair.gap(p, q))
        tt = pair.tilde(tb)
        y[s][p:q] += 2*fac*(k.reshape(-1, mo*mv) @ flat(b[r])
                            - tt.reshape(-1, mo*mv) @ flat(b1[r])).reshape(n, nv, naux)
        aoo[:, p:q] += t.reshape(no, -1) @ k.reshape(n, -1).T
        for u, x in zip(k, tb):
            avv += u.reshape(nv, -1) @ x.reshape(nv, -1).T
        if s != r:
            y[r] += 2*(k.reshape(-1, mo*mv).T @ flat(b[s][p:q])
                       - tt.reshape(-1, mo*mv).T @ flat(b1[s][p:q])).reshape(mo, mv, naux)
            for u, x in zip(k, tb):
                boo += xp.tensordot(x, u, axes=((0, 2), (0, 2)))
                bvv += u.reshape(-1, mv).T @ x.reshape(-1, mv)
    doo[s] -= fac*(aoo-aoo.T)
    dvv[s] += fac*(avv-avv.T)
    if s != r:
        doo[r] -= boo-boo.T
        dvv[r] += bvv-bvv.T


def _static_response(mf, xp, kind, f1, tol, max_cycle):
    """SCF response to imaginary one-body operators f1[spin, n] in a fixed basis."""
    from ._polar_response import _orbitals

    tau = None
    if kind == 'MGGA':
        from ._london_tau import LondonTau
        tau = LondonTau(mf, xp)
    orbitals = _orbitals(mf, xp)
    co, cv, _, _, fac = orbitals
    kernel = nmr.magnetic_kernel(mf, tau)
    u, induced, residual = _coupled(mf, orbitals, [v.T @ f @ o for o, v, f in zip(co, cv, f1)],
                                    xp, tol, max_cycle, odd=True, kernel=kernel)
    return SimpleNamespace(u=u, f1=f1, s1=None, induced=induced, kernel=kernel,
                           d1=[v @ a @ o.T*fac for o, v, a in zip(co, cv, u)], residual=residual)


def _response(st, r2, fitted, first, rsh):
    """First-order relaxed correlation density [spin, n, i, j] in the AO basis."""
    xp, mo, cv, act, fro, e = st.xp, st.mo, st.cv, st.act, st.fro, st.e
    spins, nocc, fac = st.spins, st.nocc, st.fac
    nf = len(first.u[0])
    london = first.s1 is not None

    # orbitals C (1 + i u) with vanishing first-order ai and frozen-active Fock elements
    us, fs = [], []
    for s in spins:
        n, a, f = nocc[s], act[s], fro[s]
        h = mo[s].T @ (first.f1[s]+first.induced[s]) @ mo[s]
        ovlp = mo[s].T @ first.s1 @ mo[s] if london else xp.zeros_like(h)
        u = -.5*ovlp
        u[:, n:, :n] = first.u[s]
        u[:, :n, n:] = (first.u[s]+ovlp[:, n:, :n]).swapaxes(1, 2)
        if len(f) and len(a):
            gap = e[s][f][:, None]-e[s][a]
            fa = np.ix_(range(nf), f, a)
            x = (ovlp[fa]*e[s][a]-h[fa])/gap
            u[fa] = x
            u[np.ix_(range(nf), a, f)] = (x+ovlp[fa]).swapaxes(1, 2)
        phi = h+(e[s][:, None]-e[s])*u-ovlp*e[s]
        us.append(u)
        fs.append(phi)

    # three-index integrals [n, i, a, Q]
    b1 = []
    for s in spins:
        n, a = nocc[s], act[s]
        d = 0.
        if london:
            d = fitted.derivative(cv[s], mo[s][:, a], r2.b[s].transpose(1, 0, 2))
            d = d.transpose(0, 2, 1, 3)
        x = xp.stack([fitted(mo[s] @ u[:, a], cv[s]) for u in us[s]])
        for i in range(nf):
            x[i] -= xp.matmul(us[s][i][:, n:].T, r2.half[s])
        b1.append(x+d)

    # amplitudes, internal blocks of the density and three-index density
    ps, ys = [xp.zeros_like(u) for u in us], [xp.zeros_like(x) for x in b1]
    for i in range(nf):
        y = [ys[s][i] for s in spins]
        doo = [xp.zeros((len(a),)*2) for a in act]
        dvv = [xp.zeros((v.shape[1],)*2) for v in cv]
        for pair in r2.pairs:
            _amplitude_response(pair, r2.b, [x[i] for x in b1],
                                [fs[s][i][np.ix_(act[s], act[s])] for s in spins],
                                [fs[s][i][nocc[s]:, nocc[s]:] for s in spins], doo, dvv, y)
        for s in spins:
            ps[s][i][np.ix_(act[s], act[s])] = doo[s]
            ps[s][i][nocc[s]:, nocc[s]:] = dvv[s]
    del b1

    # derivative of the orbital gradient of the MP2 functional, half of ai + ia
    rhs = []
    for s in spins:
        n, a, f, c, u = nocc[s], act[s], fro[s], mo[s], us[s]
        g = r2.gamma[s] @ fitted.factor.T
        m = -xp.matmul(u.swapaxes(1, 2), r2.grad[s])
        g0 = xp.tensordot(cv[s], g, axes=(1, 1))
        w = [xp.tensordot(c @ x[:, n:], g, axes=(1, 1))
             + xp.tensordot(cv[s], y @ fitted.factor.T, axes=(1, 1)) for x, y in zip(u, ys[s])]
        m[:, :, a] += c.T @ fitted.contract(w, g0 if london else None)
        g0 = xp.tensordot(c[:, a], g, axes=(1, 0))
        w = [xp.tensordot(c @ x[:, a], g, axes=(1, 0))
             - xp.tensordot(c[:, a], y @ fitted.factor.T, axes=(1, 0)) for x, y in zip(u, ys[s])]
        m[:, :, n:] += c.T @ fitted.contract(w, g0 if london else None)
        w = g0 = None
        if len(f):
            for i in range(nf):
                x = .5*m[i][np.ix_(f, a)]+_comm(fs[s][i], r2.dm[s])[np.ix_(f, a)]
                x /= e[s][a]-e[s][f][:, None]
                ps[s][i][np.ix_(f, a)] = x
                ps[s][i][np.ix_(a, f)] = -x.T
        rhs.append(.5*(m[:, n:, :n]+m[:, :n, n:].swapaxes(1, 2)))
    del ys

    # response potential of the relaxed density in the field
    dm = xp.stack([c @ d @ c.T for c, d in zip(mo, r2.dm)])

    def moving(u, p, c, d):
        x = u @ d
        return c @ (p+x-x.swapaxes(1, 2)) @ c.T
    p1 = xp.stack([moving(*x) for x in zip(us, ps, mo, r2.dm)])
    g1 = xp.asarray(first.kernel(p1[0]))[None] if st.restricted else xp.asarray(first.kernel(p1))
    if london:
        g1 = g1+_london_potential(st, dm, rsh)
    if st.kind == 'MGGA' or (london and st.kind != 'HF'):
        from ._london_tau import LondonTau
        d1 = xp.stack([d-d.swapaxes(1, 2) for d in first.d1])
        g1 = g1+LondonTau(st.mf, xp).kernel(dm, d1, london)
    for s, g0 in enumerate(st.potential(r2.dm)):
        n, u = nocc[s], us[s]
        g = mo[s].T @ g1[s] @ mo[s] + g0 @ u - u.swapaxes(1, 2) @ g0
        rhs[s] = rhs[s]+fac*g[:, n:, :n]+_comm(fs[s], r2.dm[s])[:, n:, :n]
    z, _, residual = _coupled(st.mf, st.orbitals, rhs, xp, st.tol, st.max_cycle, odd=True,
                              kernel=first.kernel)
    for s, x in enumerate(z):
        n = nocc[s]
        ps[s][:, n:, :n], ps[s][:, :n, n:] = x, -x.swapaxes(1, 2)
    return xp.stack([moving(*x) for x in zip(us, ps, mo, r2.dm)]), residual


def _london_potential(st, dm, rsh):
    """London derivative of the Coulomb and exchange matrices of a density."""
    from ._vcd import _jk

    if getattr(st.mf, 'with_df', None) is not None:
        from ._london_df import potential
        return potential(st.mf, dm, rsh, st.xp)
    omega, alpha, hyb = rsh
    fac = .5 if st.restricted else 1.
    j, k = _jk(st.mol, dm, hyb != 0, st.xp)
    g = st.xp.broadcast_to(j.sum(axis=0), j.shape).copy()
    if k is not None:
        g -= fac*hyb*k
    if omega and alpha != hyb:
        g -= fac*(alpha-hyb)*nmr.long_range_k(st.mol, dm, omega, st.xp)
    return g


def _setup(mf, options, tol, max_cycle):
    st = _polar_setup(mf, options, 2, tol, max_cycle)
    plain = st.mol.intor_symmetric('int1e_kin') + st.mol.intor_symmetric('int1e_nuc')
    if not np.allclose(host(st.mf.get_hcore()), plain, atol=1e-8, rtol=0):
        raise NotImplementedError('requires a nonrelativistic field-free core Hamiltonian')
    # The frozen/active block is already divided by the orbital gap in the
    # unperturbed density. Guard this before building either Z-vector.
    for e, f, a in zip(st.e, st.fro, st.act):
        if len(f) and len(a) and float(abs(e[f][:, None]-e[a]).min()) < 1e-3:
            raise ValueError('degenerate frozen and active occupied orbitals')
    return st


def _options(c_os, c_ss, frozen, auxbasis):
    return dict(c_os=c_os, c_ss=c_ss, frozen=frozen, auxbasis=auxbasis)


def _prepare(mf, options, tol, max_cycle, *, london=False, spin=False):
    """Orbitals, XC data and the unperturbed relaxed density."""
    st = _setup(mf, options, tol, max_cycle)
    if spin and (st.restricted or st.mol.spin < 1):
        raise ValueError('EPR parameters need a UHF or UKS reference with unpaired electrons')
    _, _, rsh, _ = nmr._prepare(st.mf, tol, max_cycle, london=london, allow_df=not spin)
    fitted = _London(st.mol, st.auxbasis, st.xp)
    return st, rsh, fitted, _relax(st, fitted)


def _density(st, r2):
    """Relaxed total or alpha/beta AO density matrices on the host, SCF part and correction."""
    dm0 = host(st.mf.make_rdm1())
    corr = np.array([host(c @ d @ c.T) for c, d in zip(st.mo, r2.dm)])
    return dm0, corr[0] if st.restricted else corr


def relaxed_density(mf, *, c_os=None, c_ss=None, frozen=None, auxbasis=None, tol=1e-10,
                    max_cycle=80):
    """Relaxed one-particle AO density matrix, total or (alpha, beta), as a host array.

    The options are those of :func:`electrolites.mp2_polar.polarizability`.
    """
    st = _setup(mf, _options(c_os, c_ss, frozen, auxbasis), tol, max_cycle)
    return sum(_density(st, _relax(st, _Fitted(st.mol, st.auxbasis, st.xp))))


def _field(st, rsh, origin):
    """Orbital Zeeman response about one origin, or in London orbitals."""
    from . import epr_response as epr

    if isinstance(origin, str):
        if origin == 'giao':
            return None, nmr._london_response(st.mf, st.xp, st.kind, rsh, st.tol,
                                               st.max_cycle, 4096)
        if origin == 'spin' and (st.restricted or not st.mol.spin):
            raise ValueError('the spin origin needs an unrestricted open shell')
    dm, spin = ((host(st.mf.make_rdm1()), None) if st.restricted else epr._densities(st.mf))
    point = epr._origin(st.mol, dm, spin, origin)
    with st.mol.with_common_orig(point):
        f = -.5*st.mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    first = _static_response(st.mf, st.xp, st.kind, st.xp.asarray(np.stack([f]*len(st.spins))),
                             st.tol, st.max_cycle)
    return point, first


def _expectation(mol, d0, d1, coords, origin, zeta=None):
    """Contract the same point or Gaussian operators against both densities."""
    from .mp2_shielding import _common_dia

    dia, para = [], []
    if zeta is None:
        zeta = np.zeros(len(coords))
    for r, width in zip(coords, zeta, strict=True):
        with mol.with_rinv_zeta(width):
            if origin is None:
                a, h = nmr._shielding_operators(mol, r)
            else:
                a = _common_dia(mol, r, origin)
                with mol.with_rinv_origin(r):
                    h = mol.intor_asymmetric('int1e_prinvxp', 3)
        dia.append(np.einsum('xyij,...ij->...xy', a, d0))
        para.append(2*np.einsum('...xji,yij->...xy', d1, h))
    return np.stack(dia, axis=-3)*nmr.PPM, np.stack(para, axis=-3)*nmr.PPM


def shielding(mf, atoms=None, *, points=None, origin='giao', c_os=None, c_ss=None,
              frozen=None, auxbasis=None, magnetization='point', tol=1e-10, max_cycle=80):
    """Orbital shielding tensors sigma[k, B, m] in ppm of MP2 or a double hybrid.

    mf is a converged conventional, RI-J or RI-JK SCF object, or a finished
    GPU4PySCF DF-MP2 or DoubleHybrid, which supplies the other settings.
    auxbasis is the correlation fit, independent of any SCF auxiliary basis.
    atoms are zero-based (default all). points are coordinates in bohr
    instead of atoms. Returns the total, its dia- and paramagnetic parts,
    the SCF part and the correlation part. Open-shell results are the orbital
    shielding without the temperature-dependent spin part.

    origin='giao' uses London orbitals. A common origin in bohr or the SCF
    'charge', 'spin' or 'nuclear' centre uses field-independent orbitals.
    This choice is origin-dependent at finite basis. The origin in the
    result is None for London orbitals.

    magnetization is 'point' (default), 'charge' for the nuclear charge
    model, or a positive Gaussian exponent in bohr**-2. A mapping uses
    atom indices, or point indices for free probes (no 'charge' option).
    """
    from ._mp2_nuclear_probe import exponents
    from ._nuclear_response import _origin
    from .mp2_shielding import _atoms

    london = isinstance(origin, str) and origin == 'giao'
    st, rsh, fitted, r2 = _prepare(mf, _options(c_os, c_ss, frozen, auxbasis), tol, max_cycle,
                                   london=london)
    mol = st.mol
    atoms, coords = nmr._points(mol, None if atoms is None else _atoms(atoms), points)
    if atoms is None:
        zeta = exponents(mol, magnetization, 'magnetization', points=coords)
    else:
        zeta = exponents(mol, magnetization, 'magnetization')[atoms]
    with _origin(mol):
        point, first = _field(st, rsh, origin)
        p1, residual = _response(st, r2, fitted, first, rsh)
        dm0, corr = _density(st, r2)
        if not st.restricted:
            dm0, corr = dm0.sum(axis=0), corr.sum(axis=0)
        d1 = np.stack((host(sum(first.d1)), .5*host(p1.sum(axis=0))))
        d, p = _expectation(mol, np.stack((dm0, corr)), d1, coords, point, zeta)
    dia, para = d.sum(axis=0), p.sum(axis=0)
    total = dia+para
    if not np.isfinite(total).all():
        raise RuntimeError('nonfinite shielding')
    return dict(atoms=atoms, coords=coords, total=total, dia=dia, para=para,
                magnetization_exponents=zeta, scf=d[0]+p[0], corr=d[1]+p[1],
                scf_dia=d[0], scf_para=p[0], corr_dia=d[1], corr_para=p[1],
                isotropic=np.trace(total, axis1=1, axis2=2)/3,
                e_corr=r2.e_corr, e_tot=float(st.mf.e_tot)+r2.e_corr,
                residual=max(first.residual, r2.residual, residual), origin=point,
                backend='cpu' if st.xp is np else 'gpu')


def efg(mf, atoms=None, *, c_os=None, c_ss=None, frozen=None, auxbasis=None, quad_moments=None,
        tol=1e-10, max_cycle=80):
    """Electric field gradients of the relaxed density, as :func:`electrolites.efg_hfc.efg`."""
    from . import efg_hfc

    st = _setup(mf, _options(c_os, c_ss, frozen, auxbasis), tol, max_cycle)
    dm = st.xp.asarray(sum(_density(st, _relax(st, _Fitted(st.mol, st.auxbasis, st.xp)))))
    return efg_hfc.efg(st.mf, atoms, dm=dm, quad_moments=quad_moments)


def _imaginary(st, rsh, r2, fitted, f1):
    """SCF and relaxed first-order density [spin, n, i, j] of f1 in a fixed basis."""
    first = _static_response(st.mf, st.xp, st.kind, st.xp.asarray(f1), st.tol, st.max_cycle)
    p1, residual = _response(st, r2, fitted, first, rsh)
    d = np.array([host(x-x.swapaxes(1, 2)) for x in first.d1])
    return d, d+host(p1), max(first.residual, r2.residual, residual)


def _check_mean_field(name):
    if name not in ('scf', 'relaxed'):
        raise ValueError("mean_field must be 'scf' or 'relaxed'")


def hyperfine(mf, atoms=None, *, soc='exact', mean_field='scf', c_os=None, c_ss=None,
              frozen=None, auxbasis=None, g_factors=None, g_factor=nist.G_ELECTRON, tol=1e-10, max_cycle=80):
    """Hyperfine tensors in MHz of UHF-MP2 or an open-shell double hybrid.

    Contact and dipolar terms use the relaxed spin density. soc selects the
    mean-field spin-orbit operator of :func:`g_tensor` for the second-order
    term, built from the 'scf' or 'relaxed' density (mean_field). None omits it.
    Returns the list of :func:`electrolites.efg_hfc.hfc`, extended by A_orb
    and the sum A_total. g_factor scales all terms.
    """
    from . import efg_hfc, epr_response

    _check_mean_field(mean_field)
    st, rsh, fitted, r2 = _prepare(mf, _options(c_os, c_ss, frozen, auxbasis), tol, max_cycle,
                                   spin=True)
    dm = st.xp.asarray(sum(_density(st, r2)))
    out = efg_hfc.hfc(st.mf, atoms, dm=dm, g_factors=g_factors)
    if g_factor != nist.G_ELECTRON:
        for r in out:
            for key in ('A_iso', 'A_dip', 'A'):
                r[key] *= g_factor/nist.G_ELECTRON
            r['principal_dip'] = np.linalg.eigvalsh(r['A_dip'])
    if soc is None:
        return out
    if soc == 'spin-resolved':
        raise NotImplementedError("soc='spin-resolved' for correlated densities")
    d = host(dm) if mean_field == 'relaxed' else host(st.mf.make_rdm1())
    z = epr_response._spin_orbit(st.mf, d[0]+d[1], d[0]-d[1], soc)
    _, d, residual = _imaginary(st, rsh, r2, fitted, .5*z)
    spin = .5*st.mol.spin
    orb = epr_response.orbital_hyperfine(st.mol, [r['atom'] for r in out], d.sum(axis=0), spin,
                                         [r['g_N'] for r in out], g_factor)
    for r, a in zip(out, orb):
        r['A_orb'], r['A_total'], r['residual'] = a, r['A']+a, residual
    return out


def hyperfine_gauge(mf, atoms=None, *, charges=None, g_factors=None, g_factor=nist.G_ELECTRON,
                    nquad=100, c_os=None, c_ss=None, frozen=None, auxbasis=None, tol=1e-10,
                    max_cycle=80):
    """Intersite one-electron gauge correction, A[spin, nucleus] in MHz.

    Contract the relaxed spin density with the fields of the remote nuclei.
    The singular target self term, two-electron terms and exchange response
    are omitted. The result is separate from :func:`hyperfine`. The default
    nuclear charges accompany one-electron SOC. Explicit charges select an
    effective-charge model. nquad sets the pair radial quadrature order.
    """
    from ._hfc_gauge import intersite
    st = _setup(mf, _options(c_os, c_ss, frozen, auxbasis), tol, max_cycle)
    if st.restricted or st.mol.spin < 1:
        raise ValueError('hyperfine couplings require an unrestricted open shell')
    r2 = _relax(st, _Fitted(st.mol, st.auxbasis, st.xp))
    dm = sum(_density(st, r2))
    return intersite(st.mol, dm[0]-dm[1], r2.residual, atoms, charges, g_factors, g_factor, nquad)


def g_tensor(mf, origin='giao', *, soc='exact', mean_field='scf', gauge_2e=True, c_os=None, c_ss=None,
             frozen=None, auxbasis=None, g_factor=nist.G_ELECTRON, tol=1e-10, max_cycle=80):
    """g matrix of UHF-MP2 or an open-shell double hybrid.

    The spin-orbit mean field is a one-electron operator built from the 'scf'
    or 'relaxed' density in the field (mean_field). All expectation values use
    relaxed densities. Arguments and result are those of
    :func:`electrolites.epr_response.g_tensor`, except for London orbitals as
    the default and the missing 'spin-resolved' operator. origin 'charge' and
    'spin' refer to the SCF density.
    """
    from . import epr_response as epr

    if soc == 'spin-resolved':
        raise NotImplementedError("soc='spin-resolved' for correlated densities")
    _check_mean_field(mean_field)
    london = isinstance(origin, str) and origin == 'giao'
    st, rsh, fitted, r2 = _prepare(mf, _options(c_os, c_ss, frozen, auxbasis), tol, max_cycle,
                                   london=london, spin=True)
    mol = st.mol
    corr = _density(st, r2)[1]
    dm, dms = epr._densities(st.mf)
    point, first = _field(st, rsh, origin)
    p1, residual = _response(st, r2, fitted, first, rsh)
    d0 = np.array([host(x-x.swapaxes(1, 2)) for x in first.d1])
    d = d0+host(p1)
    spin_density = dms+corr[0]-corr[1]
    if mean_field == 'relaxed':
        dm, d0 = dm+corr[0]+corr[1], d
    parts = epr._g_parts(st.mf, dm, dms, spin_density, d, d0, point, soc, gauge_2e)
    return epr._g_result(parts, .5*mol.spin, g_factor, point,
                         max(first.residual, residual, r2.residual))
