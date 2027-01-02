"""Analytic static dipole polarizability of density-fitted MP2 and double hybrids (D04).

The reference is a real RHF/RKS or UHF/UKS object of PySCF (CPU) or GPU4PySCF
(GPU). The second derivative follows the 2n+1 rule: first-order orbitals and
amplitudes for each field direction and one Z-vector, without second-order
CPHF. All quantities are in atomic units. See docs/M3_MP2_POLARIZABILITY.md.

    from electrolites import mp2_polar
    r = mp2_polar.polarizability(mf, auxbasis='def2-svp-ri', frozen=1)
    r['polarizability'], r['dipole'], r['e_corr']
"""
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np
from pyscf import df, lib

from ._nuclear_response import _coupled
from ._polar_response import _orbitals
from ._population import host
from .multipole import _kxc_term, _reference

__all__ = ['polarizability']

_WORDS = 2.5e8      # size of one amplitude batch in doubles


class _Fitted:
    """Fitted three-index integrals (pq|Q) V^-1/2 for any two orbital sets."""

    def __init__(self, mol, auxbasis, xp):
        self.xp = xp
        auxmol = df.addons.make_auxmol(mol, auxbasis or df.addons.make_auxbasis(mol, mp2fit=True))
        if xp is np:
            self.df = df.DF(mol, auxmol.basis)
            self.df.auxmol = auxmol
            self.df.build()
            self.naux = self.df.get_naoaux()
        else:
            from .dfmp2_grad import _RI
            self.ri = _RI(mol, auxmol)
            self.naux = self.ri.low.shape[1]

    def __call__(self, c1, c2):
        if not c1.shape[1] or not c2.shape[1]:
            return self.xp.empty((c1.shape[1], c2.shape[1], self.naux))
        if self.xp is not np:
            return self.ri.fit(self.ri.raw(c1, c2))[0]
        out = np.empty((c1.shape[1], c2.shape[1], self.naux))
        p = 0
        for eri in self.df.loop():
            eri = lib.unpack_tril(eri)
            out[:, :, p:p+len(eri)] = np.matmul(c1.T, eri @ c2).transpose(1, 2, 0)
            p += len(eri)
        return out


def _comm(a, b):
    return a @ b - b @ a


def _dot(a, b, xp):
    return float(xp.vdot(a, b))


def _frozen_masks(frozen, nocc):
    """Boolean mask of the frozen occupied orbitals of each spin."""
    if frozen is None:
        frozen = 0
    if isinstance(frozen, Integral) and not isinstance(frozen, bool):
        lists = [range(frozen)]*len(nocc)
        valid = frozen >= 0
    else:
        frozen = list(frozen)
        nested = len(frozen) == len(nocc) == 2 and all(np.ndim(f) == 1 for f in frozen)
        lists = [list(f) for f in frozen] if nested else [frozen]*len(nocc)
        valid = all(isinstance(i, (Integral, np.integer)) and i >= 0 for f in lists for i in f)
    if not valid or any(i >= n for f, n in zip(lists, nocc) for i in f):
        raise ValueError('frozen must be a number or list of occupied orbitals')
    masks = [np.isin(np.arange(n), list(f)) for f, n in zip(lists, nocc)]
    if all(m.all() for m in masks):
        raise ValueError('no active occupied orbitals')
    return masks


def _unpack(obj, options):
    """Reference and MP2 settings of a GPU4PySCF DF-MP2 or a DoubleHybrid."""
    if hasattr(obj, 'mp') and hasattr(obj, 'c_os'):
        if obj.mp is None:
            raise ValueError('run the double hybrid first')
        obj = obj.mp
    if not hasattr(obj, '_scf'):
        return obj, options
    if any(v is not None for v in options.values()):
        raise ValueError('settings come from the MP2 object')
    if not hasattr(obj, 'auxmol') or not hasattr(obj, 'get_frozen_mask'):
        raise ValueError('expected an SCF object, GPU4PySCF DF-MP2 or DoubleHybrid')
    mf = obj._scf
    masks = obj.get_frozen_mask()
    masks = [host(m) for m in masks] if np.ndim(host(mf.mo_occ)) == 2 else [host(masks)]
    occ = np.atleast_2d(host(mf.mo_occ))
    if any((~m[o == 0]).any() for m, o in zip(masks, occ)):
        raise NotImplementedError('frozen virtual orbitals')
    frozen = [np.flatnonzero(~m) for m in masks]
    return mf, dict(c_os=getattr(obj, 'ps', 1.), c_ss=getattr(obj, 'pt', 1.),
                    frozen=frozen if len(frozen) == 2 else frozen[0].tolist(),
                    auxbasis=obj.auxmol.basis)


class _Pair:
    """Amplitudes t[i,a,j,b] of one spin pair and their scaled partner t~.

    Every spin case has the Hylleraas functional 2<t~|K> - <t~|D t> with
    K = (ia|jb) and D the occupied minus virtual Fock operator.
    """

    def __init__(self, s, r, b, eo, ev, direct, exchange, xp):
        self.s, self.r, self.xp = s, r, xp
        self.direct, self.exchange = direct, exchange
        self.eo, self.ev = eo, ev
        no, nv, naux = b[s].shape
        self.shape = no, nv, *b[r].shape[:2]
        self.t = (b[s].reshape(-1, naux) @ b[r].reshape(-1, naux).T).reshape(self.shape)
        self.energy = 0.
        for i in range(no):
            k = self.t[i:i+1].copy()
            self.t[i:i+1] /= self.gap(i, i+1)
            self.energy += _dot(self.tilde(self.t[i:i+1]), k, xp)

    def gap(self, i, j):
        eo, ev, s, r = self.eo, self.ev, self.s, self.r
        return ((eo[s][i:j, None]-ev[s])[:, :, None, None]
                + (eo[r][:, None]-ev[r])[None, None])

    def tilde(self, t):
        if not self.exchange:
            return self.direct*t
        return self.direct*t-self.exchange*t.transpose(0, 3, 2, 1)

    def blocks(self, nfield=0):
        no, nv, mo, mv = self.shape
        size = max(1, int(_WORDS/(nv*mo*mv*(3+3*nfield))))
        return lib.prange(0, no, size)

    def densities(self, b, doo, dvv, gamma):
        """Add the unrelaxed density and the three-index density of 2<t~|K>."""
        xp, s, r = self.xp, self.s, self.r
        no, nv, mo, mv = self.shape
        naux = b[r].shape[2]
        fac = 2. if s == r else 1.
        for p, q in self.blocks():
            tt = self.tilde(self.t[p:q])
            doo[s][p:q] -= fac*(tt.reshape(q-p, -1) @ self.t.reshape(no, -1).T)
            gamma[s][p:q] += 2*fac*(tt.reshape(-1, mo*mv) @ b[r].reshape(-1, naux)
                                    ).reshape(q-p, nv, naux)
            if s != r:
                gamma[r] += 2*(tt.reshape(-1, mo*mv).T @ b[s][p:q].reshape(-1, naux)
                               ).reshape(mo, mv, naux)
            for x, y in zip(tt, self.t[p:q]):
                dvv[s] += fac*(x.reshape(nv, -1) @ y.reshape(nv, -1).T)
                if s != r:
                    doo[r] -= xp.tensordot(x, y, axes=((0, 2), (0, 2)))
                    dvv[r] += x.reshape(-1, mv).T @ y.reshape(-1, mv)

    def second(self, b, b1, foo, fvv):
        """Second derivative at fixed second-order orbitals: 2<t~1|K1-D1 t>
        and the product of two first-order three-index integrals."""
        xp, s, r = self.xp, self.s, self.r
        no, nv, mo, mv = self.shape
        naux = b[s].shape[2]
        nf = len(b1[s])
        out = np.zeros((nf, nf))

        def flat(x):
            return x.reshape(-1, naux)

        for p, q in self.blocks(nf):
            n, tb = q-p, self.t[p:q]
            tt = self.tilde(tb).reshape(-1, mo*mv)
            half = [tt @ flat(b1[r][y]) for y in range(nf)]
            m = np.array([[_dot(flat(b1[s][x][p:q]), half[y], xp) for y in range(nf)]
                          for x in range(nf)])
            out += 2*(m+m.T)
            w, t1 = [], []
            for x in range(nf):
                k = flat(b1[s][x][p:q]) @ flat(b[r]).T + flat(b[s][p:q]) @ flat(b1[r][x]).T
                k = k.reshape(tb.shape)
                k -= (foo[s][x][p:q] @ self.t.reshape(no, -1)).reshape(tb.shape)
                k += xp.matmul(fvv[s][x], tb.reshape(n, nv, -1)).reshape(tb.shape)
                k -= xp.matmul(foo[r][x], tb)
                k += tb @ fvv[r][x]
                w.append(k)
                t1.append(self.tilde(k/self.gap(p, q)))
            out += 2*np.array([[_dot(t1[x], w[y], xp) for y in range(nf)] for x in range(nf)])
        return out


def _check_orbitals(mf, xp):
    """Largest deviation of the MO Fock matrix from the orbital energies."""
    from ._hf1e import stationary_fock

    f = stationary_fock(mf, xp, dm=mf.make_rdm1())
    c, e = xp.asarray(mf.mo_coeff), xp.asarray(mf.mo_energy)
    if c.ndim == 2:
        f, c, e = f[None], c[None], e[None]
    return max(float(abs(o.T @ a @ o-xp.diag(w)).max()) for a, o, w in zip(f, c, e))


def _setup(mf, options, order, tol, max_cycle, *, electric_dipole=False):
    """Validated reference and its orbitals, occupied ones first, with frozen core and scaling.

    order is the highest XC derivative that the property needs.
    """
    mf, options = _unpack(mf, options)
    scale = [1. if options[k] is None else options[k] for k in ('c_os', 'c_ss')]
    if any(isinstance(c, bool) or not isinstance(c, Real) or not np.isfinite(c) for c in scale):
        raise ValueError('scale factors must be finite real numbers')
    c_os, c_ss = scale
    # A fixed scalar ECP contributes to h0 and its orbitals, but has no
    # electric-field derivative in the length gauge. Other operators using
    # this setup must separately establish their ECP coupling.
    valence = electric_dipole and len(mf.mol._ecpbas) > 0
    if valence and mf.mol.has_ecp_soc():
        raise NotImplementedError('spin-orbit ECP channels require a spinor treatment')
    xp = _reference(mf, tol, max_cycle, allow_ecp=valence)
    kind = mf._numint._xc_type(mf.xc) if hasattr(mf, 'xc') else 'HF'
    if kind != 'HF':
        from pyscf.dft import libxc
        if kind not in ('LDA', 'GGA', 'MGGA') or (kind == 'MGGA' and libxc.needs_laplacian(mf.xc)):
            raise NotImplementedError('requires density, gradient and tau only')
        mf._numint.libxc.test_deriv_order(mf.xc, order, raise_error=True)
    if kind == 'MGGA' and c_os:
        from ._paired_tau import check
        check(mf)
    noncanonical = _check_orbitals(mf, xp)
    if noncanonical > 1e-5:
        raise ValueError(f'SCF orbitals not converged or canonical ({noncanonical:.1e} Eh)')

    mol = mf.mol
    orbitals = _orbitals(mf, xp)
    co, cv, _, restricted, fac = orbitals
    spins = range(len(co))
    nocc = [o.shape[1] for o in co]
    nmo = [o.shape[1]+v.shape[1] for o, v in zip(co, cv)]
    masks = _frozen_masks(options['frozen'], nocc)
    act = [np.flatnonzero(~m) for m in masks]
    fro = [np.flatnonzero(m) for m in masks]
    # occupied orbitals first
    mo = [xp.hstack(x) for x in zip(co, cv)]
    occ, energy = np.atleast_2d(host(mf.mo_occ)), np.atleast_2d(host(mf.mo_energy))
    e = [xp.asarray(np.r_[w[o > 0], w[o == 0]]) for w, o in zip(energy, occ)]
    ev = [w[n:] for w, n in zip(e, nocc)]
    ea = [w[:n][a] for w, n, a in zip(e, nocc, act)]
    kernel = mf.gen_response(hermi=1)

    def potential(dms):
        """Response of the MO Fock matrices to MO densities."""
        d = xp.stack([c @ x @ c.T for c, x in zip(mo, dms)])
        g = xp.asarray(kernel(d[0]))[None] if restricted else xp.asarray(kernel(d))
        return [c.T @ x @ c for c, x in zip(mo, g)]

    return SimpleNamespace(
        mf=mf, mol=mol, xp=xp, kind=kind, orbitals=orbitals, co=co, cv=cv,
        restricted=restricted, fac=fac, spins=spins, nocc=nocc, nmo=nmo, act=act, fro=fro,
        mo=mo, e=e, ev=ev, ea=ea, potential=potential, c_os=c_os, c_ss=c_ss,
        auxbasis=options['auxbasis'], tol=tol, max_cycle=max_cycle)


def _relax(st, fitted, *, z_solver=None):
    """Amplitudes, three-index density, orbital derivative and relaxed density."""
    xp, mo, act, fro, nocc, nmo = st.xp, st.mo, st.act, st.fro, st.nocc, st.nmo
    e, ea, ev, cv, spins, fac = st.e, st.ea, st.ev, st.cv, st.spins, st.fac
    c_os, c_ss = st.c_os, st.c_ss
    # amplitudes and unrelaxed densities
    ca = [c[:, a] for c, a in zip(mo, act)]
    half = [fitted(o, c) for o, c in zip(ca, mo)]
    b = [xp.ascontiguousarray(x[:, n:]) for x, n in zip(half, nocc)]
    if st.restricted:
        cases = [(0, 0, c_os+c_ss, c_ss)]
    else:
        cases = [(0, 1, c_os, 0.), (0, 0, .5*c_ss, .5*c_ss), (1, 1, .5*c_ss, .5*c_ss)]
    pairs = [_Pair(i, j, b, ea, ev, d, x, xp) for i, j, d, x in cases
             if (d or x) and min(b[i].size, b[j].size)]
    doo = [xp.zeros((len(a),)*2) for a in act]
    dvv = [xp.zeros((len(w),)*2) for w in ev]
    gamma = [xp.zeros_like(x) for x in b]
    for pair in pairs:
        pair.densities(b, doo, dvv, gamma)
    e_corr = sum(pair.energy for pair in pairs)

    # orbital derivative: dE = sum_rq X[r,q] grad[r,q] at a fixed Fock matrix
    dm, grad = [], []
    for s in spins:
        n, a, f = nocc[s], act[s], fro[s]
        m = xp.zeros((nmo[s],)*2)
        nv, naux = gamma[s].shape[1:]
        for p in range(len(a)):
            m[:, n:] += half[s][p] @ gamma[s][p].T
        size = max(1, int(_WORDS/(nmo[s]*naux)))
        for p, q in lib.prange(0, nv, size):
            v = fitted(mo[s], cv[s][:, p:q])
            g = gamma[s][:, p:q].reshape(len(a), (q-p)*naux)
            m[:, a] += v.reshape(nmo[s], (q-p)*naux) @ g.T
        d = xp.zeros_like(m)
        d[np.ix_(a, a)] = .5*(doo[s]+doo[s].T)
        d[n:, n:] = .5*(dvv[s]+dvv[s].T)
        if len(f):
            z = .5*m[np.ix_(f, a)]/(ea[s]-e[s][f][:, None])
            d[np.ix_(f, a)], d[np.ix_(a, f)] = z, z.T
        dm.append(d)
        grad.append(m)

    # Z-vector and relaxed correlation density
    rhs = [(.5*(m[n:, :n]-m[:n, n:].T)+fac*g[n:, :n])[None]
           for m, g, n in zip(grad, st.potential(dm), nocc)]
    if z_solver is None:
        z, _, z_residual = _coupled(st.mf, st.orbitals, rhs, xp, st.tol, st.max_cycle)
    else:
        # Dynamic MP2 can reuse the even TDHF block for this static equation.
        z, z_residual = z_solver(st, rhs)
    for d, x, n in zip(dm, z, nocc):
        d[n:, :n], d[:n, n:] = x[0], x[0].T
    return SimpleNamespace(half=half, b=b, pairs=pairs, gamma=gamma, grad=grad, dm=dm,
                           e_corr=e_corr, residual=z_residual)


def polarizability(mf, *, c_os=None, c_ss=None, frozen=None, auxbasis=None, tol=1e-10,
                   max_cycle=80, freq=None):
    """Static polarizability and dipole of E(SCF) + c_os E_os + c_ss E_ss.

    mf is a converged SCF object. A GPU4PySCF DF-MP2 or DoubleHybrid can be
    given instead and then supplies all settings. frozen counts or lists
    frozen occupied orbitals (a pair of lists for two spins). The default
    scale factors are 1 and the default auxiliary basis is that of PySCF.
    Returns a dictionary of host arrays. The correlation parts are separate.
    Supplying freq selects the dynamic MP2 or adiabatic double-hybrid
    implementation, including the zero-frequency limit. A bare KS object
    then needs both scale factors. See mp2_dynamic and dh_dynamic.
    Scalar molecular ECPs describe explicit electrons and fixed ion cores.
    Frozen indices refer to the explicit occupied orbitals.
    """
    if freq is not None:
        if hasattr(getattr(mf, '_scf', mf), 'xc'):
            from . import dh_dynamic as dynamic
        else:
            from . import mp2_dynamic as dynamic
        return dynamic.polarizability(mf, freq, c_os=c_os, c_ss=c_ss, frozen=frozen,
                                      auxbasis=auxbasis, tol=tol, max_cycle=max_cycle)
    options = dict(c_os=c_os, c_ss=c_ss, frozen=frozen, auxbasis=auxbasis)
    st = _setup(mf, options, 3, tol, max_cycle, electric_dipole=True)
    mf, mol, xp, kind, orbitals = st.mf, st.mol, st.xp, st.kind, st.orbitals
    co, cv, restricted, fac, spins = st.co, st.cv, st.restricted, st.fac, st.spins
    nocc, act, fro, mo, e, ea = st.nocc, st.act, st.fro, st.mo, st.e, st.ea
    nmo, potential = st.nmo, st.potential

    # first-order orbitals C (1 + X), Fock matrices and densities
    with mol.with_common_orig((0, 0, 0)):
        r = xp.asarray(mol.intor_symmetric('int1e_r', comp=3))
    u, induced, residual = _coupled(mf, orbitals, [v.T @ r @ o for o, v in zip(co, cv)],
                                    xp, tol, max_cycle)
    x1, h1, f1, occupation = [], [], [], []
    for s in spins:
        n, a, f = nocc[s], act[s], fro[s]
        h = mo[s].T @ (r+induced[s]) @ mo[s]
        x = xp.zeros_like(h)
        x[:, n:, :n] = u[s]
        if len(f):
            gap = e[s][f][:, None]-ea[s]
            if float(abs(gap).min()) < 1e-3:
                raise ValueError('degenerate frozen and active occupied orbitals')
            ix = np.ix_(range(3), f, a)
            x[ix] = -h[ix]/gap
            x -= x.swapaxes(1, 2)
        else:
            x[:, :n, n:] = -u[s].swapaxes(1, 2)
        x1.append(x)
        h1.append(h)
        f1.append(h+(e[s][:, None]-e[s])*x)
        occupation.append(xp.diag(xp.asarray(np.arange(nmo[s]) < n, dtype=float)))
    alpha_scf = np.zeros((3, 3))
    for s in spins:
        h = (cv[s].T @ r @ co[s]).reshape(3, -1)
        alpha_scf -= 2*fac*host(h @ u[s].reshape(3, -1).T)

    fitted = _Fitted(mol, st.auxbasis, xp)
    r2 = _relax(st, fitted)
    half, b, pairs, gamma, grad = r2.half, r2.b, r2.pairs, r2.gamma, r2.grad
    dm, e_corr, z_residual = r2.dm, r2.e_corr, r2.residual

    # second derivative at fixed second-order parameters
    g = potential(dm)
    e2 = np.zeros((3, 3))
    b1 = []
    for s in spins:
        n, x, f0 = nocc[s], x1[s], xp.diag(e[s])
        first = [fitted(mo[s] @ x[i][:, act[s]], mo[s]) for i in range(3)]
        b1.append([first[i][:, n:]+xp.matmul(x[i][:, n:].T, half[s]) for i in range(3)])
        dn = [_comm(x[i], occupation[s]) for i in range(3)]
        df0 = [_comm(f0, x[i]) for i in range(3)]
        cross = [xp.einsum('irP,iaP->ra', first[i], gamma[s], optimize=True) for i in range(3)]
        for i in range(3):
            for j in range(3):
                # U = 1 + X + X^2/2 acting on both three-index orbital indices
                u2 = .5*(x[i] @ x[j]+x[j] @ x[i])
                e2[i, j] += _dot(u2, grad[s], xp)
                e2[i, j] += _dot(x[j][:, n:], cross[i], xp)+_dot(x[i][:, n:], cross[j], xp)
                f2 = _comm(h1[s][i], x[j])+_comm(h1[s][j], x[i])
                f2 += .5*(_comm(df0[i], x[j])+_comm(df0[j], x[i]))
                e2[i, j] += _dot(dm[s], f2, xp)
                e2[i, j] -= .5*fac*_dot(g[s], _comm(dn[i], x[j])+_comm(dn[j], x[i]), xp)
        first = cross = None
    half = gamma = r2.half = r2.gamma = None
    foo = [f[(slice(None),)+np.ix_(a, a)] for f, a in zip(f1, act)]
    fvv = [f[:, n:, n:] for f, n in zip(f1, nocc)]
    for pair in pairs:
        e2 += pair.second(b, b1, foo, fvv)
    dm_ao = [c @ d @ c.T for c, d in zip(mo, dm)]
    if kind != 'HF':
        dms = []
        for s in spins:
            d = fac*(cv[s] @ u[s] @ co[s].T)
            dms.append(xp.concatenate((d+d.swapaxes(1, 2), dm_ao[s][None])))
        e2 += host(_kxc_term(mf, dict(restricted=restricted, dms=dms), kind, xp, 4096))[:3, :3, 3]

    charges, coords = mol.atom_charges(), mol.atom_coords()
    ref = xp.asarray(mf.make_rdm1())
    ref = ref if restricted else ref.sum(axis=0)
    dipole = charges @ coords-host(xp.einsum('xij,ij->x', r, ref))
    dipole_corr = -host(xp.einsum('xij,ij->x', r, sum(dm_ao)))
    alpha = alpha_scf-e2
    if not np.isfinite(alpha).all():
        raise RuntimeError('nonfinite polarizability')
    return dict(polarizability=alpha, scf_polarizability=alpha_scf, corr_polarizability=-e2,
                dipole=dipole+dipole_corr, scf_dipole=dipole, corr_dipole=dipole_corr,
                e_corr=e_corr, e_tot=float(mf.e_tot)+e_corr,
                corr_dm=host(dm_ao[0]) if restricted else host(dm_ao),
                residual=max(residual, z_residual), backend='cpu' if xp is np else 'gpu')
