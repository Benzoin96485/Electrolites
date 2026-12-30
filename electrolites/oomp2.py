"""Regularized DF-MP2 with fixed or optimized RHF, high-spin ROHF and UHF orbitals.

With D = e_a + e_b - e_i - e_j the doubles energy is

    E2 = -1/4 sum_ijab |<ij||ab>|^2 r(D) / D

    r = 1                          MP2
    r = (1 - exp(-kappa D))^2      kappa
    r = 1 - exp(-sigma D)          sigma
    r = 1 - exp(-sigma2 D^2)       sigma2

with separate factors for opposite and same spins. Fixed-orbital ROHF adds
undamped semicanonical singles (docs/M3_REGMP2_ROHF.md). ``OOMP2`` makes
E_HF[C] + E2[C] stationary with respect to all orbital rotations. The
derivative of r with respect to the Fock matrix is included. The equations
are in ``docs/M3_OOMP2.md``.

    from electrolites.oomp2 import MP2, OOMP2
    mp = MP2(mf, auxbasis='def2-svp-ri', kappa=1.1).run()
    mp.make_rdm1(), mp.dipole(), mp.gradient()
    oo = OOMP2(mf, auxbasis='def2-svp-ri', kappa=1.45).run()
    oo.e_tot, oo.dipole(), oo.gradient()

PySCF references run on the CPU. GPU4PySCF references use the integral and
derivative kernels of ``dfmp2_grad``.
"""
from numbers import Integral, Real

import numpy as np
import scipy.linalg
from pyscf import ao2mo, df, lib

from ._population import array_module, host

__all__ = ['MP2', 'OOMP2']


# ------------------------------------------------------------- regularizers
class _Regularizer:
    """r(D) = sum_c w_c exp(-c D), or the Gaussian ``sigma2`` form."""

    def __init__(self, kappa=None, sigma=None, sigma2=None):
        given = {k: v for k, v in dict(kappa=kappa, sigma=sigma, sigma2=sigma2).items()
                 if v is not None}
        if len(given) > 1:
            raise ValueError('choose one of kappa, sigma and sigma2')
        self.kind, self.value = next(iter(given.items()), (None, None))
        if self.kind and (isinstance(self.value, bool) or not isinstance(self.value, Real)
                          or not np.isfinite(self.value) or self.value <= 0):
            raise ValueError(f'{self.kind} must be positive and finite')
        # nonzero exponents and their weights
        v = self.value
        self.terms = {'kappa': [(v, -2.), (2*v if v else 0, 1.)],
                      'sigma': [(v, -1.)]}.get(self.kind, [])

    def __call__(self, xp, d):
        if self.kind == 'kappa':
            return xp.expm1(-self.value*d)**2
        if self.kind == 'sigma':
            return -xp.expm1(-self.value*d)
        if self.kind == 'sigma2':
            return -xp.expm1(-self.value*d*d)
        return xp.ones_like(d)


def _phi(xp, c, h):
    """expm1(-c h)/h for h >= 0, with the limit -c."""
    x = xp.where(h > 0, h, 1.)
    return xp.where(h > 0, xp.expm1(-c*x)/x, -c)


def _one_body(xp, reg, k, d, h, gram):
    """Contraction of K K with the divided difference f[D1, D2], f = -r(D)/D.

    D2 - D1 = h depends only on the two free indices, so that

        f[D1, D2] = (r(D1)/D1 - sum_c w_c expm1(-c h)/h exp(-c D1)) / D2

    needs one matrix product per exponential. Only h >= 0 is used, where every
    factor is bounded. The other half follows from the symmetry."""
    u = k/d
    m = gram(reg(xp, d)*u, u)
    h = xp.maximum(h, 0.) + 0.
    for c, w in reg.terms:
        m = m - w*_phi(xp, c, h)*gram(xp.exp(-c*d)*k, u)
    return m


def _gaussian_body(xp, sigma, k, d, *, budget=1 << 20):
    """Contract f[D1, D2] for sigma^2 without a full rank-five array.

    The shift in D^2 also depends on the contracted indices. For a <= b
    use (exp(-sigma b^2)-exp(-sigma a^2))/(b-a) =
    exp(-sigma a^2) (a+b) phi(sigma, b^2-a^2), including equality.
    """
    n, m = k.shape
    out = xp.zeros((n, n), dtype=k.dtype)
    rows = max(1, min(n, budget // (n*min(m, 64))))
    width = max(1, budget // (rows*n))
    for i, j in lib.prange(0, n, rows):
        for p, q in lib.prange(0, m, width):
            x, y = d[i:j, None, p:q], d[None, :, p:q]
            a, b = xp.minimum(x, y), xp.maximum(x, y)
            z = -sigma*a*a
            phi = _phi(xp, sigma, (b-a)*(b+a))
            div = (-xp.expm1(z)/a + xp.exp(z)*(a+b)*phi)/b
            out[i:j] += xp.einsum('ip,jp,ijp->ij', k[i:j, p:q], k[:, p:q], div)
    return out


def _pair_terms(xp, reg, bk, ek, ec, b, eo, ev, scale, same, blk, density=True):
    """One spin pair (kc|ia). Return the energy and, for spin (i, a), the
    derivatives with respect to F_ij, F_ab and B[i, a, Q]."""
    nk, nc, nq = bk.shape
    no, nv = b.shape[:2]
    poo, pvv, gam = xp.zeros((no, no)), xp.zeros((nv, nv)), xp.zeros((no*nv, nq))
    e = 0.
    if min(nk, nc, no, nv) == 0:
        return e, poo, pvv, gam.reshape(b.shape)
    part = scale*(.5 if same else 1.)
    ho = eo[:, None] - eo                       # D_j - D_i
    hv = ev - ev[:, None]                       # D_b - D_a

    def occ(x, y):
        x, y = (z.transpose(1, 0, 2).reshape(no, -1) for z in (x, y))
        return x @ y.T

    def vir(x, y):
        return x.reshape(-1, nv).T @ y.reshape(-1, nv)

    flat = b.reshape(no*nv, nq)
    for k0, k1 in lib.prange(0, nk, blk):
        bb = bk[k0:k1].reshape(-1, nq)
        k = (bb @ flat.T).reshape(k1-k0, nc, no, nv)
        if same:
            k = k - k.transpose(0, 3, 2, 1)
        d = (ec[:, None, None] + ev) - (ek[k0:k1, None, None, None] + eo[:, None])
        if float(d.min()) <= 1e-8:
            raise RuntimeError('nonpositive MP2 denominator: the semicanonical '
                               'occupied and virtual levels overlap')
        t = -k*reg(xp, d)/d
        e += .5*part*float(xp.vdot(t, k)) if same else scale*float(xp.vdot(t, k))
        if not density:
            continue
        gam += 2*scale*(t.reshape(-1, no*nv).T @ bb)
        t = None
        k, d = k.reshape(-1, no, nv), d.reshape(-1, no, nv)
        if reg.kind == 'sigma2':
            ko, do = (z.transpose(1, 0, 2).reshape(no, -1) for z in (k, d))
            poo -= part*_gaussian_body(xp, reg.value, ko, do)
            kv, dv = (z.reshape(-1, nv).T for z in (k, d))
            pvv += part*_gaussian_body(xp, reg.value, kv, dv)
        else:
            poo -= part*_one_body(xp, reg, k, d, ho, occ)
            pvv += part*_one_body(xp, reg, k, d, hv, vir)
    poo = xp.where(ho >= 0, poo, poo.T)
    pvv = xp.where(hv >= 0, pvv, pvv.T)
    return e, poo, pvv, gam.reshape(b.shape)


# ------------------------------------------------------ three-index integrals
class _CPUIntegrals:
    """Fitted integrals B = (mn|P) T with T T^T = (P|Q)^-1."""

    def __init__(self, mol, auxmol, max_memory):
        self.mol, self.auxmol = mol, auxmol
        nao, naux = mol.nao, auxmol.nao
        need = 2*naux*nao*(nao+1)//2*8/1e6
        if need > max_memory:
            raise MemoryError(f'the fitted integrals need {need:.0f} MB; raise max_memory')
        self.max_memory = max_memory
        j2c = auxmol.intor('int2c2e', hermi=1)
        try:
            low = scipy.linalg.cholesky(j2c, lower=True)
            self.t = scipy.linalg.solve_triangular(low, np.eye(naux), lower=True).T
        except scipy.linalg.LinAlgError:
            w, v = scipy.linalg.eigh(j2c)
            keep = w > df.incore.LINEAR_DEP_THR
            self.t = v[:, keep]/np.sqrt(w[keep])
        raw = df.incore.aux_e2(mol, auxmol, 'int3c2e', aosym='s2ij')
        self.cderi = np.asarray(self.t.T @ raw.T, order='C')        # (Q, mn)

    def block(self, size):
        """Number of first indices for arrays with ``size`` elements each."""
        return max(1, int(.5*max(self.max_memory-lib.current_memory()[0], 200)*1e6/8/6
                          / max(size, 1)))

    def ov(self, co, cv):
        no, nv = co.shape[1], cv.shape[1]
        nq = len(self.cderi)
        if no*nv == 0:
            return np.zeros((no, nv, nq))
        mo = np.asarray(np.hstack((co, cv)), order='F')
        b = ao2mo._ao2mo.nr_e2(self.cderi, mo, (0, no, no, no+nv), aosym='s2')
        return b.T.reshape(no, nv, nq)

    def yz(self, c, co, cv, gam):
        """sum_aQ (pa|Q) Gam[i,a,Q] and sum_iQ (ip|Q) Gam[i,a,Q]."""
        nao = c.shape[0]
        no, nv, nq = gam.shape
        y, z = np.zeros((nao, no)), np.zeros((nao, nv))
        if no*nv == 0:
            return c.T @ y, c.T @ z
        blk = max(1, min(nq, self.block(nao*nao)))
        for q0, q1 in lib.prange(0, nq, blk):
            ao = lib.unpack_tril(self.cderi[q0:q1])
            g = gam[:, :, q0:q1]
            half = np.dot(ao, co).transpose(1, 0, 2).reshape(nao, -1)      # (m, Q i)
            z += half @ g.transpose(2, 0, 1).reshape(-1, nv)
            x = np.tensordot(cv, g, axes=(1, 1)).transpose(2, 0, 1)        # (Q, n, i)
            y += ao.reshape(-1, nao).T @ x.reshape(-1, no)
        return c.T @ y, c.T @ z

    def grad(self, co, cv, b, gam):
        """Derivative of sum Gam . B at fixed orbital coefficients."""
        mol, aux = self.mol, self.auxmol
        c3, g3 = b @ self.t.T, gam @ self.t.T
        no, nv, naux = c3.shape
        de = np.zeros((mol.natm, 3))
        if no*nv == 0:
            return de
        slices, loc = mol.aoslice_by_atom(), aux.ao_loc
        atom = np.empty(naux, dtype=int)
        for ia, (_, _, p0, p1) in enumerate(aux.aoslice_by_atom()):
            atom[p0:p1] = ia
        nmax = max(int(np.diff(loc).max()), min(naux, self.block(3*mol.nao**2)))
        for s0, s1, _ in ao2mo.outcore.balance_partition(loc, nmax):
            p0, p1 = loc[s0], loc[s1]
            x = np.tensordot(co, g3[:, :, p0:p1], axes=(1, 0))             # (m, a, P)
            d = np.tensordot(x, cv, axes=(1, 1)).transpose(0, 2, 1)        # (m, n, P)
            shls = (0, mol.nbas, 0, mol.nbas, mol.nbas+s0, mol.nbas+s1)
            pmol = mol + aux
            ip2 = pmol.intor('int3c2e_ip2', shls_slice=shls)
            np.add.at(de, atom[p0:p1], -np.einsum('xmnP,mnP->Px', ip2, d))
            ip2 = None
            ip1 = pmol.intor('int3c2e_ip1', shls_slice=shls)
            v = np.einsum('xmnP,mnP->mx', ip1, d+d.transpose(1, 0, 2))
            for ia, (_, _, m0, m1) in enumerate(slices):
                de[ia] -= v[m0:m1].sum(axis=0)
        gt = c3.reshape(-1, naux).T @ g3.reshape(-1, naux)
        v = np.einsum('xPQ,PQ->Px', aux.intor('int2c2e_ip1'), .5*(gt+gt.T))
        np.add.at(de, atom, v)
        return de


class _GPUIntegrals:
    """The same quantities through the kernels of ``dfmp2_grad``."""

    def __init__(self, mol, auxmol, max_memory):
        import cupy as cp
        from . import dfmp2_grad
        self.dg, self.cp = dfmp2_grad, cp
        self.mol, self.auxmol = mol, auxmol
        self.ri = dfmp2_grad._RI(mol, auxmol)
        if self.ri._u is not None:
            self.t = self.ri._u
        else:
            from cupyx.scipy.linalg import solve_triangular
            self.t = solve_triangular(self.ri.low, cp.eye(len(self.ri.low)), lower=True).T
        self.k3 = None

    def block(self, size):
        return max(1, int(.5*self.dg._free()/8/6/max(size, 1)))

    def ov(self, co, cv):
        no, nv = co.shape[1], cv.shape[1]
        if no*nv == 0:
            return self.cp.zeros((no, nv, self.t.shape[1]))
        return self.ri.raw(co, cv) @ self.t

    def _kernel(self, gam):
        if self.k3 is None:
            self.k3 = self.dg._AO3c(self.mol, self.auxmol)
        g = (gam @ self.t.T).transpose(2, 0, 1)
        return self.k3.to_kernel(self.cp.ascontiguousarray(g))

    def yz(self, c, co, cv, gam):
        if gam.size == 0:
            return (self.cp.zeros((c.shape[1], gam.shape[0])),
                    self.cp.zeros((c.shape[1], gam.shape[1])))
        gamk = self._kernel(gam)
        return self.k3.yz(c, co, cv, gamk)

    def grad(self, co, cv, b, gam):
        if gam.size == 0:
            return np.zeros((self.mol.natm, 3))
        naux = self.t.shape[0]
        c3 = (b @ self.t.T).reshape(-1, naux)
        gt = .5*c3.T @ (gam @ self.t.T).reshape(-1, naux)
        gamk = self._kernel(.5*gam)
        gtk = self.k3.to_kernel(self.k3.to_kernel(gt).T).T
        return self.k3.grad(co, cv, gamk, gtk)


# ------------------------------------------------------------------- methods
class MP2(lib.StreamObject):
    """DF-MP2 on converged RHF, high-spin ROHF or UHF orbitals.

    ``frozen`` is the number of lowest occupied orbitals per spin that are not
    correlated. ``c_os`` and ``c_ss`` scale the opposite- and same-spin
    energies (SCS: 6/5 and 1/3, SOS: 1.3 and 0). For ROHF, semicanonical
    singles are included without spin scaling or damping by default.
    ``rohf_singles=False`` gives the doubles-only ROHF energy and response."""

    _optimize = False
    _uses_ks = False

    def __init__(self, mf, auxbasis=None, frozen=0, kappa=None, sigma=None, sigma2=None,
                 c_os=1., c_ss=1., *, rohf_singles=None):
        self._scf, self.mol = mf, mf.mol
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.max_memory = mf.max_memory
        self.auxbasis, self.frozen = auxbasis, frozen
        self.reg = _Regularizer(kappa, sigma, sigma2)
        self.c_os, self.c_ss = c_os, c_ss
        if rohf_singles is not None and not mf.istype('ROHF'):
            raise ValueError('rohf_singles applies only to ROHF')
        if rohf_singles is None:
            rohf_singles = mf.istype('ROHF') and not self._optimize
        self.rohf_singles = rohf_singles
        self._check()
        self.converged = False
        self.response_diagnostics = None
        self.e_singles = ()
        self.e_ref = self.e_os = self.e_ss = self.mo_coeff = self.mo_energy = None

    def _check(self):
        mf, mol = self._scf, self.mol
        if hasattr(mol, 'lattice_vectors'):
            raise NotImplementedError('molecules only')
        self.rohf = mf.istype('ROHF')
        if hasattr(mf, 'xc') != self._uses_ks or mf.istype('GHF') \
                or not (mf.istype('RHF') or self.rohf or mf.istype('UHF')):
            raise NotImplementedError('requires an RHF, ROHF or UHF reference')
        if not isinstance(self.rohf_singles, bool):
            raise ValueError('rohf_singles must be boolean')
        if self.rohf_singles and (self._optimize or not self.rohf):
            raise ValueError('singles require fixed-orbital ROHF')
        if self.rohf and mol.spin < 0:
            raise NotImplementedError('requires a highest-weight ROHF reference')
        if any(getattr(mf, k, None) is not None for k in ('with_solvent', 'mm_mol')):
            raise NotImplementedError('solvent and QM/MM references')
        for name in ('c_os', 'c_ss'):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Real) or not np.isfinite(v) or v < 0:
                raise ValueError(f'{name} must be nonnegative and finite')
        if mf.mo_coeff is None or mf.mo_occ is None:
            raise ValueError('run the SCF first')
        self.uhf = self.rohf or mf.istype('UHF')
        c, occ = self._orbitals()
        if np.iscomplexobj(host(c[0])) or not np.isin(occ, (0, 1 if self.uhf else 2)).all():
            raise NotImplementedError('requires real orbitals and integer occupations')
        xp = array_module(c[0])
        self.xp = xp
        self.nocc = [int((o > 0).sum()) for o in occ]
        f = self.frozen
        if isinstance(f, bool) or not isinstance(f, Integral) or f < 0 \
                or (f and f > min(self.nocc)):
            raise ValueError('frozen must be a number of occupied orbitals per spin')
        self._c0 = [xp.asarray(xp.asarray(c[s])[:, xp.asarray(np.argsort(occ[s] == 0,
                                                                        kind='stable'))])
                    for s in range(len(occ))]
        self.weight = 1. if self.uhf else 2.        # spins per orbital set

    def _orbitals(self):
        c, occ = self._scf.mo_coeff, host(self._scf.mo_occ)
        if self.rohf:
            if (not np.isin(occ, (0, 1, 2)).all() or
                    int((occ == 1).sum()) != self.mol.spin or occ.sum() != self.mol.nelectron):
                raise ValueError('ROHF requires doubly and singly occupied highest-weight orbitals')
            order = np.argsort(-occ, kind='stable')
            c, occ = c[:, array_module(c).asarray(order)], occ[order]
            return [c, c], np.array([occ > 0, occ == 2])
        return (c, occ) if self.uhf else ([c], occ[None])

    def _setup(self):
        mol, xp = self.mol, self.xp
        basis = self.auxbasis or df.make_auxbasis(mol, mp2fit=True)
        aux = df.make_auxmol(mol, basis)
        cls = _CPUIntegrals if xp is np else _GPUIntegrals
        self.ints = cls(mol, aux, self.max_memory)
        self.h1 = xp.asarray(self._scf.get_hcore())
        self.s1 = xp.asarray(self._scf.get_ovlp())

    def _g(self, left, right):
        """Fock response G_s[d] to spin densities d_s = left_s right_s^T."""
        xp = self.xp
        dm = xp.stack([a @ b.T for a, b in zip(left, right)])
        if xp is not np:
            # exact factors: GPU4PySCF truncates the spectrum of a plain density
            from gpu4pyscf.lib.cupy_helper import tag_array
            n = max(1, max(a.shape[1] for a in left))
            fl, fr = (xp.stack([xp.pad(a, ((0, 0), (0, n-a.shape[1]))) for a in x])
                      for x in (left, right))
            dm = tag_array(dm, factor_l=fl, factor_r=fr, symmetrize=0)
        vj, vk = self._scf.get_jk(self.mol, dm, hermi=1)
        vj, vk = xp.asarray(vj).reshape(dm.shape), xp.asarray(vk).reshape(dm.shape)
        return self.weight*vj.sum(axis=0) - vk

    def _mean_field(self, occ):
        """AO potential and correction to half the potential energy."""
        return self._g(occ, occ), 0.

    def _potential_response(self, c, p):
        return self._g([x @ y for x, y in zip(c, p)], c)

    def _evaluate(self, c, density=True):
        """Energy at orthonormal orbitals ``c`` (list over spins), with the
        generalized Fock matrices Y_pq = C_p^T dE/dC_q per spin on request."""
        xp, w, nf = self.xp, self.weight, int(self.frozen)
        occ = [x[:, :n] for x, n in zip(c, self.nocc)]
        v, correction = self._mean_field(occ)
        r = dict(c=[], e=[], b=[], p=[], gam=[], y=[], u=[])
        eref = correction
        fock = []
        for s, x in enumerate(c):
            eref += w*float(xp.sum((occ[s].T @ (self.h1+.5*v[s]))*occ[s].T))
            fmo = x.T @ (self.h1+v[s]) @ x
            u, e = xp.zeros_like(fmo), xp.zeros(len(fmo))
            # In semicanonical ROHF freeze after diagonalizing the full
            # occupied block of each spin, including the open shell for alpha.
            split = 0 if self.rohf else nf
            for a, b in ((0, split), (split, self.nocc[s]), (self.nocc[s], len(fmo))):
                if b > a:
                    f = fmo[a:b, a:b]
                    e[a:b], u[a:b, a:b] = xp.linalg.eigh(.5*(f+f.T))
            r['c'].append(x @ u)
            r['e'].append(e)
            r['u'].append(u)
            fock.append(u.T @ fmo @ u)
        r['fock'], r['e_ref'] = fock, eref + self.mol.energy_nuc()
        ns = len(c)
        co = [x[:, nf:n] for x, n in zip(r['c'], self.nocc)]
        cv = [x[:, n:] for x, n in zip(r['c'], self.nocc)]
        eo = [e[nf:n] for e, n in zip(r['e'], self.nocc)]
        ev = [e[n:] for e, n in zip(r['e'], self.nocc)]
        r['b'] = bs = [self.ints.ov(a, b) for a, b in zip(co, cv)]
        e_os = e_ss = 0.
        for s in range(ns):
            o = (s+1) % ns
            no, nv = len(eo[s]), len(ev[s])
            poo, pvv, gam = xp.zeros((no, no)), xp.zeros((nv, nv)), xp.zeros(bs[s].shape)
            for t, scale, same in ((o, self.c_os, False), (s, self.c_ss, True)):
                if scale == 0 or (not density and not same and s):
                    continue
                blk = self.ints.block(len(ev[t])*no*nv)
                e, po, pv, g = _pair_terms(xp, self.reg, bs[t], eo[t], ev[t], bs[s], eo[s],
                                           ev[s], scale, same, blk, density)
                if same:
                    e_ss += w*e
                elif s == 0:
                    e_os += e
                poo, pvv, gam = poo+po, pvv+pv, gam+g
            nmo = c[s].shape[1]
            p = xp.zeros((nmo, nmo))
            p[nf:self.nocc[s], nf:self.nocc[s]] = poo
            p[self.nocc[s]:, self.nocc[s]:] = pvv
            r['p'].append(.5*(p+p.T))
            r['gam'].append(gam)
        r['e_os'], r['e_ss'] = e_os, e_ss
        r['e_tot'] = r['e_ref']+e_os+e_ss
        if self.rohf_singles:
            from ._regmp2_rohf import add_singles
            add_singles(self, r, density)
        if not density:
            return r
        gp = self._potential_response(r['c'], r['p'])
        r['grad'] = []
        for s in range(ns):
            x, no = r['c'][s], self.nocc[s]
            y = 2*fock[s] @ r['p'][s]
            y[:, :no] += 2*(fock[s] + x.T @ gp[s] @ x)[:, :no]
            yo, yv = self.ints.yz(x, co[s], cv[s], r['gam'][s])
            y[:, nf:no] += yo
            y[:, no:] += yv
            r['y'].append(y)
            r['grad'].append(y-y.T)
        return r

    def _store(self, r):
        self.e_ref, self.e_os, self.e_ss = r['e_ref'], r['e_os'], r['e_ss']
        self.e_singles = r.get('e_singles', ())
        self.mo_coeff = self.xp.stack(r['c']) if self.uhf else r['c'][0]
        self.mo_energy = self.xp.stack(r['e']) if self.uhf else r['e'][0]
        self._r = r
        self._reference = self._state()

    @property
    def e_corr(self):
        return self.e_os+self.e_ss+sum(self.e_singles)

    @property
    def e_tot(self):
        return self.e_ref+self.e_corr

    def kernel(self):
        """Correlation energy at the SCF orbitals."""
        self.converged = False
        self.response_diagnostics = None
        if not self._scf.converged:
            raise ValueError('converge the SCF first')
        self.mol = self._scf.mol
        self._check()
        self._setup()
        r = self._evaluate(self._c0, density=False)
        if self.rohf:
            from ._regmp2_rohf import reference_residual
            error = reference_residual(self, r)
        else:
            error = max((float(abs(f[n:, :n]).max()) for f, n in zip(r['fock'], self.nocc)
                         if min(n, len(f)-n)), default=0.)
        if not 0. <= error <= 1.e-4:
            raise ValueError('the orbitals do not satisfy the SCF equations')
        if self.rohf_singles:
            lib.logger.note(self, 'RMP2 singles (alpha, beta) = %.12f %.12f', *r['e_singles'])
        self._store(r)
        self.converged = True
        lib.logger.note(self, 'E(DF-MP2) = %.12f  E_corr = %.12f (os %.12f, ss %.12f)',
                        self.e_tot, self.e_corr, self.e_os, self.e_ss)
        return self.e_corr

    def _state(self):
        mf = self._scf
        return (id(mf), id(mf.mol), mf.mol.atom_coords().tobytes(), mf.mol.atom_charges().tobytes(),
                mf.e_tot, host(mf.mo_occ).tobytes(), id(getattr(mf, 'with_df', None)),
                repr(self.auxbasis), self.frozen, self.c_os, self.c_ss, self.reg.kind, self.reg.value,
                self.rohf_singles)

    def _solution(self):
        """Solve once for the stationary Lagrangian at the SCF reference."""
        if self.rohf:
            from ._regmp2_rohf import relax
        else:
            from ._regmp2_response import relax

        if not self.converged:
            raise ValueError('run MP2 before requesting a relaxed property')
        mf, xp = self._scf, self.xp
        if not mf.converged or mf.mo_coeff is None or self._reference != self._state():
            raise ValueError('reference or MP2 parameters changed, rerun SCF and MP2')
        co, occ = self._orbitals()
        for c, o, c0 in zip(co, occ, self._c0):
            if not bool(xp.array_equal(c[:, xp.asarray(np.argsort(o == 0, kind='stable'))], c0)):
                raise ValueError('orbitals changed, rerun MP2')
        if self.response_diagnostics is None:
            r = self._evaluate(self._c0)
            diagnostics = relax(self, r)
            self._store(r)
            self.response_diagnostics = diagnostics
        return self._r

    def make_rdm1(self):
        """One-particle density in the AO basis, per spin for UHF and ROHF. It is the
        derivative of the energy with respect to the core Hamiltonian,
        including the SCF response for fixed-orbital MP2."""
        r = self._solution()
        dm = [self.weight*(c[:, :n] @ c[:, :n].T + c @ p @ c.T)
              for c, p, n in zip(r['c'], r['p'], self.nocc)]
        return self.xp.stack(dm) if self.uhf else dm[0]

    def dipole(self, unit='Debye'):
        """Electric dipole moment from the relaxed density."""
        dm = host(self.make_rdm1())
        from pyscf.scf import hf
        return hf.dip_moment(self.mol, dm.sum(axis=0) if self.uhf else dm, unit=unit, verbose=0)

    def gradient(self):
        """Analytic nuclear gradient in Hartree/Bohr, (natm, 3)."""
        return self._nuclear_derivative(self._solution())

    def _nuclear_derivative(self, r):
        """Integral derivative with the supplied density and symmetric Pulay term."""
        xp, w = self.xp, self.weight
        if getattr(self._scf, 'with_x2c', None) or getattr(self._scf, 'only_dfj', False) \
                or getattr(getattr(self._scf, 'with_df', None), 'only_dfj', False):
            raise NotImplementedError('gradient with X2C or with fitted Coulomb only')
        d = xp.stack([c[:, :n] @ c[:, :n].T for c, n in zip(r['c'], self.nocc)])
        p = xp.stack([c @ x @ c.T for c, x in zip(r['c'], r['p'])])
        lag = sum(w*.25*c @ (y+y.T) @ c.T for c, y in zip(r['c'], r['y']))
        mf = self._scf
        if self.rohf:
            # Integral derivatives require two spin densities. The ROHF
            # constraint and its Pulay terms have already entered p and y.
            if xp is np:
                mf = mf.to_uhf()
            else:
                from .dfromp2 import _uhf_like
                mf = _uhf_like(mf, r['c'], r['e'], self.nocc)
        g = mf.nuc_grad_method()
        de = self._reference_gradient(g, d, p, lag)+host(g.grad_nuc())
        nf = int(self.frozen)
        for c, n, b, gam in zip(r['c'], self.nocc, r['b'], r['gam']):
            de = de + w*host(self.ints.grad(c[:, nf:n], c[:, n:], b, gam))
        return de

    def _reference_gradient(self, g, d, p, lag):
        ref = _reference_gradient_cpu if self.xp is np else _reference_gradient_gpu
        return ref(self, g, d, p, lag)


class OOMP2(MP2):
    """Orbital-optimized DF-MP2: E_HF[C] + E2[C] is stationary with respect to
    occupied-virtual rotations. RHF and UHF also vary frozen-active rotations.
    High-spin ROHF optimizes one set of spatial orbitals, with doubles only.
    Each spin freezes the lowest semicanonical occupied levels. The core
    constraint contributes to both the orbital gradient and the AO density.

    ``conv_tol_grad`` bounds the largest independent orbital gradient per
    spin (the common gradient for ROHF). ``kernel(mo_coeff)`` starts from given
    orbitals, occupied first. For ROHF supply a single matrix in doubly,
    singly, unoccupied order. Use ``mo_spatial`` to restart those calculations.
    ``mo_coeff`` and ``mo_energy`` hold the two semicanonical sets."""

    conv_tol_grad = 1e-6
    max_cycle = 100
    max_step = .3

    _optimize = True
    _label = 'OO-MP2'
    mo_spatial = None

    def _orbital_model(self, c):
        """Energy, independent orbital gradient and change of internal frame."""
        if self.rohf:
            from ._regmp2_rohf import optimize_spatial
            r = self._evaluate([c[0], c[0]])
            r['spatial'] = c[0]
            return r, [optimize_spatial(self, r)], c, None
        r = self._evaluate(c)
        return r, r['grad'], r['c'], r['u']

    def _rotations(self, s):
        """Masks (row, column) of the independent rotations of spin s."""
        n, nf, no = self._c0[s].shape[1], int(self.frozen), self.nocc[s]
        m = np.zeros((n, n), dtype=bool)
        if self.rohf:
            na, nd = self.nocc
            m[nd:, :nd] = m[na:, nd:na] = True
        else:
            m[no:, :no] = m[nf:no, :nf] = True
        return self.xp.asarray(m)

    def _diagonal(self, r, s):
        """Approximate orbital Hessian: Hartree-Fock for occupied-virtual,
        the Fock part of E2 for core-active rotations."""
        xp, e, no, nf = self.xp, r['e'][s], self.nocc[s], int(self.frozen)
        if self.rohf:
            from ._regmp2_rohf import gaps, _spatial
            h = xp.ones_like(r['fock'][0])
            for block, value in zip(_spatial(self, h), gaps(self, r)):
                block[:] = 2*xp.maximum(value, .1)
            return h
        h = 2*xp.maximum(e[:, None]-e, .1)
        if nf:
            occ = -xp.diag(r['p'][s])[nf:no, None]
            h[nf:no, :nf] = xp.maximum(h[nf:no, :nf]*occ, .02)
        return h

    def kernel(self, mo_coeff=None):
        """Limited-memory BFGS with energy backtracking."""
        self.converged, self.mo_spatial = False, None
        self.mol = self._scf.mol
        self._check()
        xp, log = self.xp, lib.logger.new_logger(self)
        self._setup()
        c = self._c0[:1] if self.rohf else self._c0
        if mo_coeff is not None:
            trial = xp.asarray(mo_coeff)
            if len(c) == 1:
                trial = trial[None]
            if trial.shape != (len(c), *c[0].shape) or xp.iscomplexobj(trial):
                raise ValueError('mo_coeff must have real values and the SCF dimensions')
            c = list(trial)
        for x in c:
            if not float(abs(x.T @ self.s1 @ x - xp.eye(x.shape[1])).max()) <= 1e-8:
                raise ValueError('mo_coeff must be orthonormal, with the SCF dimensions')
        masks = [self._rotations(s) for s in range(len(c))]

        def dot(a, b):
            return sum(float(xp.vdot(x, y)) for x, y in zip(a, b))

        def turn(x, u):
            return x if u is None else [v.T @ a @ v for a, v in zip(x, u)]

        r, grads, c, _ = self._orbital_model(c)
        self.e_initial = r['e_tot']
        hist = []
        for self.cycles in range(self.max_cycle+1):
            # rotations are lower-triangular blocks; E is counted per spin set
            g = [xp.where(m, x, 0.) for m, x in zip(masks, grads)]
            self.grad_norm = max([float(abs(x).max()) for x in g if x.size] or [0.])
            log.info('%s cycle %d  E = %.12f  |g| = %.3e', self._label, self.cycles, r['e_tot'],
                     self.grad_norm)
            if self.grad_norm < self.conv_tol_grad:
                self.converged = True
                break
            if self.cycles == self.max_cycle:
                break
            diag = [self._diagonal(r, s) for s in range(len(c))]
            q, back = g, []
            for ds, dy, rho in reversed(hist):
                a = rho*dot(ds, q)
                back.append(a)
                q = [x-a*y for x, y in zip(q, dy)]
            q = [x/h for x, h in zip(q, diag)]
            for (ds, dy, rho), a in zip(hist, reversed(back)):
                b = rho*dot(dy, q)
                q = [x+(a-b)*y for x, y in zip(q, ds)]
            step = [-xp.where(m, x, 0.) for m, x in zip(masks, q)]
            slope = dot(step, g)
            if slope >= 0:
                hist, step = [], [-x/h for x, h in zip(g, diag)]
                slope = dot(step, g)
            big = max(float(abs(x).max()) for x in step)
            scale = min(1., self.max_step/big)
            for _ in range(12):
                x = [scale*y for y in step]
                trial = [a @ xp.asarray(scipy.linalg.expm(host(k-k.T)))
                         for a, k in zip(c, x)]
                try:
                    new, new_grads, next_c, u = self._orbital_model(trial)
                except RuntimeError as err:      # crossed the gap: shorten the step
                    if 'denominator' not in str(err):
                        raise
                    new = None
                if new is not None and (new['e_tot']-r['e_tot']
                                        <= 1e-4*scale*slope*self.weight+1e-10):
                    break
                scale *= .3
            else:
                if not hist:
                    log.warn('%s: no energy decrease along the search direction', self._label)
                    break
                hist = []
                continue
            # ROHF keeps the common orbital frame throughout each step.
            gn = [xp.where(m, y, 0.) for m, y in zip(masks, new_grads)]
            hist = [(turn(a, u), turn(b, u), h) for a, b, h in hist]
            ds, old = turn(x, u), turn(g, u)
            dy = [a-b for a, b in zip(gn, old)]
            sy = dot(ds, dy)
            if sy > 1e-12*np.sqrt(dot(ds, ds)*dot(dy, dy)):
                hist = (hist+[(ds, dy, 1/sy)])[-12:]
            r, grads, c = new, new_grads, next_c
        self.mo_spatial = r.get('spatial')
        self._store(r)
        if not self.converged:
            log.warn('%s not converged: |g| = %.2e', self._label, self.grad_norm)
        log.note('E(%s) = %.12f  E_ref = %.12f  E_corr = %.12f',
                 'OO-DF-MP2' if not self._uses_ks else self._label, self.e_tot,
                 self.e_ref, self.e_corr)
        return self.e_corr

    def _solution(self):
        if not self.converged:
            raise ValueError('converge the orbital optimization first')
        if self._reference != self._state():
            raise ValueError(f'reference or {self._label} parameters changed, rerun the optimization')
        return self._r


def _reference_gradient_cpu(oo, g, d, p, lag, *, potential=None):
    """h, S and J/K derivative terms: E_JK[D + P] - E_JK[P] is linear in P and
    quadratic in D."""
    mol = oo.mol
    w = oo.weight
    total = w*(d+p).sum(axis=0)
    hcore, s1 = g.hcore_generator(mol), g.get_ovlp(mol)
    de = np.zeros((mol.natm, 3))
    slices = mol.aoslice_by_atom()
    size = abs(p).max()
    if size == 0.:
        terms = [(1., d)]
    elif size < 1.e-4 and getattr(g.base, 'with_df', None):
        # The fitted exchange gradient drops factors below 1e-8. A
        # small kappa can leave P without a single retained factor.
        # Polarize the quadratic form around D at finite scale instead.
        a = 1.e-2/size
        terms = [(1., d), (.5/a, d+a*p), (-.5/a, d-a*p)]
    else:
        terms = [(1., d+p), (-1., p)]
    for sign, x in terms:
        dm = x if oo.uhf else 2*x[0]
        v = g.get_veff(mol, dm) if potential is None else potential(g, dm)
        aux = getattr(v, 'aux', None)
        v, dm = np.asarray(v).reshape(-1, 3, mol.nao, mol.nao), dm.reshape(-1, mol.nao, mol.nao)
        for ia, (_, _, p0, p1) in enumerate(slices):
            de[ia] += sign*2*np.einsum('sxij,sij->x', v[:, :, p0:p1], dm[:, p0:p1])
            if aux is not None:
                de[ia] += sign*np.asarray(aux)[ia]
    for ia, (_, _, p0, p1) in enumerate(slices):
        de[ia] += np.einsum('xij,ij->x', hcore(ia), total)
        de[ia] -= 2*np.einsum('xij,ij->x', s1[:, p0:p1], lag[p0:p1])
    return de


def _reference_gradient_gpu(oo, g, d, p, lag, *, exchange=1.):
    """The same terms from GPU4PySCF's contractions and ``dfmp2_grad``."""
    from gpu4pyscf.lib import logger
    from . import dfmp2_grad as dg
    r = oo._r
    mf = g.base.copy()
    mf.mo_coeff = oo.mo_coeff
    occ = np.zeros((len(oo.nocc), oo.mo_coeff.shape[-1]))
    for s, n in enumerate(oo.nocc):
        occ[s, :n] = oo.weight
    mf.mo_occ = oo.xp.asarray(occ if oo.uhf else occ[0])
    g = mf.nuc_grad_method()
    total = oo.weight*(d+p).sum(axis=0)
    de = host(g._hcore_energy(total, lag))
    if oo.uhf:
        dm = oo.xp.stack(list(d))
        cross = dg._jk_cross_u(mf, g, d, p, exchange, r['p'])
    else:
        dm = 2*d[0]
        cross = dg._jk_cross(mf, g, dm, 2*p[0], exchange, logger.new_logger(oo), 2*r['p'][0])
    terms = dg._kterms(exchange)
    global_k = sum(scale for scale, omega in terms if not omega)
    de += host(g.jk_energy_per_atom(dm, j_factor=1, k_factor=global_k, hermi=1))
    for scale, omega in terms:
        if omega:
            de += host(g.jk_energy_per_atom(dm, j_factor=0, k_factor=scale, omega=omega, hermi=1))
    return de + cross
