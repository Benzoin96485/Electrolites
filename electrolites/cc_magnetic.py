"""Magnetic properties of CCSD (roadmap E05, I01, I02 and I07; `docs/M6_CC_MAGNETIC.md`).

GIAO shieldings, EPR g and hyperfine tensors, the spin-spin part of the
zero-field splitting and indirect nuclear spin couplings, for RHF and UHF
references, orbital-relaxed or with fixed orbitals.

    from electrolites import cc_magnetic
    st = cc_magnetic.solve(mf, frozen=0)            # amplitudes, multipliers
    cc_magnetic.shielding(st)['isotropic']

All properties are derivatives of one Lagrangian over spin orbitals, with F
the Fock matrix and V = <pq||rs>,

    E(HF) + <0|(1 + L) exp(-T) (F + V) exp(T)|0>_N + sum z f_ai.

It is analytic in F and V, so an imaginary perturbation i h is treated with the
real matrix h of definite parity. The source terms of the response equations
and the first-order densities are directional derivatives of the unperturbed
expressions. They come from the same code with a complex step,
f'(x; d) = Im f(x + i e d)/e, which has no subtraction and is exact to rounding.
"""
from dataclasses import dataclass, field
from numbers import Integral, Real
from types import SimpleNamespace

import numpy as np
from pyscf import ao2mo
from pyscf import cc as pyscf_cc
from pyscf.data import nist
from pyscf.lib import logger

from . import cc_family as cf
from . import cc_polarizability as cp
from . import nmr
from ._hfc_gauge import _diamagnetic, _quadrature, intersite
from ._population import host

__all__ = ['State', 'solve', 'shielding', 'g_tensor', 'hyperfine', 'hyperfine_gauge',
           'zfs_spin_spin', 'spin_spin', 'J_TERMS']

METHODS = ('ccsd', 'ccd')
J_TERMS = nmr.TERMS
_STEP = 1e-40                   # complex step: its square is far below rounding


# ------------------------------------------------------- Lagrangian algebra
def _derivative(xp, x):
    """Im x over the complex step, by contiguous slabs: in CuPy 14.0.1 an ``.imag``
    view that spans more than 2 GiB reads wrong addresses."""
    if xp is np or (x.nbytes < 2**31 and x.flags.c_contiguous):
        return x.imag/_STEP
    out = xp.empty(x.shape)
    for i in range(len(x)):
        out[i] = xp.ascontiguousarray(x[i]).imag/_STEP
    return out


def _antisymmetrize(x):
    x = x-x.transpose(1, 0, 2, 3)
    return x-x.transpose(0, 1, 3, 2)


def _swap(x):
    """Exchange of the creation and annihilation indices."""
    return x.T if x.ndim == 2 else x.transpose(2, 3, 0, 1)


def _transformed_one(ein, xp, t2, l1, l2):
    """One-body coefficient of the T1-transformed CC Lagrangian."""
    no, nv = l1.shape
    o, v, n = slice(0, no), slice(no, None), no+nv
    kind = xp.result_type(t2, l1, l2)
    g = xp.zeros((n, n), kind)
    g[v, o] = l1.T
    g[o, v] = ein('ia,ikac->kc', l1, t2)
    g[v, v] = .5*ein('ijab,ijac->bc', l2, t2)
    g[o, o] = -.5*ein('ijab,ikab->kj', l2, t2)
    return g


def _transformed_density(ein, xp, t2, l1, l2):
    """(g, G) with L = L_ref + sum F g + 1/4 sum V G for T1-transformed F and V."""
    g = _transformed_one(ein, xp, t2, l1, l2)
    o, v = slice(0, len(l1)), slice(len(l1), None)
    G = xp.zeros((len(g),)*4, g.dtype)
    G[v, v, o, o] = l2.transpose(2, 3, 0, 1)
    x = ein('ia,ikcd->akcd', l1, t2)
    G[v, o, v, v], G[o, v, v, v] = x, -x.transpose(1, 0, 2, 3)
    x = -ein('ia,klac->klic', l1, t2)
    G[o, o, o, v], G[o, o, v, o] = x, -x.transpose(0, 1, 3, 2)
    G[v, v, v, v] = .5*ein('ijab,ijcd->abcd', l2, t2)
    G[o, o, o, o] = .5*ein('ijab,klab->klij', l2, t2)
    w = ein('ijab,ikac->kbcj', l2, t2)
    G[o, v, v, o], G[v, o, o, v] = w, w.transpose(1, 0, 3, 2)
    G[v, o, v, o], G[o, v, o, v] = -w.transpose(1, 0, 2, 3), -w.transpose(0, 1, 3, 2)
    q = .5*(ein('kj,jlcd->klcd', g[o, o], t2)-ein('bc,klbd->klcd', g[v, v], t2)
            + ein('kbcj,jlbd->klcd', w, t2))
    q += .125*ein('klij,ijcd->klcd', G[o, o, o, o], t2)
    G[o, o, v, v] = t2+_antisymmetrize(q)
    return g, G


def _densities(ein, xp, t1, t2, l1, l2):
    """(D, G) with E(CC) = sum F D + 1/4 sum V G in the original orbitals."""
    g, G = _transformed_density(ein, xp, t2, l1, l2)
    no, n = len(t1), len(g)
    p, q, s = xp.eye(n, dtype=g.dtype), xp.eye(n, dtype=g.dtype), xp.zeros_like(g)
    p[:no, no:], q[no:, :no], s[:no, no:] = -t1, t1.T, t1
    g = p @ g @ q.T
    for m in (p, p, q, q):
        G = ein('pqrs,tp->qrst', G, m)
    G += _antisymmetrize(ein('pr,qs->pqrs', g+.5*s, s))
    return g+s, G


def _two_body_gradient(ein, V, G, row, col):
    """dL/dk[row, col] of 1/4 sum V G for V -> exp(-k) V exp(k)."""
    return .5*(ein('pqts,pqrs->tr', V[:, :, row], G[:, :, col])
               - ein('tqrs,pqrs->pt', V[col], G[row]))


def _stationarity(cc, l1, l2):
    """(dL/dt1, dL/dt2) of the Lagrangian for the Hamiltonian and T of ``cc``."""
    ein, xp, t = cc.ein, cc.xp, cc.t2
    no = cc.no
    o, v = slice(0, no), slice(no, None)
    F, V, w = cc.H['F'], cc.H['V'], cc.w
    g, G = _transformed_density(ein, xp, t, l1, l2)
    m = F[o].T @ g[o]+F[v].T @ g[v]
    r1 = F[o, v]+(m-g @ F.T)[v, o].T+_two_body_gradient(ein, V, G, v, o).T
    r1 = r1+ein('pq,pkqc->kc', g, V[:, o, :, v])

    a = V[o, o, v, v]
    # L = sum t z at fixed intermediates, which enter w with half their weight
    z = .5*(ein('ijab,bc->ijac', l2, w['Fvv'])-ein('ijab,kj->ikab', l2, w['Foo'])
            + ein('ia,akcd->ikcd', l1, V[v, o, v, v])-ein('ia,klic->klac', l1, V[o, o, o, v]))
    z += .125*(ein('ijab,klij->klab', l2, w['oooo'])+ein('ijab,abcd->ijcd', l2, V[v, v, v, v])
               + ein('klij,klcd->ijcd', G[o, o, o, o], a))
    z += ein('ijab,kbcj->ikac', l2, w['ovvo'])+ein('ia,kc->ikac', l1, w['Fov'])
    z += .5*(ein('kj,klcd->jlcd', g[o, o], a)-ein('bc,klcd->klbd', g[v, v], a)
             + ein('kbcj,klcd->jlbd', G[o, v, v, o], a))
    return r1, a+_antisymmetrize(z)


class _Doubles(cp._Vector):
    """Flat amplitudes without singles (CCD)."""

    def pack(self, x):
        return super().pack((self.cc.xp.zeros_like(x[0]), x[1]))


# ------------------------------------------------------------------- state
@dataclass
class State:
    """Amplitudes, multipliers and densities of one calculation.

    ``dm`` (2, nao, nao) are the alpha and beta density matrices of the
    selected type and ``residual`` is the largest error of an equation.
    """
    mf: object
    method: str
    orbitals: str
    e_corr: float
    dm: np.ndarray
    residual: float
    work: object = field(repr=False)

    @property
    def e_tot(self):
        return float(self.mf.e_tot)+self.e_corr


def _spin_integrals(w, ao, sign=1.):
    """<pq||rs> over spin orbitals from (mn|ls) in AOs, any index symmetry."""
    xp, n = w.xp, len(w.eps)
    v = xp.zeros((n,)*4)
    ao = xp.asarray(ao)
    for s in (0, 1):
        a = w.c[s]
        half = w.ein('mnls,mp->pnls', ao, a)
        half = w.ein('pnls,nr->prls', half, a)
        for u in (0, 1):
            b = w.c[u]
            x = w.ein('prls,lq->prqs', half, b)
            x = w.ein('prqs,st->prqt', x, b)
            i, j = w.index[s], w.index[u]
            v[xp.ix_(i, j, i, j)] = sign*x.transpose(0, 2, 1, 3)
    return v-v.transpose(0, 1, 3, 2)


def _spin_matrix(w, a):
    """One-electron AO matrices a[spin] over spin orbitals."""
    out = w.xp.zeros((len(w.eps),)*2)
    for s in (0, 1):
        c = w.c[s]
        out[w.xp.ix_(w.index[s], w.index[s])] = c.T @ w.xp.asarray(a[s]) @ c
    return out


def _ao_density(w, d):
    """Density D[bra, ket] of each spin in the AO basis, contracted as sum h D."""
    return np.array([host(c @ d[w.xp.ix_(i, i)] @ c.T) for c, i in zip(w.c, w.index)])


def _start(mf, method, c, nocc, frozen, restricted, max_cycle):
    """Amplitudes of PySCF or ``cc_family`` over active spin orbitals."""
    if method == 'ccd':
        r = cf.kernel(mf, 'ccd', frozen=frozen, max_cycle=max_cycle, verbose=0)
        if not r.converged:
            raise RuntimeError('CCD amplitudes not converged')
        t1 = [np.zeros((x.shape[0], x.shape[2])) for x in (r.t2[0], r.t2[2])]
        return tuple(t1), r.t2
    occ = [np.arange(x.shape[1]) < n for x, n in zip(c, nocc)]
    if restricted:
        cc = pyscf_cc.ccsd.CCSD(mf, frozen=frozen or None, mo_coeff=c[0], mo_occ=2.*occ[0])
    else:
        cc = pyscf_cc.uccsd.UCCSD(mf, frozen=frozen or None, mo_coeff=np.array(c),
                                  mo_occ=np.array(occ, float))
    cc.verbose, cc.max_cycle, cc.conv_tol, cc.conv_tol_normt = 0, max_cycle, 1e-9, 1e-7
    cc.kernel()
    if not cc.converged:
        raise RuntimeError('CCSD amplitudes not converged')
    if restricted:
        t = cc.t2
        same = t-t.transpose(0, 1, 3, 2)
        return (cc.t1, cc.t1), (same, t, same)
    return cc.t1, cc.t2


def solve(mf, method='ccsd', *, frozen=0, orbitals='relaxed', device='cpu', tol=1e-9,
          max_cycle=100, max_memory=None, verbose=None):
    """CCSD (or CCD) state of a converged RHF or UHF for the property functions.

    frozen is the number of frozen core orbitals per spin. orbitals='relaxed'
    includes the response of the HF orbitals, 'unrelaxed' keeps them fixed
    (CCSD only, and not with London orbitals). device='gpu' runs the
    correlated part with CuPy. tol is the relative residual of the linear
    equations. All integrals over spin orbitals are kept in memory.
    """
    method = str(method).lower()
    if method not in METHODS:
        raise ValueError(f'method {method!r}: one of {METHODS}')
    if orbitals not in ('relaxed', 'unrelaxed'):
        raise ValueError("orbitals must be 'relaxed' or 'unrelaxed'")
    if method == 'ccd' and orbitals == 'unrelaxed':
        raise ValueError('CCD has no singles, so its orbitals must respond')
    if device not in ('cpu', 'gpu'):
        raise ValueError("device must be 'cpu' or 'gpu'")
    if not isinstance(tol, Real) or isinstance(tol, bool) or not 0 < tol < 1:
        raise ValueError('tol must be a number between zero and one')
    if not isinstance(max_cycle, Integral) or isinstance(max_cycle, bool) or max_cycle < 1:
        raise ValueError('max_cycle must be a positive integer')
    if max_memory is not None and (not isinstance(max_memory, Real) or
                                   isinstance(max_memory, bool) or not max_memory > 0):
        raise ValueError('max_memory must be positive in MB')
    if getattr(mf, 'with_df', None) is not None:
        raise NotImplementedError('a reference with density fitting')
    if getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('magnetic operators with X2C')
    if hasattr(mf, 'to_cpu') and type(mf).__module__.startswith('gpu4pyscf'):
        mf = mf.to_cpu()
    _, c, eps, nocc, restricted = cf._reference(mf, 0)
    cf._reference(mf, frozen)
    c, eps = [np.asarray(host(x)) for x in c], [np.asarray(host(e)) for e in eps]
    # A filled alpha space and empty beta space have no collinear rotations.
    grad = float(abs(mf.get_grad(mf.mo_coeff, mf.mo_occ)).max(initial=0.))
    if not grad < 1e-5:
        raise ValueError(f'the SCF orbital gradient {grad:.1e} is too large for response')
    n = sum(x.shape[1] for x in c)
    need = (19 if device == 'gpu' else 13)*8e-6*n**4
    if device == 'gpu':
        import cupy as xp
        xp.get_default_memory_pool().free_all_blocks()
        limit = xp.cuda.Device().mem_info[0]*1e-6 if max_memory is None else max_memory
    else:
        xp = np
        limit = mf.max_memory if max_memory is None else max_memory
    if need > limit:
        raise MemoryError(f'cc_magnetic needs about {need:.0f} MB for {n} spin orbitals, '
                          f'{limit:.0f} MB allowed')
    log = logger.new_logger(mf, verbose)

    # spin orbitals: frozen, active occupied, virtual, each alpha before beta
    nf = int(frozen)
    blocks = [(s, a, b) for k in range(3) for s in (0, 1)
              for a, b in [((0, nf), (nf, nocc[s]), (nocc[s], c[s].shape[1]))[k]]]
    e = np.concatenate([eps[s][a:b] for s, a, b in blocks])
    spin = np.concatenate([np.full(b-a, s) for s, a, b in blocks])
    w = SimpleNamespace(xp=xp, ein=cp._einsum(xp), log=log, tol=tol, max_cycle=max_cycle,
                        mol=mf.mol, restricted=restricted, spin=spin, nf=2*nf, no=sum(nocc),
                        c=[xp.asarray(x) for x in c], eps=xp.asarray(e), cache={},
                        relaxed=orbitals == 'relaxed',
                        index=[xp.asarray(np.where(spin == s)[0]) for s in (0, 1)])
    # The supported properties conserve M_S, including the UHF orbital
    # constraints and their multipliers. Exclude transverse spin rotations.
    same = spin[w.no:, None] == spin[None, :w.no]
    w.vo = xp.asarray(np.flatnonzero(same))
    w.flip = xp.asarray(np.flatnonzero(~same))
    eri = mf._eri if getattr(mf, '_eri', None) is not None else mf.mol.intor('int2e', aosym='s8')
    w.V = _spin_integrals(w, ao2mo.restore(1, np.asarray(eri), mf.mol.nao))
    w.F = xp.diag(w.eps)

    t1, t2 = _start(mf, method, c, nocc, nf, restricted, max_cycle)
    act = spin[2*nf:]
    from pyscf.cc.addons import spatial2spin
    t1, t2 = (xp.asarray(np.asarray(spatial2spin(tuple(np.asarray(y) for y in x), act)))
              for x in (t1, t2))
    zero = xp.zeros_like(t1), xp.zeros_like(t2)
    a = w.act = slice(w.nf, None)
    make = _Doubles if method == 'ccd' else cp._Vector

    def algebra(t1, t2):
        return cp._SpinOrbital(xp, w.F[a, a], w.V[a, a, a, a], t1, t2, *zero)
    # Newton steps remove the convergence error of the starting amplitudes
    for step in range(6):
        w.cc = algebra(t1, t2)
        w.vec = make(w.cc)
        r = w.vec.unpack(w.vec.pack(cp._residual(w.cc)))
        error = max(float(abs(x).max()) for x in r)
        if error < 1e-11 or step == 5:
            break
        d, _ = _linear(w, [r], False, tol=1e-4)
        t1, t2 = t1+d[0][0], t2+d[0][1]
    if error > 1e-8:
        raise RuntimeError(f'the CC equations are not converged ({error:.1e})')
    w.lam0 = _stationarity(w.cc, *zero)
    (w.l,), res = _linear(w, [w.lam0], True)
    w.t = w.cc.t1, w.cc.t2
    d, G = _densities(w.ein, xp, *w.t, *w.l)
    d, w.G = .5*(d+d.T), .5*(G+_swap(G))
    e_corr = float((w.F[a, a]*d).sum())+.25*float(xp.vdot(w.V[a, a, a, a], w.G))
    w.D = xp.zeros_like(w.F)
    w.D[a, a] = d
    if w.relaxed:
        w.D = _relax(w, w.D, _orbital_gradient(w, w.D, w.G, w.F, w.V), 1)
    w.occ = xp.diag(xp.arange(n) < w.no).astype(float)
    out = State(mf, method, orbitals, e_corr, _ao_density(w, w.D+w.occ), max(error, res), w)
    log.info('%s correlation energy %.12f, residual %.2g', method.upper(), e_corr, out.residual)
    return out


def _linear(w, sources, left, tol=None):
    """x with A x = -b (or A^T x = -b) for amplitude vectors b."""
    matvec = None
    if left:
        def matvec(x):
            r = _stationarity(w.cc, *x)
            return tuple(p-q for p, q in zip(r, w.lam0))
    vec, sol, error = cp._solve(w.cc, sources, [0j], tol or w.tol, w.max_cycle,
                                max(120, 12*len(sources)), w.log, matvec=matvec, vec=w.vec)
    return [vec.unpack(x[0]) for x in sol[0j]], error


# -------------------------------------------------------- orbital response
def _orbital_gradient(w, d, G, f, v):
    """dL/dk[p, q] for orbitals C exp(k), F from the rotated determinant."""
    ein, xp, a, no = w.ein, w.xp, w.act, w.no
    m = f.T @ d-d @ f.T
    m = m.astype(xp.result_type(d, G, f, v))
    m[:, a] += .5*ein('pqts,pqrs->tr', v[a, a, :, a], G)
    m[a] -= .5*ein('tqrs,pqrs->pt', v[:, a, a, a], G)
    m[no:, :no] += ein('pq,prqs->sr', d, v[:, :no, :, no:])
    m[:no, no:] -= ein('pq,prqs->sr', d, v[:, no:, :, :no])
    return m


def _hessian(w, parity):
    """dF_ai/dk_bj in the spin-conserving space, k_jb = -parity k_bj."""
    key = 'hessian', parity
    if key not in w.cache:
        b, j = w.no+w.vo//w.no, w.vo % w.no
        a, i = b[:, None], j[:, None]
        h = w.V[a, j, i, b]+parity*w.V[a, b, i, j]
        k = w.xp.arange(len(w.vo))
        h[k, k] += w.eps[b]-w.eps[j]
        w.cache[key] = h
    return w.cache[key]


def _vo_solve(w, b, parity):
    """Solve the collinear equations without the UHF spin-rotation zero modes."""
    xp = w.xp
    rhs = b.reshape(len(b), -1)
    if bool(xp.any(rhs[:, w.flip])):
        raise NotImplementedError('CC magnetic response requires a spin-conserving source')
    x = xp.zeros_like(rhs)
    x[:, w.vo] = xp.linalg.solve(_hessian(w, parity), -rhs[:, w.vo].T).T
    if not bool(xp.isfinite(x).all()):
        raise RuntimeError('singular spin-conserving orbital Hessian')
    return x.reshape(b.shape)


def _core_gap(w):
    """e_f - e_i of frozen and active occupied orbitals of equal spin (else infinite)."""
    xp, nf, no = w.xp, w.nf, w.no
    gap = w.eps[:nf, None]-w.eps[nf:no]
    same = xp.asarray(w.spin[:nf, None] == w.spin[nf:no])
    if nf and float(abs(gap[same]).min()) < 1e-3:
        raise ValueError('degenerate frozen and active occupied orbitals')
    return xp.where(same, gap, xp.inf)


def _relax(w, d, m, parity):
    """Add the frozen-active and virtual-occupied multipliers to d. ``m`` is the
    orbital gradient without them."""
    nf, no = w.nf, w.no
    d = d.copy()
    b = m[no:, :no].copy()
    if nf:
        x = -m[:nf, nf:no]/_core_gap(w)
        d[:nf, nf:no], d[nf:no, :nf] = x, parity*x.T
        y = w.xp.zeros_like(d)
        y[:nf, nf:no], y[nf:no, :nf] = x, parity*x.T
        b += w.ein('pq,prqs->sr', y[:no, :no], w.V[:no, :no, :no, no:])
    z = _vo_solve(w, b[None], parity)[0]
    d[no:, :no] += z                                # besides the singles part
    d[:no, no:] += parity*z.T
    return d


def _induced(w, x, v=None):
    """Fock matrix of the density x[ket, bra]."""
    return w.ein('prqs,sr->pq', w.V if v is None else v, x)


def _rotate(w, v, bra, ket):
    """bra v + v ket on all four indices of an antisymmetrized v."""
    a = w.ein('pt,tqrs->pqrs', bra, v)
    b = w.ein('pqts,tr->pqrs', v, ket)
    a = a-a.transpose(1, 0, 2, 3)
    a += b
    a -= b.transpose(0, 1, 3, 2)
    return a


def _perturb(w, f1, parity, s1=None, v1=None, scf=False):
    """First-order density (bra, ket; spin orbitals) of the state and of the SCF.

    f1 is the first-order Fock matrix at fixed density, s1 the overlap and v1
    the antisymmetrized integrals, all over the unperturbed orbitals.
    ``scf`` asks for the second result with fixed orbitals too.
    """
    ein, xp, no, nf, a = w.ein, w.xp, w.no, w.nf, w.act
    bra = ket = xp.zeros_like(f1)
    k = xp.zeros_like(f1)
    if s1 is not None:
        bra = ket = -.5*s1                          # symmetric orthonormalization
        f1 = f1+bra @ w.F+w.F @ ket+_induced(w, ket @ w.occ+w.occ @ bra)
    if w.relaxed or scf:
        x = _vo_solve(w, f1[None, no:, :no], parity)[0]
        k[no:, :no], k[:no, no:] = x, -parity*x.T
        f2 = f1+w.F @ k-k @ w.F+_induced(w, k @ w.occ-w.occ @ k)
        if nf:
            x = -f2[:nf, nf:no]/_core_gap(w)
            y = xp.zeros_like(k)
            y[:nf, nf:no], y[nf:no, :nf] = x, -parity*x.T
            k, f2 = k+y, f2+w.F @ y-y @ w.F
    d0 = (bra-k).T @ w.occ+w.occ @ (ket+k).T
    if w.relaxed:
        f1, bra, ket = f2, bra-k, ket+k
    v = _rotate(w, w.V, bra, ket) if w.relaxed or s1 is not None else None
    if v1 is not None:
        v += v1

    # amplitudes and multipliers
    f = w.F+1j*_STEP*f1
    v = w.V+1j*_STEP*v if v is not None else w.V
    h = f[a, a], v[a, a, a, a]
    zero = xp.zeros_like(w.l[0]), xp.zeros_like(w.l[1])

    def imag(x):
        return tuple(_derivative(xp, y) for y in x)
    t = tuple(x.astype(complex) for x in w.t)
    (t1,), r1 = _linear(w, [imag(cp._residual(cp._SpinOrbital(xp, *h, *t, *zero)))], False)
    t = tuple(x+1j*_STEP*y for x, y in zip(w.t, t1))
    source = imag(_stationarity(cp._SpinOrbital(xp, *h, *t, *zero), *w.l))
    (l1,), r2 = _linear(w, [source], True)

    # densities, each the mean of L and of its complex conjugate
    d, G = imag(_densities(ein, xp, *t, *(x+1j*_STEP*y for x, y in zip(w.l, l1))))
    d1 = xp.zeros_like(w.F)
    d1[a, a] = .5*(d+parity*d.T)
    if w.relaxed:
        G = w.G+1j*_STEP*.5*(G+parity*_swap(G))
        m = _derivative(xp, _orbital_gradient(w, w.D+1j*_STEP*d1, G, f, v))
        d1 = _relax(w, d1, m, parity)
    total = w.D+w.occ
    d1 = d1+bra.T @ total+total @ ket.T
    return d1, d0, max(r1, r2)


def _run(w, key, operators, parity, **kw):
    """AO first-order densities [spin, n, ket, bra] of the state and the SCF."""
    if key not in w.cache:
        out = [_perturb(w, *x, parity, **kw) if isinstance(x, tuple) else
               _perturb(w, x, parity, **kw) for x in operators]
        d, d0 = (np.array([_ao_density(w, x[k]) for x in out]).transpose(1, 0, 3, 2)
                 for k in (0, 1))
        w.cache[key] = d, d0, max(x[2] for x in out)
    return w.cache[key]


def _london(st):
    """Densities in a magnetic field with London orbitals."""
    from .epr_response import _london_fock
    w, mol = st.work, st.mf.mol
    if not w.relaxed:
        raise NotImplementedError("London orbitals need orbitals='relaxed'")
    if mol.has_ecp():
        raise NotImplementedError('London orbitals with an ECP')
    if 'london' in w.cache:
        return w.cache['london']
    nmr._prepare(st.mf, 1e-9, 50, london=True)
    if w.restricted:
        from ._vcd import _fock
        slices = mol.aoslice_by_atom()[:, 2:]
        centers = np.repeat(mol.atom_coords(), slices[:, 1]-slices[:, 0], axis=0)
        f1 = np.repeat(_fock(st.mf, centers, 1., np), 2, axis=0)
        s1 = -mol.intor_asymmetric('int1e_igovlp', 3)
    else:
        f1, s1 = _london_fock(st.mf, 1., 0., 0., np)
    v1 = mol.intor('int2e_ig1', comp=3).reshape(3, *(mol.nao,)*4)
    out = []
    for x in range(3):
        v = _spin_integrals(w, v1[x]+v1[x].transpose(2, 3, 0, 1), -1.)
        out.append(_perturb(w, _spin_matrix(w, f1[:, x]), -1,
                            s1=_spin_matrix(w, (s1[x], s1[x])), v1=v))
    d, d0 = (np.array([_ao_density(w, x[k]) for x in out]).transpose(1, 0, 3, 2) for k in (0, 1))
    w.cache['london'] = d, d0, max(x[2] for x in out)
    return w.cache['london']


# -------------------------------------------------------------- properties
def _open_shell(st, minimum=1):
    if st.work.restricted or st.mf.mol.spin < minimum:
        raise ValueError(f'needs a UHF reference with at least {minimum} unpaired electrons')


def shielding(st, atoms=None, *, points=None):
    """GIAO shielding tensors sigma[k, B, m] in ppm.

    atoms are zero-based (default all), or points are coordinates in bohr.
    Returns the total, its dia- and paramagnetic parts and the SCF value.
    Open-shell results are the orbital part only.
    """
    mol = st.mf.mol
    atoms, coords = nmr._points(mol, atoms, points)
    d, d0, residual = _london(st)
    dia, para = nmr._expectation(mol, st.dm.sum(axis=0), .5*d.sum(axis=0), coords)
    scf = st.mf.make_rdm1()
    scf = scf if scf.ndim == 2 else scf.sum(axis=0)
    scf = sum(nmr._expectation(mol, scf, .5*d0.sum(axis=0), coords))
    total = dia+para
    return dict(atoms=atoms, coords=coords, total=total, dia=dia, para=para, scf=scf,
                isotropic=np.trace(total, axis1=1, axis2=2)/3, residual=max(residual, st.residual))


def _mean_field(st, name):
    """(P, P_s) of the density that defines the spin-orbit mean field."""
    if name not in ('scf', 'correlated'):
        raise ValueError("mean_field must be 'scf' or 'correlated'")
    d = np.asarray(st.mf.make_rdm1()) if name == 'scf' else st.dm
    return d[0]+d[1], d[0]-d[1]


def g_tensor(st, origin=None, *, soc='exact', mean_field='scf', gauge_2e=True,
             g_factor=nist.G_ELECTRON):
    """g matrix, a :class:`electrolites.epr_response.GTensor`.

    origin is 'giao' (default for relaxed orbitals), 'spin' (default for fixed
    orbitals), 'charge', 'nuclear' or coordinates in bohr. 'spin' and 'charge'
    refer to the SCF density. The spin-orbit mean field is built from the 'scf'
    or the 'correlated' density (mean_field). soc and gauge_2e are those of
    :func:`electrolites.epr_response.g_tensor`, without 'spin-resolved'.
    """
    from . import epr_response as epr
    _open_shell(st)
    if soc == 'spin-resolved':
        raise NotImplementedError("soc='spin-resolved' for correlated densities")
    mol, w = st.mf.mol, st.work
    if mol.has_ecp():
        raise NotImplementedError('the gauge correction of an ECP is not available')
    dm, _ = _mean_field(st, mean_field)
    if origin is None:
        origin = 'giao' if w.relaxed else 'spin'
    if isinstance(origin, str) and origin == 'giao':
        point = None
        d, d0, residual = _london(st)
    else:
        point = epr._origin(mol, *_mean_field(st, 'scf'), origin)
        with mol.with_common_orig(point):
            f1 = -.5*mol.intor('int1e_cg_irxp', comp=3, hermi=2)
        d, d0, residual = _run(w, ('field', *point), [_spin_matrix(w, (x, x)) for x in f1], -1,
                               scf=True)
    if mean_field == 'correlated':
        d0 = d
    spin_density = st.dm[0]-st.dm[1]
    parts = epr._g_parts(st.mf, dm, spin_density, spin_density, d, d0, point, soc, gauge_2e)
    return epr._g_result(parts, .5*mol.spin, g_factor, point, max(residual, st.residual))


def hyperfine(st, atoms=None, *, soc='exact', mean_field='scf', g_factors=None,
              g_factor=nist.G_ELECTRON):
    """Hyperfine tensors in MHz, the list of :func:`electrolites.efg_hfc.hfc`.

    Contact and dipolar terms use the spin density of the state. soc selects
    the operator of the second-order term A_orb, None omits it. A_total is the sum.
    g_factor scales all contributions, leaving the spin density unchanged.
    """
    from . import efg_hfc, epr_response
    _open_shell(st)
    mol, w = st.mf.mol, st.work
    out = efg_hfc.hfc(st.mf, atoms, dm=st.dm, g_factors=g_factors)
    if g_factor != nist.G_ELECTRON:
        for r in out:
            for k in ('A_iso', 'A_dip', 'A'):
                r[k] *= g_factor/nist.G_ELECTRON
            r['principal_dip'] = np.linalg.eigvalsh(r['A_dip'])
    if soc is None:
        return out
    if soc == 'spin-resolved':
        raise NotImplementedError("soc='spin-resolved' for correlated densities")
    z = epr_response._spin_orbit(st.mf, *_mean_field(st, mean_field), soc)
    d, _, residual = _run(w, ('soc', soc, mean_field),
                          [_spin_matrix(w, .5*z[:, x]) for x in range(3)], -1)
    orb = epr_response.orbital_hyperfine(mol, [r['atom'] for r in out], d.sum(axis=0),
                                         .5*mol.spin, [r['g_N'] for r in out], g_factor)
    for r, a in zip(out, orb):
        r['A_orb'], r['A_total'], r['residual'] = a, r['A']+a, max(residual, st.residual)
    return out


def hyperfine_gauge(st, atoms=None, *, charges=None, g_factors=None,
                    g_factor=nist.G_ELECTRON, nquad=100):
    """Intersite one-electron gauge correction, A[spin, nucleus] in MHz.

    This term accompanies the second-order hyperfine term for a remote
    nucleus. It is returned separately from :func:`hyperfine`. The SOC field
    of the target nucleus itself is omitted (singular for point nuclei).
    Use bare charges with the one-electron SOC operator. Explicit charges
    replace the nuclear charges for effective-charge models. No two-electron
    gauge or mean-field exchange response is included here.

    Returns :class:`electrolites.epr_response.HyperfineGauge`. nquad is the
    radial quadrature order for each pair of distinct centres.
    """
    _open_shell(st)
    return intersite(st.mf.mol, st.dm[0]-st.dm[1], st.residual, atoms, charges,
                     g_factors, g_factor, nquad)


def _quintet_density(st):
    """q[m, n, k, l] = <2 sz sz - sx sx - sy sy> for (mn|kl) in the AO basis."""
    w = st.work
    ein, xp, n = w.ein, w.xp, len(w.eps)
    a = w.act
    G = _antisymmetrize(ein('pr,qs->pqrs', .5*w.occ+w.D, w.occ))
    G[a, a, a, a] += w.G
    nao = w.c[0].shape[0]
    ca = xp.zeros((2, nao, n))
    for s in (0, 1):
        ca[s][:, w.index[s]] = w.c[s]
    q = 0.
    for spins, f in (((0, 0, 0, 0), .5), ((1, 1, 1, 1), .5), ((0, 1, 0, 1), -.5),
                     ((1, 0, 1, 0), -.5), ((0, 1, 1, 0), -.5), ((1, 0, 0, 1), -.5)):
        x = G
        for s in spins:
            i = w.index[s]
            x = ein('pqrs,mp->qrsm', x[i], w.c[s])
        q = q+f*x.transpose(0, 2, 1, 3)
    return host(q)


def zfs_spin_spin(st, *, g_factor=nist.G_ELECTRON):
    """First-order spin-spin D tensor from the two-particle density of the state.

    Returns a :class:`electrolites.epr_response.ZFS` with this contribution alone.
    """
    from . import epr_response
    _open_shell(st, 2)
    mol = st.mf.mol
    q = _quintet_density(st)
    q = q+q.transpose(1, 0, 2, 3)
    q = q+q.transpose(0, 1, 3, 2)               # derivatives of both factors
    t, loc = np.zeros(9), mol.ao_loc
    for i in range(mol.nbas):
        v = mol.intor('int2e_ip1ip2', comp=9, shls_slice=(i, i+1)+(0, mol.nbas)*3)
        t += v.reshape(9, -1) @ q[loc[i]:loc[i+1]].ravel()
    t = t.reshape(3, 3)
    s = .5*mol.spin
    t = .5*(t+t.T)*(g_factor*nist.ALPHA)**2/(8*s*(2*s-1))
    return epr_response._zfs_result({'spin_spin': t}, st.residual)


def _moment_response(w, b, label, ops, spin):
    """Real coefficient of the spin or imaginary orbital density response."""
    key = label, b
    sign = -1 if spin else 1
    ops = (_spin_matrix(w, (x, sign*x)) for x in ops)
    d, _, res = _run(w, key, ops, -sign)
    return d[0]+sign*d[1], res


def _spin_axis(axis):
    """Normalize a real quantization direction without overflow or underflow."""
    if axis is None:
        return None
    a = host(axis)
    if (a.shape != (3,) or a.dtype.kind not in 'fiu' or not np.isfinite(a).all()
            or not np.any(a)):
        raise ValueError('spin_axis must be a finite nonzero real 3-vector')
    a = a.astype(np.result_type(a.dtype, float))
    a /= np.max(abs(a))
    return np.asarray(a/np.linalg.norm(a), dtype=float)


def _spin_pairs(w, pairs, terms, axis):
    """Fixed-M_S scalar-operator response, with both orders of each cross term.

    The first two coefficient indices are nuclear direction and electronic
    spin direction. The last index labels a scalar spatial operator. The
    coupled equations never mix alpha and beta spin orbitals.
    """
    fc, sd = 'fc' in terms, 'sd' in terms
    names = ('fc',) if fc else ()
    if sd:
        names += tuple('sd_'+'xyz'[x]+'xyz'[y] for x, y in nmr._SD)
    n = len(names)
    select = slice(0 if fc else 1, None if sd else 1)
    ops = {a: nmr._spin_operators(w.mol, w.mol.atom_coord(a))[select]
           for a in {k for pair in pairs for k in pair}}
    raw = np.empty((len(pairs), n, n))
    residual = 0.
    for i, (a, b) in enumerate(pairs):
        if fc:
            d, r = _moment_response(w, b, 'contact', ops[b][:1], True)
            raw[i, :, 0] = np.einsum('xij,ij->x', ops[a], d[0])
            residual = max(residual, r)
        if sd:
            d, r = _moment_response(w, b, 'sd', ops[b][int(fc):], True)
            raw[i, :, int(fc):] = np.einsum('xij,yij->xy', ops[a], d)
            residual = max(residual, r)

    # I sums three independent collinear projections. A fixed quantization
    # axis n uses n n^T. Only a spin singlet permits reconstruction by isotropy.
    metric = np.eye(3) if axis is None else np.outer(axis, axis)

    def contract(left, right):
        return np.einsum('xpu,pq,auv,yqv->axy', left, metric, raw, right)

    parts = {}
    if fc:
        f = np.zeros((3, 3, n))
        f[:, :, 0] = np.eye(3)
        parts['fc'] = contract(f, f)
    if sd:
        t = np.zeros((3, 3, n))
        for i, (x, p) in enumerate(nmr._SD, start=int(fc)):
            t[x, p, i] = t[p, x, i] = 1.
        parts['sd'] = contract(t, t)
        if fc:
            parts['fc_sd'] = contract(f, t)+contract(t, f)
    return parts, raw, names, residual


def spin_spin(st, pairs=None, *, terms=('fc',), g_factors=None, nquad=100,
              spin_response='auto', spin_axis=None):
    """Indirect nuclear spin couplings by static CC response.

    pairs are zero-based (default all). g_factors maps an atom to its nuclear g
    factor. The default gives Fermi contact only. Use terms=J_TERMS to include
    the diamagnetic and paramagnetic spin-orbit terms, spin dipole and the
    FC–SD cross term. nquad is the radial quadrature size for DSO.

    'auto' retains the usual singlet spin tensor and the open-shell scalar
    longitudinal FC. For open-shell or broken-symmetry SD explicitly select
    spin_response='longitudinal'. This differentiates at fixed M_S. A real
    spin_axis projects both spin operators onto the same normalized direction.
    Without an axis the result sums the three collinear projections, as in
    nmr.spin_spin. Neither choice includes transverse spin-flip response.

    J (Hz) and K (1e19 T^2/J) are dictionaries of tensors [pair, first, second],
    with their traces divided by three in J_iso and K_iso. J_fc and K_fc give
    the scalar contact derivative before any axis projection. In longitudinal
    mode J_spin and K_spin are the scalar-operator response matrices in the
    order spin_operators on both nuclei, independent of spin_axis.
    """
    mol, w = st.mf.mol, st.work
    terms = (terms,) if isinstance(terms, str) else tuple(terms)
    if not terms or not set(terms) <= set(J_TERMS):
        raise ValueError(f'terms must be chosen from {J_TERMS}')
    _quadrature(nquad)
    has_spin = 'fc' in terms or 'sd' in terms
    if spin_response not in ('auto', 'longitudinal'):
        raise ValueError("spin_response must be 'auto' or 'longitudinal'")
    if spin_response == 'longitudinal':
        if not has_spin:
            raise ValueError("spin_response='longitudinal' requires fc or sd")
        spin_axis = _spin_axis(spin_axis)
    elif spin_axis is not None:
        raise ValueError("spin_axis requires spin_response='longitudinal'")
    elif 'sd' in terms and (mol.spin or (not w.restricted and st.mf.spin_square()[0] > 1e-8)):
        raise NotImplementedError("SD nuclear couplings need a closed-shell reference or "
                                  "explicit spin_response='longitudinal' for fixed M_S")
    pairs = nmr._pairs(mol, pairs)
    g = nmr.atom_gyro_list(mol)
    for a, value in (g_factors or {}).items():
        g[a] = value
    coords = mol.atom_coords()
    atoms = {a for pair in pairs for a in pair}
    pso = {a: nmr._pso(mol, coords[a]) for a in atoms if 'pso' in terms}
    parts = {t: np.empty((len(pairs), 3, 3)) for t in terms if t in ('pso', 'dso')}
    residual = st.residual
    for i, (a, b) in enumerate(pairs):
        if 'dso' in terms:
            parts['dso'][i] = _diamagnetic(mol, st.dm.sum(axis=0), coords[a], coords[b], nquad)
        if 'pso' in terms:
            d, r = _moment_response(w, b, 'pso', pso[b], False)
            # i² cancels the transpose of the antisymmetric operator in Tr(hD).
            parts['pso'][i] = np.einsum('xij,yij->xy', pso[a], d)
            residual = max(residual, r)
    if has_spin:
        spin, raw, names, r = _spin_pairs(w, pairs, terms, spin_axis)
        parts.update(spin)
        residual = max(residual, r)
    parts['total'] = sum(parts.values())
    unit = nist.HARTREE2J*(.5*nist.E_MASS/nist.PROTON_MASS)**2*nist.ALPHA**4
    gg = np.array([g[a]*g[b] for a, b in pairs])[:, None, None]
    j = {t: v*unit/nist.PLANCK*gg for t, v in parts.items()}
    k = {t: v*unit/nist.NUC_MAGNETON**2*1e-19 for t, v in parts.items()}
    out = dict(pairs=pairs, J=j, K=k, g_factors=g, residual=residual,
               J_iso={t: np.trace(v, axis1=1, axis2=2)/3 for t, v in j.items()},
               K_iso={t: np.trace(v, axis1=1, axis2=2)/3 for t, v in k.items()},
               backend='cpu' if w.xp is np else 'gpu')
    if spin_response == 'longitudinal':
        out.update(spin_response=spin_response, spin_axis=spin_axis, spin_operators=names,
                   J_spin=raw*unit/nist.PLANCK*gg, K_spin=raw*unit/nist.NUC_MAGNETON**2*1e-19)
    if 'fc' in terms:
        if spin_response == 'longitudinal':
            out.update(J_fc=out['J_spin'][:, 0, 0], K_fc=out['K_spin'][:, 0, 0])
        else:
            out.update(J_fc=j['fc'][:, 0, 0], K_fc=k['fc'][:, 0, 0])
    return out
