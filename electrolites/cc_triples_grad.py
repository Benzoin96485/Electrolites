"""Relaxed densities, dipole moments and nuclear gradients of the iterative
coupled-cluster models of ``cc_triples``: CC2, CC3, CCSDT-1a/1b/2/3/4 and
CCSDT (roadmap E04; docs/M6_CC_TRIPLES_GRAD.md).

    from electrolites import cc_triples_grad
    r = cc_triples_grad.kernel(mf, 'cc3', frozen=1)
    r.de, r.dipole, r.dm1

The Lagrangian is L = E(t) + <l| R(t)>. The residuals R are written once, as
contractions of spin-orbital tensors stored by spin blocks. A small tape
records them, and its reverse pass gives dL/dt (the multiplier equations) and
dL/dF, dL/dV (the densities). There is no second set of equations. The
orbital response and the integral derivatives come from ``cc_family_grad``.
"""
from itertools import product
from types import SimpleNamespace

import numpy as np
from pyscf import lib
from pyscf.lib import logger

from . import cc_family as cf
from . import cc_family_grad as cg
from ._population import array_module, host
from .cc_family_grad import Result
from .cc_triples import _TRIPLES

__all__ = ['Result', 'kernel', 'METHODS']

METHODS = ('cc2', 'cc3', 'ccsdt-1a', 'ccsdt-1b', 'ccsdt-2', 'ccsdt-3', 'ccsdt-4', 'ccsdt')
_FLIP = str.maketrans('ab', 'ba')
# sum over unique amplitudes = _WEIGHT times the sum over all
_WEIGHT = {1: 1., 2: 1/4, 3: 1/36}
_COPIES = 12, 14                # arrays of the size of T3 and of <pq||rs> at the peak


# ---------------------------------------------------- spin-blocked tensors
class Tensor:
    """Blocks {spins: array}, e.g. 'abab'. With ``flip`` (closed shells) only the
    blocks that start with 'a' are stored, the others are equal to them."""

    def __init__(self, flip, blocks=None):
        self.flip, self.b = flip, {} if blocks is None else blocks

    def key(self, k):
        return k.translate(_FLIP) if self.flip and k[0] == 'b' else k

    def __getitem__(self, k):
        return self.b[self.key(k)]

    def items(self):
        """All blocks, also the ones that are not stored."""
        for k, x in self.b.items():
            yield k, x
            if self.flip:
                yield k.translate(_FLIP), x

    def add(self, k, x, factor=1., own=False):
        """self[k] += factor x for a stored key k. ``own``: x may be kept."""
        if k in self.b:
            self.b[k] += x if factor == 1 else factor*x
        else:
            self.b[k] = x if own and factor == 1 else factor*x

    def map(self, fn):
        return Tensor(self.flip, {k: fn(k, x) for k, x in self.b.items()})

    def dot(self, other):
        n = 2 if self.flip else 1
        return n*sum(float((x*other.b[k]).sum()) for k, x in self.b.items() if k in other.b)


def _contract(script, x, y, out, factor):
    """out += factor einsum(script, x, y), summed over the spins."""
    left, z = script.split('->')
    x_, y_ = left.split(',')
    shared = [(x_.index(c), y_.index(c)) for c in x_ if c in y_]
    where = [(0, x_.index(c)) if c in x_ else (1, y_.index(c)) for c in z]
    table = {}
    for k, b in y.items():
        table.setdefault(''.join(k[j] for _, j in shared), []).append((k, b))
    for k, a in x.items():
        for m, b in table.get(''.join(k[i] for i, _ in shared), ()):
            s = ''.join((k, m)[w][i] for w, i in where)
            if out.key(s) == s and a.size and b.size:
                ein = lib.einsum if array_module(a) is np else array_module(a).einsum
                out.add(s, ein(script, a, b), factor, own=True)


def _transpose(x, perm):
    """The tensor x.transpose(perm)."""
    out = Tensor(x.flip)
    for k in x.b:
        s = ''.join(k[i] for i in perm)
        for new in {s, s.translate(_FLIP)} if x.flip else (s,):
            if out.key(new) == new:
                old = [None]*len(perm)
                for i, p in enumerate(perm):
                    old[p] = new[i]
                out.b[new] = x[''.join(old)].transpose(perm)
    return out


# -------------------------------------------------------------- the tape
class _Var:
    """A tensor of the tape and its derivative."""

    def __init__(self, x):
        self.x, self.g = x, None


class _Tape:
    """Contractions and their reverse pass."""

    def __init__(self, flip, record=True):
        self.flip, self.record, self.ops = flip, record, []

    def new(self):
        v = _Var(Tensor(self.flip))
        self._push('new', v)
        return v

    def _push(self, *op):
        if self.record:
            self.ops.append(op)

    def ein(self, script, x, y, factor=1., out=None):
        """out += factor einsum(script, x, y)."""
        out = self.new() if out is None else out
        _contract(script, x.x, y.x, out.x, factor)
        self._push('ein', out, x, y, script, factor)
        return out

    def add(self, out, x, factor=1., perm=None):
        """out += factor x.transpose(perm)."""
        z = x.x if perm is None else _transpose(x.x, perm)
        for k, b in z.b.items():
            out.x.add(k, b, factor)
        self._push('add', out, x, factor, perm)
        return out

    def cut(self, x, spaces, nocc):
        """The block x[spaces], e.g. 'ovvv', as a view."""
        out = self.new()
        for k, b in x.x.b.items():
            out.x.b[k] = b[_slices(k, spaces, nocc)]
        self._push('cut', out, x, spaces, nocc)
        return out

    def put(self, x, spaces, dims, nocc):
        """The matrix over all orbitals with the block x[spaces]."""
        out = self.new()
        for k, b in x.x.b.items():
            y = array_module(b).zeros([dims[s] for s in k])
            y[_slices(k, spaces, nocc)] = b
            out.x.b[k] = y
        self._push('put', out, x, spaces, nocc)
        return out

    def antisymmetrize(self, x, *swaps, out=None):
        """out += prod (1 - sum of the transpositions in each group) x. The
        value of x is dropped, the reverse pass does not need it."""
        for n, group in enumerate(swaps):
            y = self.new() if out is None or n+1 < len(swaps) else out
            self.add(y, x)
            for i, j in group if x.x.b else ():
                self.add(y, x, -1., _swap(i, j, len(next(iter(x.x.b)))))
            x.x = Tensor(self.flip)
            x = y
        return x

    def reverse(self, seeds, wanted):
        """Derivatives of sum factor <seed|var> over ``seeds`` (var, seed, factor)
        with respect to the ``wanted`` variables."""
        need = {id(v) for v in wanted}
        for op in self.ops:
            if any(id(v) in need for v in op[2:] if isinstance(v, _Var)):
                need.add(id(op[1]))
        for v in wanted:
            v.g = Tensor(self.flip)
        for v, g, factor in seeds:
            v.g = g.map(lambda k, b: factor*b)
        for kind, out, *args in reversed(self.ops):
            g = out.g
            if kind == 'new':
                out.g = None
                continue
            for x in args[:2]:
                if isinstance(x, _Var) and id(x) in need and x.g is None:
                    x.g = Tensor(self.flip)
            if g is None or id(out) not in need:
                continue
            if kind == 'ein':
                x, y, script, factor = args
                left, z = script.split('->')
                x_, y_ = left.split(',')
                if id(x) in need:
                    _contract(f'{z},{y_}->{x_}', g, y.x, x.g, factor)
                if id(y) in need:
                    _contract(f'{z},{x_}->{y_}', g, x.x, y.g, factor)
            elif id(args[0]) not in need:
                continue
            elif kind == 'add':
                x, factor, perm = args
                z = g if perm is None else _transpose(g, perm)      # an involution
                for k, b in z.b.items():
                    x.g.add(k, b, factor)
            elif kind == 'put':
                x, spaces, nocc = args
                for k, b in g.b.items():
                    x.g.add(k, b[_slices(k, spaces, nocc)])
            else:
                x, spaces, nocc = args
                for k, b in g.b.items():
                    if k not in x.g.b:
                        x.g.b[k] = array_module(b).zeros(x.x.b[k].shape)
                    x.g.b[k][_slices(k, spaces, nocc)] += b
        result = [v.g for v in wanted]
        for v in [v for op in self.ops for v in op[1:] if isinstance(v, _Var)]:
            v.g = None
        return result


def _swap(i, j, n):
    perm = list(range(n))
    perm[i], perm[j] = j, i
    return tuple(perm)


def _slices(k, spaces, nocc):
    return tuple(slice(nocc[s]) if p == 'o' else slice(nocc[s], None)
                 for s, p in zip(k, spaces))


# ----------------------------------------------------- residual equations
_IJ, _AB = ((0, 1),), ((2, 3),)                             # P(ij), P(ab)
_IJK, _ABC = ((0, 1), (0, 2)), ((3, 4), (3, 5))             # P(i/jk), P(a/bc)


class _Hamiltonian:
    """F_pq and <pq||rs> (p, q creators), and their blocks."""

    def __init__(self, tape, f, v, nocc):
        self.tape, self.f, self.v, self.nocc, self.cache = tape, f, v, nocc, {}

    def __getitem__(self, spaces):
        if spaces not in self.cache:
            x = self.f if len(spaces) == 2 else self.v
            self.cache[spaces] = self.tape.cut(x, spaces, self.nocc)
        return self.cache[spaces]

    def dressed(self, t1, dims):
        """exp(-T1) H exp(T1)."""
        tape = self.tape
        t = tape.put(t1, 'ov', dims, self.nocc)
        f = tape.add(tape.new(), self.f)
        tape.ein('pkqc,kc->pq', self.v, t, out=f)
        f = tape.ein('kp,kq->pq', t, f, -1., tape.add(tape.new(), f))
        f = tape.ein('pc,qc->pq', f, t, 1., tape.add(tape.new(), f))
        v = self.v
        for script, sign in (('kp,kqrs->pqrs', -1.), ('kq,pkrs->pqrs', -1.),
                             ('rc,pqcs->pqrs', 1.), ('sc,pqrc->pqrs', 1.)):
            v = tape.ein(script, t, v, sign, tape.add(tape.new(), v))
        return _Hamiltonian(tape, f, v, self.nocc)


def _pair_terms(tape, h, t2, with_t2=True):
    """The one-particle and ladder intermediates F_ae, F_mi, W_mnij, W_abef and
    the ring W_mbej without its T2 part. ``with_t2`` adds the terms V T2."""
    x = SimpleNamespace(vv=h['vv'], oo=h['oo'], oooo=h['oooo'])
    if with_t2:
        v = h['oovv']
        x.vv = tape.ein('mnaf,mnef->ae', t2, v, -.5, tape.add(tape.new(), x.vv))
        x.oo = tape.ein('inef,mnef->mi', t2, v, .5, tape.add(tape.new(), x.oo))
        x.oooo = tape.ein('mnef,ijef->mnij', v, t2, .5, tape.add(tape.new(), x.oooo))
    return x


def _singles(tape, h, t2, t3):
    r = tape.add(tape.new(), h['vo'], 1., (1, 0))
    tape.ein('imae,me->ia', t2, h['ov'], 1., r)
    tape.ein('imef,amef->ia', t2, h['vovv'], .5, r)
    tape.ein('mnae,mnie->ia', t2, h['ooov'], -.5, r)
    if t3 is not None:
        tape.ein('imnaef,mnef->ia', t3, h['oovv'], .25, r)
    return r


def _doubles(tape, h, w, bare, hx, t2, t3):
    """``w`` None: CC2. ``hx`` is the Hamiltonian that acts on T3."""
    r = tape.add(tape.new(), h['vvoo'], 1., (2, 3, 0, 1))
    f = bare if w is None else w
    vv, oo = (f['vv'], f['oo']) if w is None else (w.vv, w.oo)
    ab = tape.ein('ijae,be->ijab', t2, vv)
    ij = tape.ein('imab,mj->ijab', t2, oo, -1.)
    if w is not None:
        tape.ein('mnab,mnij->ijab', t2, w.oooo, .5, r)
        tape.ein('ijef,abef->ijab', t2, h['vvvv'], .5, r)
        ring = tape.add(tape.new(), h['ovvo'])
        tape.ein('jnfb,mnef->mbej', t2, h['oovv'], -.5, ring)
        tape.antisymmetrize(tape.ein('imae,mbej->ijab', t2, ring), _IJ, _AB, out=r)
    if t3 is not None:
        tape.ein('ijmabe,me->ijab', t3, hx['ov'], 1., r)
        tape.ein('ijmaef,bmef->ijab', t3, hx['vovv'], .5, ab)
        tape.ein('imnabe,mnje->ijab', t3, hx['ooov'], -.5, ij)
    tape.antisymmetrize(ab, _AB, out=r)
    tape.antisymmetrize(ij, _IJ, out=r)
    return r


def _triples(tape, h, linear, w, t2, t3, quadratic, cubic):
    """<mu3|[H, T2] + 1/2 [[H, T2], T2] ('quadratic') + [[H, T2], T3] ('cubic')|0>
    and the terms linear in T3 with the Hamiltonian ``linear`` and the
    intermediates ``w``. ``linear`` None: the Fock operator only."""
    vvvo = tape.add(tape.new(), h['vvvo'])                  # W_bcei
    ovoo = tape.add(tape.new(), h['ovoo'])                  # W_majk
    if quadratic:
        tape.ein('imbc,me->bcei', t2, h['ov'], 1., vvvo)
        tape.ein('mnbc,mnei->bcei', t2, h['oovo'], .5, vvvo)
        tape.antisymmetrize(tape.ein('imbf,mcef->bcei', t2, h['ovvv']), ((0, 1),), out=vvvo)
        tape.ein('jkef,maef->majk', t2, h['ovvv'], .5, ovoo)
        tape.antisymmetrize(tape.ein('jnae,mnke->majk', t2, h['ooov'], -1.), ((2, 3),), out=ovoo)
    if cubic:
        tape.ein('imnbcf,mnef->bcei', t3, h['oovv'], .5, vvvo)
        tape.ein('jknaef,mnef->majk', t3, h['oovv'], -.5, ovoo)
    r = tape.new()
    x = tape.ein('jkae,bcei->ijkabc', t2, vvvo)
    tape.ein('imbc,majk->ijkabc', t2, ovoo, -1., x)
    if linear is not None:
        ring = linear['ovvo']
        if cubic:
            ring = tape.add(tape.new(), ring)
            tape.ein('infa,mnef->maei', t2, h['oovv'], -1., ring)
        tape.ein('jkmbce,maei->ijkabc', t3, ring, 1., x)
    tape.antisymmetrize(x, _IJK, _ABC, out=r)
    x = tape.ein('ijkebc,ae->ijkabc', t3, w.vv)
    if linear is not None:
        vvvv = linear['vvvv']
        if cubic:
            vvvv = tape.add(tape.new(), vvvv)
            tape.ein('mnbc,mnef->bcef', t2, h['oovv'], .5, vvvv)
        tape.ein('ijkaef,bcef->ijkabc', t3, vvvv, .5, x)
    tape.antisymmetrize(x, _ABC, out=r)
    x = tape.ein('mjkabc,mi->ijkabc', t3, w.oo, -1.)
    if linear is not None:
        tape.ein('imnabc,mnjk->ijkabc', t3, w.oooo, .5, x)
    tape.antisymmetrize(x, _IJK, out=r)
    return r


def _residuals(tape, model, f, v, t, dims, nocc):
    """The residuals [R1, R2(, R3)] of a model and V_oovv."""
    bare = _Hamiltonian(tape, f, v, nocc)
    h = bare.dressed(t[0], dims)
    if model == 'cc2':
        return [_singles(tape, h, t[1], None),
                _doubles(tape, h, None, bare, None, t[1], None)], h['oovv']
    t1, t2, t3 = t
    w = _pair_terms(tape, h, t2)
    r = [_singles(tape, h, t2, t3),
         _doubles(tape, h, w, bare, bare if model == 'ccsdt-1a' else h, t2, t3)]
    dress, quadratic = _TRIPLES[model]
    linear = None
    if model == 'ccsdt':
        linear, wx = h, w
    else:
        wx = _pair_terms(tape, bare, t2, False)
        if model == 'ccsdt-4':
            linear = bare
    r.append(_triples(tape, h if dress else bare, linear, wx, t2, t3, quadratic,
                      model == 'ccsdt'))
    return r, h['oovv']


# ------------------------------------------------------------- equations
class _Equations:
    """The amplitude and multiplier equations of one model."""

    def __init__(self, xp, model, ints, eps, nocc, restricted):
        self.xp, self.model, self.flip, self.nocc = xp, model, restricted, dict(zip('ab', nocc))
        self.dims = {s: len(e) for s, e in zip('ab', eps)}
        self.eps = {s: xp.asarray(e) for s, e in zip('ab', eps)}
        self.f = _Var(Tensor(restricted, {2*s: xp.diag(self.eps[s])
                                          for s in ('a' if restricted else 'ab')}))
        self.v = _Var(self._integrals(ints))
        self.gap = [self._gap(n) for n in ((1, 2) if model == 'cc2' else (1, 2, 3))]

    def _integrals(self, ints):
        """<pq||rs> of all spin blocks."""
        out = Tensor(self.flip)
        for s, u in ('aa', 'ab') if self.flip else ('aa', 'ab', 'bb'):
            m, n = (slice(0, self.dims[x]) for x in (s, u))
            g = self.xp.asarray(ints._get('ab'.index(s), m, m, 'ab'.index(u), n, n))
            g = g.transpose(0, 2, 1, 3)
            if s == u:
                out.b[4*s] = g-g.transpose(0, 1, 3, 2)
                continue
            out.b['abab'], out.b['abba'] = g.copy(), -g.transpose(0, 1, 3, 2)
            if not self.flip:
                out.b['baba'], out.b['baab'] = g.transpose(1, 0, 3, 2), -g.transpose(1, 0, 2, 3)
        return out

    def _gap(self, n):
        """e_i + ... - e_a - ... of the n-fold excitations."""
        out = Tensor(self.flip)
        for k in map(''.join, product('ab', repeat=2*n)):
            if sorted(k[:n]) != sorted(k[n:]) or out.key(k) != k:
                continue
            d = 0.
            for i, s in enumerate(k):
                e = self.eps[s][_slices(s, 'o' if i < n else 'v', self.nocc)]
                d = d+(e if i < n else -e).reshape([-1 if j == i else 1 for j in range(2*n)])
            out.b[k] = d
        return out

    def start(self):
        """First-order doubles."""
        t = [d.map(lambda k, x: self.xp.zeros(x.shape)) for d in self.gap]
        for k, x in t[1].b.items():
            x += self.v.x[k][_slices(k, 'oovv', self.nocc)]/self.gap[1].b[k]
        return t

    def evaluate(self, t, record=False):
        """Correlation energy, residuals and the tape."""
        tape, t = _Tape(self.flip, record), [_Var(x) for x in t]
        r, v = _residuals(tape, self.model, self.f, self.v, t, self.dims, self.nocc)
        w = tape.ein('klcd,ld->kc', v, t[0])
        tape.energy = [(v, t[1].x, .25), (w, t[0].x, .5)]           # seeds of E
        tape.explicit = [(t[0], w.x, .5), (t[1], v.x, .25)]         # dE/dt at fixed v, w
        e = sum(c*x.x.dot(y) for x, y, c in tape.energy)
        tape.t, tape.r = t, r
        return e, [x.x for x in r], tape

    def step(self, r):
        """Quasi-Newton update of residuals."""
        out = []
        for x, d in zip(r, self.gap):
            out.append(d.map(lambda k, y: x.b[k]/y if k in x.b else self.xp.zeros(y.shape)))
        return out

    def seeds(self, tape, lam):
        return tape.energy+[(r, x, _WEIGHT[n+1]) for n, (r, x) in enumerate(zip(tape.r, lam))]

    def stationarity(self, tape, lam):
        """dL/dt, projected on antisymmetric amplitudes."""
        g = tape.reverse(self.seeds(tape, lam), tape.t)
        for var, y, c in tape.explicit:
            n = tape.t.index(var)
            for k, b in y.b.items():
                g[n].add(k, b, c)
        return [_projected(x, n+1, 1/_WEIGHT[n+1]) for n, x in enumerate(g)]

    def solve(self, residual, x, conv_tol, conv_tol_normt, max_cycle, diis_space, log, what):
        """x with residual(x) = (value, r) and r = 0, by DIIS."""
        diis = lib.diis.DIIS()
        diis.space, old = diis_space, np.inf
        for cycle in range(1, max_cycle+1):
            value, r = residual(x)
            change = self.step(r)
            r = None
            norm = sum(y.dot(y)*_WEIGHT[n+1] for n, y in enumerate(change))**.5
            log.info('%s %s cycle %d  E = %.12f  |change| = %.3e', self.model, what, cycle,
                     value, norm)
            if norm < conv_tol_normt and abs(value-old) < conv_tol:
                return x, value, norm, True
            old = value
            blocks = [(y.b, k) for y in x for k in y.b]
            # PySCF's DIIS drops overlaps below 1e-14, hence the scale
            vec = np.concatenate([1e4*host(y.b[k]+z.b[k]).ravel()
                                  for y, z in zip(x, change) for k in y.b])
            change, vec, n = None, diis.update(vec), 0
            for b, k in blocks:
                m = b[k].size
                b[k] = self.xp.asarray(1e-4*vec[n:n+m]).reshape(b[k].shape)
                n += m
        log.warn('%s %s not converged', self.model, what)
        return x, value, norm, False


def _projected(x, n, factor):
    """factor times the antisymmetric part in the first and in the last n indices."""
    for first in range(0, 2*n, n):
        for m in range(1, n):
            new = x.map(lambda k, b: b.copy())
            for i in range(m):
                for k, b in _transpose(x, _swap(first+i, first+m, 2*n)).b.items():
                    new.add(k, b, -1.)
            x, factor = new, factor/(m+1)
    return x.map(lambda k, b: factor*b)


def _density(eq, tape, lam, bar):
    """dL/dF_oo, dL/dF_vv per spin. dL/d(pq|rs) goes to ``bar``."""
    f, v = tape.reverse(eq.seeds(tape, lam), [eq.f, eq.v])
    v = _projected(v, 2, 2.)
    for s, u in product((0, 1), repeat=2):
        k = ('ab'[s]+'ab'[u])*2
        if v.key(k) in v.b:
            m, n = slice(0, eq.dims['ab'[s]]), slice(0, eq.dims['ab'[u]])
            bar.add(s, m, m, u, n, n, host(v[k].transpose(0, 2, 1, 3)))
    out = [[], []]
    for s in 'ab':
        g, no = host(f[2*s]), eq.nocc[s]
        out[0].append(.5*(g+g.T)[:no, :no])
        out[1].append(.5*(g+g.T)[no:, no:])
    return out


# ---------------------------------------------------------------- driver
def memory(model, nocc, nmo, restricted):
    """Estimated bytes of the correlated part."""
    (no, mo), (nv, mv) = nocc, [n-k for n, k in zip(nmo, nocc)]
    if restricted:
        t3 = (no*nv)**3*10
        v = 3*nmo[0]**4
    else:
        a, b = no*nv, mo*mv
        t3 = a**3+9*a*a*b+9*a*b*b+b**3
        v = nmo[0]**4+4*nmo[0]**2*nmo[1]**2+nmo[1]**4
    return 8.*(_COPIES[0]*(model != 'cc2')*t3+_COPIES[1]*v)


def kernel(mf, method, *, frozen=0, auxbasis=None, gradient=True, device=None, conv_tol=1e-10,
           conv_tol_normt=1e-8, max_cycle=100, diis_space=8, z_tol=1e-8, max_memory=None,
           verbose=None):
    """Relaxed density, dipole moment and nuclear gradient of one of METHODS on a
    converged RHF or UHF.

    ``frozen`` is the number of frozen core orbitals per spin. ``auxbasis``
    fits the integrals of the correlation part (None: exact). ``device``
    'cpu' or 'gpu' solves the amplitude and multiplier equations there, the
    default follows ``mf``. Orbital response and integral derivatives always run
    on the host. ``gradient=False`` stops after the relaxed density.
    ``cc_triples.IterativeCC`` gives the same energies at lower cost.
    """
    name = str(method).lower().replace(' ', '')
    if name not in METHODS:
        raise ValueError(f'unknown method {method!r}: {", ".join(METHODS)}')
    log = logger.new_logger(mf, verbose)
    gpu = type(mf).__module__.startswith('gpu4pyscf')
    device = device or ('gpu' if gpu else 'cpu')
    if device not in ('cpu', 'gpu'):
        raise ValueError("device must be 'cpu' or 'gpu'")
    if getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('cc_triples gradients with X2C')
    if gpu:
        mf = mf.to_cpu()
    _, c, eps, nocc, restricted = cf._reference(mf, frozen)
    _, c_all, eps_all, nocc_all, _ = cf._reference(mf, 0)
    frozen, mol, auxmol = int(frozen), mf.mol, None
    if auxbasis is not None:
        from pyscf import df
        auxmol = df.make_auxmol(mol, auxbasis)
    xp = np
    if device == 'gpu':
        import cupy as xp
        xp.get_default_memory_pool().free_all_blocks()
    nmo = [x.shape[1] for x in c]
    need = memory(name, nocc, nmo, restricted)/1e6
    allowed = mf.max_memory if max_memory is None else max_memory
    if xp is not np and max_memory is None:
        allowed = xp.cuda.Device().mem_info[0]*1e-6
    if need > allowed:
        raise MemoryError(f'cc_triples_grad needs about {need:.0f} MB, {allowed:.0f} MB allowed')
    ref = SimpleNamespace(mol=mol, auxmol=auxmol, auxbasis=auxbasis, frozen=frozen, c=c_all,
                          eps=eps_all, nocc=nocc_all, u=None, invariant=True)
    if auxmol is None:
        ints = cf._integrals(mf, np, c, nocc, restricted, None)
    else:
        ints = cg._fitted(ref, c_all, nocc, restricted)
    eq = _Equations(xp, name, ints, eps, nocc, restricted)
    args = conv_tol, conv_tol_normt, max_cycle, diis_space, log
    t, e_corr, res, ok = eq.solve(lambda x: eq.evaluate(x)[:2], eq.start(), *args, 'amplitudes')
    tape = eq.evaluate(t, record=True)[2]
    lam = [x.map(lambda k, b: b.copy()) for x in t]
    lam, _, res2, ok2 = eq.solve(lambda x: (0., eq.stationarity(tape, x)), lam, *args,
                                 'multipliers')
    e, dm1, de, residual = cg._finish_host(mf, ref, ints, restricted,
                                           lambda bar: _density(eq, tape, lam, bar),
                                           gradient, z_tol)
    if residual > 10*z_tol:
        log.warn('orbital response not converged (%.2g)', residual)
    return Result(name, float(mf.e_tot), float(e_corr), float(e), dm1, cg._dipole(mol, dm1), de,
                  ok and ok2 and residual <= 10*z_tol, max(res, res2, residual))
