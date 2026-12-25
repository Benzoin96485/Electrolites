"""CC2, CC3, CCSDT-n and CCSDT against operator algebra in determinant space.

The reference engine below knows no contracted equation. It represents H,
the Fock operator and the excitation operators as matrices between Slater
determinants and evaluates the defining commutators numerically.
"""
from functools import reduce
from itertools import combinations

import numpy as np
import pytest
from pyscf import fci, gto, lib, scf

from benchmarks.cc_triples import DATA, compare
from electrolites.cc_triples import METHODS, IterativeCC


# No symmetry, and three distinct occupied and virtual orbitals: every class
# of triples amplitudes is populated.
CHAIN = 'H 0 0 0; H 0 .1 .85; H .2 1.4 1.1; H .9 1.6 1.7; H 2.1 .9 1.6; H 2.3 .3 .9'
WATER = 'O 0 0 0; H 0 .85 .7; H 0 -.8 .65'


def _run(atom, basis='sto-3g', kind='rhf', aux=None, **kw):
    mol = gto.M(atom=atom, basis=basis, verbose=0, **kw)
    mf = getattr(scf, kind.upper())(mol)
    if aux:
        mf = mf.density_fit(auxbasis=aux)
    return mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)


@pytest.fixture(scope='module')
def chain():
    return _run(CHAIN)


@pytest.fixture(scope='module')
def water():
    return _run(WATER, basis='6-31g')


def _solve(mf, method, factors=None, **kw):
    build = {k: kw.pop(k) for k in ('frozen', 'auxbasis') if k in kw}
    calc = IterativeCC(mf, method, **build)
    calc.conv_tol, calc.conv_tol_normt, calc.factors = 1e-11, 1e-9, factors
    for k, v in kw.items():
        setattr(calc, k, v)
    calc.run()
    assert calc.converged
    return calc


# -------------------------------------------------- determinant-space engine
class Engine:
    """Matrices between the determinants of fixed (n_alpha, n_beta)."""

    def __init__(self, f):
        two = 2 if f.restricted else 1
        eps, b, nocc = (list(x)*two for x in (f.eps, f.B, f.nocc))
        n = [len(e) for e in eps]
        strings = [list(combinations(range(m), k)) for m, k in zip(n, nocc)]
        self.dets = [(p, q) for p in strings[0] for q in strings[1]]
        self.index = {d: m for m, d in enumerate(self.dets)}
        self.nocc, self.n = nocc, n
        dim = len(self.dets)
        self.E = [np.zeros((m, m, dim, dim)) for m in n]
        for col, det in enumerate(self.dets):
            for s in (0, 1):
                for hole, q in enumerate(det[s]):
                    rest = det[s][:hole]+det[s][hole+1:]
                    for p in set(range(n[s]))-set(rest):
                        new = tuple(sorted((*rest, p)))
                        pair = (new, det[1]) if s == 0 else (det[0], new)
                        self.E[s][p, q, self.index[pair], col] = (-1)**(hole+new.index(p))
        ref = self.index[tuple(tuple(range(k)) for k in nocc)]
        self.ref = np.eye(dim)[ref]
        self.fock = sum(np.einsum('p,ppxy->xy', e, x) for e, x in zip(eps, self.E))
        one = [np.diag(e).astype(float) for e in eps]
        ham = 0.
        for x in range(b[0].shape[2]):
            ops = [np.tensordot(y[:, :, x], z, 2) for y, z in zip(b, self.E)]
            total = ops[0]+ops[1]
            ham = ham+.5*total @ total
        for s in (0, 1):
            coulomb = sum(np.einsum('pqP,iiP->pq', b[s], y[:k, :k]) for y, k in zip(b, nocc))
            one[s] -= coulomb-np.einsum('piP,iqP->pq', b[s][:, :nocc[s]], b[s][:nocc[s]])
            one[s] -= .5*np.einsum('prP,rqP->pq', b[s], b[s])
            ham = ham+np.tensordot(one[s], self.E[s], 2)
        self.ham = ham
        e0 = self.ref @ ham @ self.ref
        shift = self.ref @ self.fock @ self.ref
        self.H, self.F = ham-e0*np.eye(dim), self.fock-shift*np.eye(dim)
        assert abs(self.ref @ self.H).max() > 0
        self.ops, self.bra, self.gap, self.key = {}, {}, {}, {}
        for rank in (1, 2, 3):
            ops, bra, gap, key = [], [], [], []
            for det in self.dets:
                pairs = []
                for s in (0, 1):
                    hole = sorted(set(range(nocc[s]))-set(det[s]))
                    part = sorted(p for p in det[s] if p >= nocc[s])
                    pairs += [(s, a, i) for a, i in zip(part, hole)]
                if len(pairs) == rank:
                    ops.append(reduce(np.matmul, [self.E[s][a, i] for s, a, i in pairs]))
                    bra.append(ops[-1] @ self.ref)
                    gap.append(sum(eps[s][a]-eps[s][i] for s, a, i in pairs))
                    key.append(pairs)
            self.ops[rank] = np.array(ops).reshape(-1, dim, dim)
            self.bra[rank] = np.array(bra).reshape(-1, dim)
            self.gap[rank], self.key[rank] = np.array(gap), key

    def residual(self, method, amps):
        """The defining equations, projected on singles, doubles, triples."""
        def op(a):
            return lambda x: a @ x

        def com(a, b):
            return lambda x: a(b(x))-b(a(x))

        def similar(a, t):
            def exp(sign, x):
                out, term = x, x
                for m in range(1, 7):
                    term = sign*t @ term/m
                    out = out+term
                return out
            return lambda x: exp(-1, a(exp(1, x)))

        t1, t2, t3 = (np.tensordot(x, self.ops[r], 1) if len(x) else 0*self.H
                      for r, x in enumerate(amps, 1))
        ham, fock, v = op(self.H), op(self.F), op(self.H-self.F)
        h1, full = similar(ham, t1), similar(ham, t1+t2)
        d, t = op(t2), op(t3)
        if method == 'cc2':
            terms = ((h1, com(h1, d)), (h1, com(fock, d)))
        else:
            source = {'cc3': (com(h1, d),), 'ccsdt-1a': (com(v, d),),
                      'ccsdt-1b': (com(v, d),), 'ccsdt-3': (full,),
                      'ccsdt-2': (com(v, d), lambda x: .5*com(com(v, d), d)(x))}
            terms = ((full, com(ham, t)),
                     (full, com(ham if method == 'ccsdt-1a' else h1, t)),
                     (similar(ham, t1+t2+t3),) if method == 'ccsdt'
                     else (com(ham, t), full) if method == 'ccsdt-4'
                     else (com(fock, t), *source[method]))
        energy = self.ref @ full(self.ref)
        return [self.bra[r] @ sum(x(self.ref) for x in group)
                for r, group in enumerate(terms, 1)], energy

    def cisdt(self):
        """The lowest state of H among the determinants up to triples."""
        basis = np.vstack([self.ref, *(self.bra[r] for r in (1, 2, 3))])
        w, v = np.linalg.eigh(basis @ self.H @ basis.T)
        v = v[1:, 0]/v[0, 0]
        return w[0], np.split(v, np.cumsum([len(self.gap[r]) for r in (1, 2)]))

    def solve(self, method, amps=None):
        if method == 'cisdt':
            return self.cisdt()
        amps = amps or [np.zeros(len(self.gap[r])) for r in (1, 2, 3)]
        diis = lib.diis.DIIS()
        diis.space, diis.verbose = 8, 0
        for _ in range(200):
            r, e = self.residual(method, amps)
            step = [-x/self.gap[m] for m, x in enumerate(r, 1)]
            if max(abs(x).max() for x in step if len(x)) < 1e-10:
                return e, amps
            new = [a+x for a, x in zip(amps, step)]
            new += [0*x for x in amps[len(new):]]
            vec = diis.update(np.concatenate(new))
            amps = np.split(vec, np.cumsum([len(a) for a in amps])[:-1])
        raise RuntimeError('the reference engine did not converge')

    def jacobian(self, amps):
        """Complex-step derivative of the CC2 singles and doubles equations."""
        sizes = [len(self.gap[1]), len(self.gap[2])]
        x0, out = np.concatenate(amps[:2]).astype(complex), []
        for m in range(sum(sizes)):
            x = x0.copy()
            x[m] += 1e-20j
            r, _ = self.residual('cc2', [*np.split(x, sizes[:1]), amps[2]])
            out.append(np.concatenate(r).imag/1e-20)
        return np.array(out).T


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
def test_defining_equations(kind, chain):
    mf = chain if kind == 'rhf' else _run(CHAIN, kind='uhf', spin=1, charge=1)
    first, amps = _solve(mf, 'cc2'), None
    engine = Engine(first.factors)
    for method in METHODS:
        calc = first if method == 'cc2' else _solve(mf, method, factors=first.factors)
        e, amps = engine.solve(method, amps)
        assert abs(calc.e_corr-e) < 1e-9, method
        t1 = [calc.t1]*2 if kind == 'rhf' else calc.t1
        mine = [t1[s][i, a-engine.nocc[s]] for ((s, a, i),) in engine.key[1]]
        np.testing.assert_allclose(mine, amps[0], atol=1e-7)


def test_cc2_excitations(chain):
    calc = _solve(chain, 'cc2')
    engine = Engine(calc.factors)
    w, v = np.linalg.eig(engine.jacobian(engine.solve('cc2')[1]))
    where = {k[0]: n for n, k in enumerate(engine.key[1])}
    flip = [where[1-s, a, i] for (s, a, i), in engine.key[1]]
    x = v[:len(flip)]
    weight = np.linalg.norm(x, axis=0)
    singlet = (np.linalg.norm(x-x[flip], axis=0) < 1e-6*weight) & (weight > .3)
    ref = np.sort(w[singlet].real)[:4]
    np.testing.assert_allclose(calc.excitation_energies(4)[0], ref, atol=1e-8, rtol=0)


def test_full_ci_limits():
    pair = _run('H 0 0 0; H 0 0 .8', basis='6-31g')
    exact = fci.FCI(pair).kernel()[0]
    for method in METHODS[1:]:
        assert abs(_solve(pair, method).e_tot-exact) < 1e-9
    three = _run('H 0 0 0; H 0 .2 1.1; H .3 1.3 1.6', basis='6-31g', kind='uhf', spin=1)
    exact = fci.FCI(three).kernel()[0]
    assert abs(_solve(three, 'ccsdt').e_tot-exact) < 1e-8
    assert abs(_solve(three, 'cisdt').e_tot-exact) < 1e-8
    assert abs(_solve(three, 'cc3').e_tot-exact) > 1e-7


def test_perturbation_order(chain):
    """E(lambda) for F + lambda (H-F): CC2 is exact through second order,
    CC3 and CCSDT-1 to -3 through fourth order, CCSDT-4 through fifth,
    CISDT through third."""
    f = _solve(chain, 'cc2').factors
    scales = np.array([.2, .1])
    energy = {m: np.array([_solve(chain, m, factors=f.scaled(x), conv_tol=1e-14,
                                  conv_tol_normt=1e-11).e_corr for x in scales])
              for m in METHODS}
    for method in set(METHODS)-{'ccsdt'}:
        d = abs(energy[method]-energy['ccsdt'])
        order = np.log2(d[0]/d[1])
        assert abs(order-{'cc2': 3, 'ccsdt-4': 6, 'cisdt': 4}.get(method, 5)) < .35, method


@pytest.mark.parametrize('method', METHODS)
def test_rhf_equals_uhf(method, chain):
    open_shell = scf.UHF(chain.mol).run(chain.make_rdm1(), conv_tol=1e-13, conv_tol_grad=1e-9)
    a, b = _solve(chain, method), _solve(open_shell, method)
    assert abs(a.e_corr-b.e_corr) < 1e-9


@pytest.mark.parametrize('method', ['cc2', 'cc3', 'ccsdt-2', 'ccsdt-4', 'ccsdt'])
def test_size_consistency(method):
    one = 'Li 0 0 0; H 0 .3 1.5'
    two = one+'; Li 0 0 900; H .3 0 901.5'
    a, b = (_solve(_run(x), method) for x in (one, two))
    assert abs(2*a.e_corr-b.e_corr) < 1e-9


def test_pyscf_ccsdt_and_fitting():
    from pyscf.cc import rccsdt, uccsdt
    aux = 'def2-svp-ri'
    for kind, module in (('rhf', rccsdt.RCCSDT), ('uhf', uccsdt.UCCSDT)):
        atom, spin = (WATER, 0) if kind == 'rhf' else ('N 0 0 0; H 0 0 1.05', 2)
        for fit in (None, aux):
            mf = _run(atom, basis='6-31g', kind=kind, spin=spin, aux=fit)
            ref = module(mf, frozen=1)
            ref.set_einsum_backend('pyscf')
            ref.conv_tol, ref.conv_tol_normt = 1e-11, 1e-8
            ref.kernel()
            calc = _solve(mf, 'ccsdt', frozen=1, auxbasis=fit)
            assert abs(calc.e_corr-ref.e_corr) < 1e-8


def test_controls(water):
    ref = _solve(water, 'cc3', frozen=1).e_corr
    assert abs(_solve(water, 'cc3', frozen=1, batch=3).e_corr-ref) < 1e-10
    ref = _solve(water, 'ccsdt', frozen=1)
    other = _solve(water, 'ccsdt', frozen=[0], batch=2, diis_t3=False)
    assert abs(other.e_corr-ref.e_corr) < 1e-9
    np.testing.assert_allclose(other.t2, ref.t2, atol=1e-7)


def test_errors(water):
    with pytest.raises(ValueError, match='method'):
        IterativeCC(water, 'ccsdtq')
    with pytest.raises(ValueError, match='RHF or UHF'):
        IterativeCC(_run('O 0 0 0; H 0 0 1', kind='rohf', spin=1), 'cc3')
    with pytest.raises(ValueError, match='Hartree-Fock'):
        IterativeCC(water.mol.RKS(xc='pbe').run(), 'cc3')
    with pytest.raises(ValueError, match='converge'):
        IterativeCC(scf.RHF(water.mol), 'cc3')
    with pytest.raises(ValueError, match='closed-shell CC2'):
        IterativeCC(water, 'cc3').excitation_energies()
    calc = IterativeCC(water, 'cc3')
    calc.max_memory = 1
    with pytest.raises(MemoryError):
        calc.run()


@pytest.mark.parametrize('case,methods', [('water_rhf', None), ('nh2_uhf', ('cc2', 'cc3'))])
def test_orca(case, methods):
    """The full table is in benchmarks/cc_triples.py."""
    assert set(DATA['cases']) == {'water_rhf', 'water_uhf', 'nh2_uhf', 'ch2_uhf'}
    assert max(compare(case, methods).values()) < 1e-8


def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _gpu(), reason='no GPU')
@pytest.mark.parametrize('method', METHODS)
def test_gpu(method, water):
    gpu = scf.RHF(water.mol).to_gpu().run(conv_tol=1e-11, conv_tol_grad=1e-8)
    for aux in (None, 'def2-svp-ri'):
        a = _solve(water, method, frozen=1, auxbasis=aux)
        b = _solve(gpu, method, frozen=1, auxbasis=aux)
        assert abs(a.e_corr-b.e_corr) < 1e-9
    if method == 'cc2':
        np.testing.assert_allclose(a.excitation_energies(3)[0], b.excitation_energies(3)[0],
                                   atol=1e-8)
    if method in ('ccsdt-4', 'ccsdt', 'cisdt'):
        c = _solve(gpu, method, frozen=1, auxbasis=aux, t3_storage='host')
        assert abs(c.e_corr-b.e_corr) < 1e-9


@pytest.mark.skipif(not _gpu(), reason='no GPU')
@pytest.mark.parametrize('method', ['cc2', 'cc3'])
def test_gpu_open_shell(method):
    mf = _run('N 0 0 0; H 0 0 1.05', basis='6-31g', kind='uhf', spin=2)
    gpu = scf.UHF(mf.mol).to_gpu().run(conv_tol=1e-11, conv_tol_grad=1e-8)
    a, b = (_solve(x, method, frozen=1, auxbasis='def2-svp-ri') for x in (mf, gpu))
    assert abs(a.e_corr-b.e_corr) < 1e-9
