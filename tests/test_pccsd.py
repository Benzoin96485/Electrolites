"""pCCSD, Brueckner and orbital-optimized CCD against determinant algebra, the
spin-orbital equations, PySCF, FCI and finite differences. docs/M5_PCCSD.md."""
import itertools
import json

import numpy as np
import pytest
from pyscf import cc, fci, gto, scf
from pyscf.cc import bccd, ccd

from benchmarks import pccsd_audit as audit
from benchmarks.pccsd import compare, scaled_cubic_term
from electrolites import cc_family as cf
from electrolites import pccsd
from electrolites.cc_triples import Factors, _dress, _three_index
from test_cc_family import SPIN, Determinants, _random, reference

TIGHT = dict(conv_tol=1e-11, conv_tol_normt=1e-9)


def _energy(mf, method='pccsd', parameters=None, **kw):
    r = pccsd.kernel(mf, method, parameters=parameters, **{**TIGHT, **kw})
    assert r.converged
    return r


def _spin_orbitals(x):
    """[i, j, a, b] with all alpha before all beta labels."""
    (oa, ob), (va, vb) = zip(*(x[s, s].shape[1:3] for s in (0, 1)))
    out = np.zeros((oa+ob,)*2+(va+vb,)*2)
    a, b, c, d = slice(oa), slice(oa, None), slice(va), slice(va, None)
    out[a, a, c, c], out[b, b, d, d], out[a, b, c, d] = x[0, 0], x[1, 1], x[0, 1]
    out[b, a, d, c] = x[0, 1].transpose(1, 0, 3, 2)
    out[a, b, d, c] = -x[0, 1].transpose(0, 1, 3, 2)
    out[b, a, c, d] = -x[0, 1].transpose(1, 0, 2, 3)
    return out


def _singles_products(v, t1, t2):
    """The three spin-orbital terms E, F, G as in the article of 2012."""
    e = np.einsum
    return (-.5*e('klcd,klad,ic->ia', v, t2, t1, optimize=True),
            e('klcd,lida,kc->ia', v, t2, t1, optimize=True),
            -.5*e('klcd,ilcd,ka->ia', v, t2, t1, optimize=True))


def _products(v, t):
    """The four spin-orbital terms A, B, C, D as in the article."""
    e = np.einsum
    a = -.5*e('klcd,ikab,jlcd->ijab', v, t, t, optimize=True)
    c = -.5*e('klcd,ijac,klbd->ijab', v, t, t, optimize=True)
    d = e('klcd,ikac,jlbd->ijab', v, t, t, optimize=True)
    return (a-a.transpose(1, 0, 2, 3), .25*e('klcd,klab,ijcd->ijab', v, t, t, optimize=True),
            c-c.transpose(0, 1, 3, 2), d-d.transpose(1, 0, 2, 3))


@pytest.mark.parametrize('name, frozen', [('beh', 0), ('ch2', 1), ('lih', 0)])
def test_residual(name, frozen):
    """Random T1 and T2: the singles and doubles equations equal the
    determinant projection of exp(-T) H exp(T) with the products replaced."""
    mf = reference(name)
    xp, c, eps, nocc, restricted = cf._reference(mf, frozen)
    n = 1 if restricted else 2
    b = _three_index(mf, c[:n], None, xp, 1e-13, 4000)
    eng = pccsd._Engine(cf._Factored(xp, b*(3-n), nocc), eps, restricted, xp)
    det, (t1, t2) = Determinants(mf, frozen), _random(eng)
    v = _spin_orbitals({p: eng.exchange(*p).transpose(0, 2, 1, 3) for p in SPIN})
    parts = _products(v, _spin_orbitals(t2))

    def exp(sign, x, *ops):
        out = term = x
        for k in range(1, sum(det.nelec)+3):
            term = sign*sum(op(y, term) for op, y in ops)/k
            out = out+term
        return out

    def ham(x):
        return det.ham(x)-det.e0*x
    both, two = ((det.t1, t1), (det.t2, t2)), ((det.t2, t2),)
    full = exp(-1, ham(exp(1, det.ref, *both)), *both)
    # A+B+C+D is the connected second-order term in T2
    d = det.t2(t2, det.ref)
    linear = ham(det.ref+d)
    want = det.doubles(exp(-1, ham(exp(1, det.ref, *two)), *two)-linear)
    # E+F+G is the connected term in T1*T2, projected on the singles
    s1, x = det.t1(t1, det.ref), det.t1(t1, d)
    want1 = det.singles(ham(x)-det.t1(t1, ham(d))-det.t2(t2, ham(s1)))
    single = [np.zeros((sum(eng.nocc), sum(map(len, eng.ev)))) for _ in range(2)]
    for out, y in zip(single, (want1, t1)):
        n, m = y[0].shape
        out[:n, :m], out[n:, m:] = y
    E, F, G = _singles_products(v, single[1], _spin_orbitals(t2))
    np.testing.assert_allclose(E+F+G, single[0], atol=1e-9)
    assert abs(E+F).max() > 1e-4
    quad = _spin_orbitals({p: want[p] for p in SPIN})
    np.testing.assert_allclose(sum(parts), quad, atol=1e-9)

    eng.load(*_dress(Factors(eps[:n], b, nocc[:n]), t1))
    # Independent third commutator in <S| exp(-T1) H exp(T1) |0>.
    # It is the entire extra term of the gamma diagnostic.
    def singles(x):
        return det.t1(t1, x)

    sq = singles(s1)
    cubic = det.singles((ham(singles(sq))-3*singles(ham(sq))
                         +3*singles(singles(ham(s1)))-singles(singles(singles(ham(det.ref)))))/6)
    for spin, o in enumerate(nocc):
        shortcut = -t1[spin] @ eng.fock[spin][:o, o:].T @ t1[spin]
        np.testing.assert_allclose(shortcut, cubic[spin], atol=1e-11)
        assert np.max(abs(shortcut)) > 1e-7
    s, d = det.singles(full), _spin_orbitals(det.doubles(full))
    A, B, C, D = parts
    eta = .5*np.einsum('klcd,ilcd->ik', v, _spin_orbitals(t2))
    omega = .5*np.einsum('klcd,ijcd->ijkl', v, _spin_orbitals(t2))
    x = np.einsum('ik,kjab->ijab', eta, _spin_orbitals(t2))
    coupled = {(0, 0): -.5*(x-x.transpose(1, 0, 2, 3)),     # CEPA-I like
               (-1, 0): -.5*np.einsum('ijkl,klab->ijab', omega, _spin_orbitals(t2))}
    n, m = t1[0].shape
    for alpha, beta, gamma in ((1, 1, 1), (-1, 1, -1), (-1.5, 1, 1), (0, 0, 0), (-1, 0, 1),
                               (.3, 1.7, -.6)):
        eng.alpha, eng.beta, eng.gamma = alpha, beta, gamma
        r1, r2 = eng.full_residual(t2, t1)
        change = (gamma-1)*(E+F)
        products = .5*(1+alpha)*A+alpha*B+beta*(C+D)
        if (alpha, beta) in coupled:
            np.testing.assert_allclose(products, coupled[alpha, beta], atol=1e-12)
        for i, r in enumerate(r1):
            assert abs(r-s[i]-(change[n:, m:] if i else change[:n, :m])).max() < 1e-9
        mine = {}
        for k in SPIN:
            e = [eng.eo[i][:, None]-eng.ev[i] for i in k]
            dt = (e[0][:, None, :, None]+e[1][None, :, None])*t2[k]
            mine[k] = (r2 if not restricted else eng.pack2(r2))[k]-dt
        np.testing.assert_allclose(_spin_orbitals(mine), d-sum(parts)+products, atol=1e-9)


@pytest.mark.parametrize('name, frozen', [('lih', 0), ('ch2', 1)])
def test_ooccd_orbital_derivative(name, frozen):
    """Compare a nonstationary derivative to (1+L) exp(-T) [H,K] exp(T).

    All cluster and orbital generators here act on full determinant vectors.
    The arbitrary left and right amplitudes are distinct.
    """
    mf = reference(name)
    xp, c, eps, nocc, rhf = cf._reference(mf, frozen)
    n = 1 if rhf else 2
    b = _three_index(mf, c[:n], None, xp, 1e-13, 4000)
    eng = pccsd._Engine(cf._Factored(xp, b*(3-n), nocc), eps, rhf, xp)
    core = pccsd._core_density(mf, xp, c, nocc, n)
    factors = Factors(eps[:n], b, nocc[:n])
    problem = pccsd._Optimized(eng, factors, mf, c, core)
    problem.orbitals(factors.zero_singles())
    k, t = _random(eng, seed=17)
    _, multipliers = _random(eng, seed=25)
    grad = problem.gradient(t, multipliers)
    actual = (4 if rhf else 2)*sum(np.vdot(g, x) for g, x in zip(grad, k))

    det = Determinants(mf, frozen)
    a, b = [np.einsum('ia,aikl->kl', k[s], det.ov(s)) for s in (0, 1)]

    def rotate(x):
        return (a-a.T) @ x + x @ (b.T-b)

    def exp(sign, x):
        y = term = x
        for i in range(1, sum(nocc)//2+1):
            term = sign*det.t2(t, term)/i
            y = y+term
        return y

    ket = exp(1, det.ref)
    derivative = exp(-1, det.ham(rotate(ket))-rotate(det.ham(ket)))
    expected = np.vdot(det.ref+det.t2(multipliers, det.ref), derivative)
    assert abs(expected) > 1e-5
    assert abs(actual-expected) < 1e-9


@pytest.mark.parametrize('name, frozen', [('water', 1), ('water', 0), ('ch2', 1)])
def test_ccsd_limit(name, frozen):
    """(1, 1) is CCSD with exact and fitted integrals."""
    mf, aux = reference(name), 'cc-pvdz-ri'
    for ref, fit in ((cc.CCSD(mf, frozen=frozen or None), None),
                     (cc.CCSD(mf, frozen=frozen or None).density_fit(aux), aux)):
        ref.conv_tol, ref.conv_tol_normt = 1e-11, 1e-9
        ref.kernel()
        r = _energy(mf, parameters=(1, 1), frozen=frozen, auxbasis=fit)
        assert abs(r.e_corr-ref.e_corr) < 1e-9
        for a, b in zip(r.t1, (ref.t1,) if name == 'water' else ref.t1):
            np.testing.assert_allclose(a, b, atol=1e-7)


def test_two_electrons_are_exact():
    singlet = reference('h2')
    triplet = scf.UHF(gto.M(atom='H 0 0 0; H 0 0 1', basis='cc-pvdz', spin=2, verbose=0)).run(
        conv_tol=1e-12, conv_tol_grad=1e-9)
    for mf in (singlet, triplet):
        exact = fci.FCI(mf).kernel()[0]
        for par in ((1, 1), (-1, 1, -1), (-1.5, 1), (0, 0, 0), (-1, 0), (.3, 1.7, -2)):
            assert abs(_energy(mf, parameters=par).e_tot-exact) < 1e-8
        r = _energy(mf, 'bccd(t)')
        assert abs(r.e_tot-exact) < 1e-8 and abs(r.parts['t']) < 1e-12


@pytest.mark.parametrize('method', ['pccsd/1a', 'pccsd/2b', 'bccd(t)', 'ooccd'])
def test_rhf_equals_uhf_and_size_consistency(method):
    mf = reference('water')
    a, b = (_energy(x, method, frozen=1).e_corr for x in (mf, mf.to_uhf()))
    assert abs(a-b) < 1e-9
    one = reference('lih')
    two = scf.RHF(gto.M(atom='Li 0 0 0; H 0 0 1.6; Li 0 300 0; H 0 300 1.6', basis='6-31g',
                        verbose=0)).run(conv_tol=1e-12, conv_tol_grad=1e-9)
    assert abs(two.e_tot-2*one.e_tot) < 1e-7            # dipole-dipole: 3e-8
    assert abs(_energy(two, method).e_corr-2*_energy(one, method).e_corr) < 2e-8


@pytest.mark.parametrize('name, frozen', [('water', 1), ('ch2', 0)])
def test_brueckner(name, frozen):
    """PySCF's Brueckner CCD, a sequence of CCSD calculations."""
    mf = reference(name)
    ref = cc.CCSD(mf.copy(), frozen=frozen or None)     # its SCF object is changed
    ref.conv_tol, ref.conv_tol_normt = 1e-12, 1e-10
    ref.kernel()
    ref = bccd.bccd_kernel_(ref, conv_tol_normu=1e-9, max_cycle=60, verbose=0)
    r = _energy(mf, 'bccd', frozen=frozen)
    assert max(abs(np.asarray(x)).max() for x in ref.t1) < 1e-7
    assert abs(r.e_tot-ref.e_tot) < 1e-8


def _triples_energy(mf, r, frozen):
    """1/36 sum |W|^2/D from spin-orbital integrals, with W the antisymmetrized
    <bc||ei> t_jk^ae - <ma||jk> t_im^bc, in semicanonical orbitals."""
    mol, c, nocc = mf.mol, r.mo_coeff, [len(x) for x in r.t1]
    full = mf.to_uhf()
    dm = [x[:, :frozen] @ x[:, :frozen].T+y[:, :n] @ y[:, :n].T
          for x, y, n in zip(full.mo_coeff, c, nocc)]
    focks = full.get_fock(dm=np.array(dm))
    n = mol.nao
    occ, vir, eo, ev, us = [], [], [], [], []
    for s in (0, 1):
        f, k = c[s].T @ focks[s] @ c[s], nocc[s]
        assert abs(f[:k, k:]).max() > 1e-4      # not Hartree-Fock orbitals
        (a, u), (b, v) = np.linalg.eigh(f[:k, :k]), np.linalg.eigh(f[k:, k:])
        for out, x in ((occ, c[s][:, :k] @ u), (vir, c[s][:, k:] @ v)):
            y = np.zeros((2*n, x.shape[1]))
            y[s*n:(s+1)*n] = x
            out.append(y)
        eo.append(a)
        ev.append(b)
        us.append((u, v))
    u, v = (np.block([[us[0][k], np.zeros((len(us[0][k]), us[1][k].shape[1]))],
                      [np.zeros((len(us[1][k]), us[0][k].shape[1])), us[1][k]]]) for k in (0, 1))
    e = np.einsum
    t = e('ijab,ik,jl,ac,bd->klcd', _spin_orbitals(dict(zip(SPIN, r.t2))), u, u, v, v,
          optimize=True)
    occ, vir, eo, ev = np.hstack(occ), np.hstack(vir), np.concatenate(eo), np.concatenate(ev)
    ao = np.zeros((2*n,)*4)
    for a in (slice(n), slice(n, None)):
        for b in (slice(n), slice(n, None)):
            ao[a, a, b, b] = mol.intor('int2e')

    def bra(p, q, x, y):                        # <pq||xy>
        z = e('mnrs,mp,nx,rq,sy->pqxy', ao, p, x, q, y, optimize=True)
        return z-e('mnrs,mp,ny,rq,sx->pqxy', ao, p, y, q, x, optimize=True)
    particle, hole = bra(vir, vir, vir, occ), bra(occ, vir, occ, occ)

    def term(i, j, k):
        return (e('bce,ae->abc', particle[..., i], t[j, k], optimize=True)
                - e('ma,mbc->abc', hole[:, :, j, k], t[i], optimize=True))

    # i < j < k avoids a dense o^3 v^3 array even for cc-pVDZ water.
    value = 0.
    v = ev[:, None, None]+ev[None, :, None]+ev
    for i, j, k in itertools.combinations(range(len(eo)), 3):
        w = term(i, j, k)-term(j, i, k)-term(k, j, i)
        w = w-w.transpose(1, 0, 2)-w.transpose(2, 1, 0)
        value += (w*w/(eo[i]+eo[j]+eo[k]-v)).sum()
    return float(value/6)


@pytest.mark.parametrize('name, frozen', [('lih', 0), ('beh', 0), ('ch2', 1)])
def test_brueckner_triples(name, frozen):
    mf = reference(name)
    r = _energy(mf, 'bccd(t)', frozen=frozen)
    assert r.parts['t'] < -1e-6
    assert abs(r.parts['t']-_triples_energy(mf, r, frozen)) < 1e-10
    assert abs(r.parts['sd']-_energy(mf, 'bccd', frozen=frozen).e_corr) < 1e-10
    if name != 'ch2':                           # closer to FCI than without triples
        full = fci.FCI(mf).run(conv_tol=1e-11).e_tot
        assert abs(r.e_tot-full) < .5*abs(r.e_hf+r.parts['sd']-full)


def _without_singles(base):
    class Doubles(base):
        def update_amps(self, t1, t2, eris):
            t1, t2 = super().update_amps(t1, t2, eris)
            return (tuple(0*x for x in t1) if isinstance(t1, tuple) else 0*t1), t2
    return Doubles


@pytest.mark.parametrize('name, frozen', [('water', 1), ('ch2', 0)])
def test_orbital_optimization(name, frozen):
    """The CCD energy of PySCF in the optimized orbitals: same value, and
    a vanishing derivative along a random rotation."""
    mf = reference(name)
    r = _energy(mf, 'ooccd', frozen=frozen)
    rhf = name == 'water'
    base = ccd.CCD if rhf else _without_singles(cc.uccsd.UCCSD)
    rng = np.random.default_rng(3)
    core = [np.asarray(x)[:, :frozen] for x in ((mf.mo_coeff,) if rhf else mf.mo_coeff)]
    k = [rng.normal(size=x.shape) for x in r.t1[:len(core)]]
    rotation = pccsd._Brueckner.rotation
    this = type('E', (), dict(eng=type('X', (), dict(xp=np))))

    def energy(h, orbitals):
        c = [np.hstack((z, x @ rotation(this, h*y))) for z, x, y in zip(core, orbitals, k)]
        calc = base(mf, mo_coeff=c[0] if rhf else np.array(c), frozen=frozen or None)
        calc.conv_tol, calc.conv_tol_normt, calc.max_cycle = 1e-12, 1e-10, 200
        calc.kernel()
        assert calc.converged
        return calc.e_tot
    assert abs(energy(0, r.mo_coeff)-r.e_tot) < 1e-8

    def derivative(orbitals):
        """From steps h and h/2, without the error of order h^2."""
        a, b = ((energy(h, orbitals)-energy(-h, orbitals))/(2*h) for h in (2e-3, 1e-3))
        return (4*b-a)/3
    assert abs(derivative(r.mo_coeff)) < 1e-7
    assert abs(derivative(_energy(mf, 'bccd', frozen=frozen).mo_coeff)) > 1e-5


def test_fitting_converges():
    for name in ('water', 'ch2'):
        mf = reference(name)
        for method in ('pccsd/1a', 'bccd', 'ooccd'):
            exact = _energy(mf, method).e_corr
            d = [abs(_energy(mf, method, auxbasis=x).e_corr-exact)
                 for x in ('cc-pvdz-ri', 'cc-pv5z-ri')]
            assert d[1] < 2e-5 and d[1] < d[0]


def test_orca():
    """The CN radical is in benchmarks/pccsd.py."""
    rows = list(compare(('h2o', 'nh2')))
    assert len(rows) == 25
    assert max(abs(energy-row['energy']) for row, energy, _ in rows) < 1e-8
    assert max(abs(trial-row['energy']) for row, _, trial in rows if trial is not None) < 1e-8
    # Stretched H2 distinguishes the published and trial singles residuals.
    mf = scf.RHF(gto.M(atom='H 0 0 0; H 0 0 3', basis='cc-pvdz', verbose=0)).run(
        conv_tol=1e-12, conv_tol_grad=1e-9)
    assert abs(_energy(mf, 'pccsd/1b').e_tot-fci.FCI(mf).kernel()[0]) < 1e-8
    assert abs(scaled_cubic_term(mf, (-1, 1, -1))+.999521982421) < 1e-8


def test_audit_basis_and_gamma():
    cases = {case.key: case for case in audit.cases()}
    rows = json.loads(audit.DATA.read_text())['rows']
    assert cases.keys() == rows.keys()
    for label in ('h2', 'lih'):
        for gamma in (0., .5, 1.5):
            key = f'{label}_g{gamma:g}'
            case = cases[key]
            mf = scf.RHF(audit.molecule(case)).run(conv_tol=1e-13, conv_tol_grad=1e-9)
            r = audit.evaluate(case, mf)
            assert abs(r['hf']-rows[key]['hf']) < 1e-8
            assert abs(r['trial']-rows[key]['total']) < 2e-9
            assert abs(r['total']-rows[key]['total']) > 1e-6
            if label == 'h2':
                assert abs(r['total']-fci.FCI(mf).kernel()[0]) < 1e-10


def test_ncepa_diagonal_counting():
    rows = json.loads(audit.DATA.read_text())['rows']
    for case in audit.cases():
        if case.method.startswith('NCEPA/'):
            mf = scf.RHF(audit.molecule(case)).run(conv_tol=1e-13, conv_tol_grad=1e-9)
            r = audit.evaluate(case, mf)
            assert abs(r['total']-r['double_count']) < 1e-10
            assert abs(r['total']-rows[case.key]['total']) < 2e-9
            if case.method != 'NCEPA/2':
                assert abs(r['total']-r['single_count']) > 1e-3


def test_bccd_triples_frame_invariance():
    """The published triples and independent spin-orbital sum are scalars."""
    rows = json.loads(audit.DATA.read_text())['rows']
    mine, orca, control = [], [], []
    for case in audit.cases():
        if case.key in ('water_BCCD', 'water_swap_BCCD', 'water_z90_BCCD'):
            mf = scf.RHF(audit.molecule(case)).run(conv_tol=1e-13, conv_tol_grad=1e-9)
            r = _energy(mf, 'bccd(t)', frozen=case.frozen)
            target = rows[case.key]
            assert abs(r.e_hf+r.parts['sd']-target['base']) < 2e-9
            assert abs(_triples_energy(mf, r, case.frozen)-r.parts['t']) < 1e-10
            mine.append(r.parts['t'])
            orca.append(target['t'])
            control.append(rows[case.key.replace('_BCCD', '_CCSD')]['t'])
    assert len(mine) == 3
    assert np.ptp(mine) < 1e-10 and np.ptp(control) < 1e-9
    assert np.ptp(orca) > .01


def test_unsupported_input():
    mf = reference('water')
    for args in (('ccsd',), ('pccsd',), ('pccsd/1a', (1, 1)), ('pccsd', (1, np.nan)),
                 ('pccsd', (1,)), ('pccsd', '123'), ('pccsd', 1), ('pccsd(t)',)):
        with pytest.raises(ValueError):
            pccsd.kernel(mf, args[0], parameters=args[1] if len(args) > 1 else None)
    with pytest.raises(ValueError):
        pccsd.kernel(mf, frozen=5)
    with pytest.raises(ValueError):
        pccsd.kernel(mf, cd_tol=np.nan)
    with pytest.raises(NotImplementedError):
        pccsd.kernel(reference('ch2').mol.ROHF().run())
    with pytest.raises(MemoryError):
        pccsd.kernel(mf, max_memory=1)
    assert not pccsd.kernel(mf, max_cycle=2).converged
    unfinished = pccsd.kernel(mf, 'bccd(t)', max_cycle=1)
    assert not unfinished.converged and 't' not in unfinished.parts


def test_gpu_matches_the_host():
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    for name in ('water', 'ch2'):
        mf = reference(name)
        gpu = mf.to_gpu().run(conv_tol=1e-12, conv_tol_grad=1e-7)
        for method in ('pccsd/1b', 'bccd(t)', 'ooccd'):
            for aux in (None, 'cc-pvdz-ri'):
                a, b = (_energy(x, method, auxbasis=aux, frozen=1, conv_tol_normt=1e-8)
                        for x in (mf, gpu))
                assert all(isinstance(x, cupy.ndarray) for x in (*b.t1, *b.t2))
                if method == 'bccd(t)':
                    assert abs(a.parts['t']-b.parts['t']) < 1e-9
                if method in ('bccd(t)', 'ooccd'):
                    assert all(isinstance(x, cupy.ndarray) for x in b.mo_coeff)
                assert abs(a.e_tot-b.e_tot) < 1e-8, (name, method, aux)
