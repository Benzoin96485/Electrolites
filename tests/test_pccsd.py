"""pCCSD, Brueckner and orbital-optimized CCD against determinant algebra, the
spin-orbital equations, PySCF, FCI and finite differences. docs/M5_PCCSD.md."""
import numpy as np
import pytest
from pyscf import cc, fci, gto, scf
from pyscf.cc import bccd, ccd

from benchmarks.pccsd import compare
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
    quad = _spin_orbitals({p: want[p] for p in SPIN})
    np.testing.assert_allclose(sum(parts), quad, atol=1e-9)

    eng.load(*_dress(Factors(eps[:n], b, nocc[:n]), t1))
    s, d = det.singles(full), _spin_orbitals(det.doubles(full))
    A, B, C, D = parts
    eta = .5*np.einsum('klcd,ilcd->ik', v, _spin_orbitals(t2))
    omega = .5*np.einsum('klcd,ijcd->ijkl', v, _spin_orbitals(t2))
    x = np.einsum('ik,kjab->ijab', eta, _spin_orbitals(t2))
    coupled = {(0, 0): -.5*(x-x.transpose(1, 0, 2, 3)),     # CEPA-I like
               (-1, 0): -.5*np.einsum('ijkl,klab->ijab', omega, _spin_orbitals(t2))}
    for alpha, beta in ((1, 1), (-1, 1), (-1.5, 1), (0, 0), (-1, 0), (.3, 1.7)):
        eng.alpha, eng.beta = alpha, beta
        r1, r2 = eng.full_residual(t2)
        products = .5*(1+alpha)*A+alpha*B+beta*(C+D)
        if (alpha, beta) in coupled:
            np.testing.assert_allclose(products, coupled[alpha, beta], atol=1e-12)
        for i, r in enumerate(r1):
            assert abs(r-s[i]).max() < 1e-9
        mine = {}
        for k in SPIN:
            e = [eng.eo[i][:, None]-eng.ev[i] for i in k]
            dt = (e[0][:, None, :, None]+e[1][None, :, None])*t2[k]
            mine[k] = (r2 if not restricted else eng.pack2(r2))[k]-dt
        np.testing.assert_allclose(_spin_orbitals(mine), d-sum(parts)+products, atol=1e-9)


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
        for par in ((1, 1), (-1, 1), (-1.5, 1), (0, 0), (-1, 0), (.3, 1.7)):
            assert abs(_energy(mf, parameters=par).e_tot-exact) < 1e-8
        assert abs(_energy(mf, 'bccd').e_tot-exact) < 1e-8


@pytest.mark.parametrize('method', ['pccsd/1a', 'pccsd/2a', 'bccd', 'ooccd'])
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
    assert len(rows) == 17
    assert max(abs(d) for *_, d in rows) < 1e-8


def test_unsupported_input():
    mf = reference('water')
    for args in (('ccsd',), ('pccsd',), ('pccsd/1a', (1, 1)), ('pccsd', (1, np.nan))):
        with pytest.raises(ValueError):
            pccsd.kernel(mf, args[0], parameters=args[1] if len(args) > 1 else None)
    with pytest.raises(ValueError):
        pccsd.kernel(mf, frozen=5)
    with pytest.raises(NotImplementedError):
        pccsd.kernel(reference('ch2').mol.ROHF().run())
    with pytest.raises(MemoryError):
        pccsd.kernel(mf, max_memory=1)
    assert not pccsd.kernel(mf, max_cycle=2).converged


def test_gpu_matches_the_host():
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    for name in ('water', 'ch2'):
        mf = reference(name)
        gpu = mf.to_gpu().run(conv_tol=1e-12, conv_tol_grad=1e-7)
        for method in ('pccsd/1a', 'bccd', 'ooccd'):
            for aux in (None, 'cc-pvdz-ri'):
                a, b = (_energy(x, method, auxbasis=aux, frozen=1, conv_tol_normt=1e-8)
                        for x in (mf, gpu))
                assert abs(a.e_tot-b.e_tot) < 1e-8, (name, method, aux)
