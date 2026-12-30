"""ROHF fixed-orbital regularization. No doubles damping on singles."""
import numpy as np
from pyscf import scf, gto
import pytest

from electrolites.oomp2 import MP2, OOMP2

NH2 = ('N 0 0 0; H 0 .802 .614; H .1 -.803 .617', 1)
TRI = ('H 0 0 0; H 0 .2 .7; H .2 0 1.8', 1)
O2 = ('O 0 0 0; O 0 0 1.197', 2)
WATER = ('O 0 0 0; H .1 .75 .52; H 0 -.78 .6', 0)
HH = ('H 0 0 0; H 0 0 1.5', 2)
AUX = 'def2-svp-ri'
FIT = 'def2-universal-jkfit'


def molecule(case):
    return gto.M(atom=case[0], spin=case[1], basis='def2-svp', verbose=0)


def reference(mol, fit=False, dm=None, field=None):
    mf = scf.ROHF(mol)
    if fit:
        mf = mf.density_fit(auxbasis=FIT)
    if field is not None:
        h = mf.get_hcore() + field
        mf.get_hcore = lambda *args: h
    weak = mol.spin == 2 and mol.nelectron == 16 and field is not None
    mf.direct_scf_tol = 1.e-15
    mf.run(dm, conv_tol=1.e-12, conv_tol_grad=1.e-11 if weak else 1.e-9, max_cycle=80)
    if not mf.converged:
        # On a perturbed O2 root DIIS may plateau near 2e-9. Finish the
        # ROHF stationarity equations with an independent matrix-free
        # solve, then verify convergence in a new, unconstrained SCF.
        from scipy.linalg import expm
        from scipy.optimize import root
        c, o = mf.mo_coeff, mf.mo_occ
        idx = np.where(o[:, None] < o[None, :])

        def rotate(z):
            k = np.zeros((len(o), len(o)))
            k[idx] = z
            return c @ expm(k-k.T)

        sol = root(lambda z: mf.get_grad(rotate(z), o), np.zeros(len(idx[0])),
                   method='krylov', options={'fatol': 1.e-12, 'maxiter': 15})
        assert np.max(abs(sol.fun)) < 1.e-11
        dm1 = mf.make_rdm1(rotate(sol.x), o)
        mf.kernel(dm0=dm1)
    assert mf.converged
    return mf


@pytest.mark.parametrize('case,fit,kw', [
    (NH2, False, dict(kappa=1.1)), (NH2, True, dict(kappa=1.1, frozen=1)),
    (NH2, True, dict(sigma=.5, c_os=1.2, c_ss=1/3, frozen=1)),
    (NH2, False, dict(sigma2=.5, frozen=1)), (TRI, False, dict(sigma2=.7)),
    (NH2, False, dict(c_os=0., c_ss=0., frozen=1)),
    (O2, False, dict(sigma2=.5, frozen=2)), (HH, False, dict(kappa=1.1))])
def test_independent_perturbations(case, fit, kw):
    mol = molecule(case)
    mf = reference(mol, fit)
    mp = MP2(mf, AUX, **kw).run()
    dm, g = mp.make_rdm1(), mp.gradient()
    assert mp.response_diagnostics['residual'] < 1.e-9
    assert mp.response_diagnostics['stationarity'] < 1.e-7
    np.testing.assert_allclose(np.einsum('sij,ij->s', dm, mp.s1), mol.nelec, rtol=0, atol=1.e-10)
    assert abs(g.sum(axis=0)).max() < 2.e-8
    rng = np.random.default_rng(11)
    move = rng.normal(size=g.shape)
    field = rng.normal(size=mp.s1.shape)
    field = (field+field.T)/8.

    def run(mol, field=None):
        ref = reference(mol, fit, mf.make_rdm1(), field)
        assert np.linalg.norm(ref.make_rdm1()-mf.make_rdm1()) < .2
        return MP2(ref, AUX, **kw).run().e_tot

    def energy(h):
        m = mol.set_geom_(mol.atom_coords()+h*move, unit='Bohr', inplace=False)
        return np.array([run(m), run(mol, h*field)])

    step = 1.25e-4 if case == O2 else 1.e-3
    f, f2 = [(energy(h)-energy(-h))/(2*h) for h in (step, step/2.)]
    np.testing.assert_allclose([np.sum(g*move), np.sum(dm*field)], (4*f2-f)/3,
                               rtol=0, atol=5.e-8)


@pytest.mark.parametrize('nf', [0, 1])
def test_singles_and_nonaufbau_gauge(nf):
    mf = reference(molecule(NH2))
    a = MP2(mf, AUX, frozen=nf, sigma2=.5).run()
    b = MP2(mf, AUX, frozen=nf, c_os=0., c_ss=0., kappa=.0001).run()
    assert a.e_singles[0] < -.001 and a.e_singles[1] < -.001
    assert b.e_os == b.e_ss == 0.
    assert abs(b.e_corr-sum(a.e_singles)) < 1.e-12
    assert abs(a.e_tot-(mf.e_tot+a.e_os+a.e_ss+sum(a.e_singles))) < 1.e-11
    g, d = a.gradient(), a.make_rdm1()
    assert not np.allclose(a.mo_coeff[0], a.mo_coeff[1])
    # Rotate the closed orbitals across the frozen boundary, change the
    # virtual basis and interleave the doubly, singly and empty columns.
    n, nd = a.nocc
    c = mf.mo_coeff.copy()
    rng = np.random.default_rng(3)
    for sub in [c[:, :nd], c[:, n:]]:
        sub[:] = sub @ np.linalg.qr(rng.standard_normal((sub.shape[1],)*2))[0]
    order = rng.permutation(c.shape[1])
    mf.mo_coeff, mf.mo_occ = c[:, order], mf.mo_occ[order]
    with pytest.raises(ValueError, match='rerun'):
        a.gradient()
    a.run()
    np.testing.assert_allclose(a.make_rdm1(), d, atol=1.e-10, rtol=0)
    np.testing.assert_allclose(a.gradient(), g, atol=1.e-9, rtol=0)


@pytest.mark.parametrize('fixed', [True, False])
def test_closed_limit(fixed):
    mol = molecule(WATER)
    mf = reference(mol)
    kw = dict(sigma2=.35, frozen=int(fixed))
    rhf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-9)
    a, b = [MP2(m, AUX, **kw).run() for m in (mf, rhf)]
    assert abs(a.e_tot-b.e_tot) < 2.e-9 and abs(sum(a.e_singles)) < 1.e-12
    np.testing.assert_allclose(a.make_rdm1().sum(axis=0), b.make_rdm1(), atol=2.e-8, rtol=0)
    np.testing.assert_allclose(a.gradient(), b.gradient(), atol=2.e-8, rtol=0)


def test_bad_reference_and_bad_adjoint(monkeypatch):
    from electrolites import _nuclear_response
    mf = reference(molecule(NH2))
    assert not OOMP2(mf, AUX).rohf_singles
    mp = MP2(mf, AUX, kappa=1.2).run()
    monkeypatch.setattr(_nuclear_response, '_normalized_solve',
                        lambda action, b, xp, *args: xp.zeros_like(b))
    with pytest.raises(RuntimeError, match='residual'):
        mp.make_rdm1()
    assert mp.response_diagnostics is None
    mf.mo_occ[0] = .5
    with pytest.raises(ValueError, match='ROHF'):
        mp.kernel()


@pytest.mark.parametrize('case,fit,kw', [
    (NH2, True, dict(kappa=1.1, frozen=1)), (TRI, False, dict(sigma=.5)),
    (NH2, False, dict(sigma2=.9)), (O2, False, dict(sigma2=.5, frozen=2)),
    (NH2, False, dict(frozen=1)), (HH, False, dict(kappa=1.1))])
def test_gpu(case, fit, kw):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    gpu_scf = pytest.importorskip('gpu4pyscf.scf')
    mol = molecule(case)
    mf = reference(mol, fit)
    if case == NH2:
        gpu = gpu_scf.ROHF(mol)
        if fit:
            gpu = gpu.density_fit(auxbasis=FIT)
        gpu.direct_scf_tol = 1.e-14
        gpu.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=160)
        assert gpu.converged
    else:
        gpu = mf.to_gpu()
    a, b = [MP2(m, AUX, **kw).run() for m in (mf, gpu)]
    assert abs(a.e_tot-b.e_tot) < 5.e-9
    np.testing.assert_allclose(a.e_singles, b.e_singles, atol=5.e-9, rtol=0)
    np.testing.assert_allclose(a.make_rdm1(), cp.asnumpy(b.make_rdm1()), atol=1.e-7, rtol=0)
    np.testing.assert_allclose(a.gradient(), b.gradient(), atol=1.e-7, rtol=0)
    assert b.response_diagnostics['residual'] < 1.e-9
    if not b.reg.kind:
        from electrolites.dfromp2 import DFROMP2
        old = DFROMP2(gpu, frozen=kw['frozen'], auxbasis=AUX).run()
        assert abs(b.e_tot-old.e_tot) < 1.e-9
        np.testing.assert_allclose(b.gradient(), old.Gradients().kernel(), atol=2.e-7, rtol=0)


def test_native_spin_components():
    import json
    from benchmarks.regmp2_rohf import PATH, cases, compare

    data = json.loads(PATH.read_text())
    n_ok = n_failed = 0
    rotations = {par: [] for par in (.81, 1.1, 100.)}
    for key, name, kind, par, nf, _ in cases():
        obs = data[key]
        if name == 'h2o':
            assert obs == {'stopped': 'GUESS'}
            n_failed += 1
            continue
        n_ok += 1
        diff = compare(name, kind, par, nf, obs)
        if name == 'rhf':
            assert abs(diff['total']) < 1.e-9
            continue
        assert max(abs(diff[k]) for k in ('scf', 'singles', 'os')) < 3.e-9
        if kind != 'kappa':
            assert abs(diff['total']) < 3.e-9
        elif name == 'o2' or name.startswith('o2_'):
            assert diff['residual'] is None
            if name.startswith('o2_') or key == 'o2-1-kappa-1.1':
                rotations[par].append([obs['total'], obs['total']-diff['total'],
                                       obs['ref'], obs['ab'], sum(obs['singles'])])
        else:
            assert abs(diff['residual']) < 3.e-9, (key, diff)
        if par == 1.1:
            assert abs(diff['total']) > 3.e-5
    assert (n_ok, n_failed) == (57, 13)
    for par, group in rotations.items():
        assert len(group) == 4
        spread = np.ptp(group, axis=0)
        assert np.max(spread[1:]) < 3.e-9
        if par == 100.:
            assert spread[0] < 3.e-9
        else:
            assert spread[0] > 2.e-4
    for tag in ('nh2-0', 'nh2-1', 'o2-0', 'o2-1', 'h3-0'):
        assert data[tag+'-bare-0']['singles'] == data[tag+'-kappa-0.0001']['singles']

def test_displaced_scf_uses_reference_density(monkeypatch):
    from benchmarks.oomp2_rohf_response import reference as displaced
    mol = molecule(TRI)
    d = reference(mol).make_rdm1()
    seen = []
    kernel = scf.rohf.ROHF.kernel

    def trace(self, *args, **kwargs):
        seen.append(args[0] if args else kwargs.get('dm0'))
        return kernel(self, *args, **kwargs)

    monkeypatch.setattr(scf.rohf.ROHF, 'kernel', trace)
    for start in (reference, displaced):
        seen.clear()
        start(mol, dm=d)
        assert seen[0] is d
