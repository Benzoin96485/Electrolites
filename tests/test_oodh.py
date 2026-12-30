"""Independent spin-orbital sums and derivatives of stationary double hybrids."""
import numpy as np
import pytest
from pyscf import df, dft, gto, scf
from scipy.linalg import expm

from electrolites import oodh
from electrolites._population import host
from electrolites.oomp2 import OOMP2

AUX = 'def2-svp-ri'
JK = 'def2-universal-jkfit'
R = 'O 0 0 0; H .03 .76 .61; H -.05 -.8 .59'
U = 'N 0 0 0; H .04 .82 .62; H -.03 -.83 .66'
Q = dict(c_os=1./3, c_ss=1./3)
K = dict(c_os=.43, c_ss=.18, kappa=1.1, frozen=1)
S = dict(c_os=.51, c_ss=0., sigma=1.3)
T = dict(c_os=.39, c_ss=.27, sigma2=.71, frozen=1)


def mol(spin=0):
    return gto.M(atom=U if spin else R, spin=spin, basis='sto-3g', verbose=0)


def reference(m, xc, fit=False, gpu=False, field=0.):
    mf = (dft.UKS if m.spin else dft.RKS)(m, xc=xc)
    if fit:
        mf = mf.density_fit(auxbasis=JK)
    if gpu:
        mf = mf.to_gpu()
    mf.grids.level = 0
    mf.small_rho_cutoff = 0.
    if field:
        h = mf.get_hcore()
        x = m.intor('int1e_r')[2]
        if gpu:
            import cupy as cp
            x = cp.asarray(x)
        mf.get_hcore = lambda *args: h+field*x
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=150)
    assert mf.converged
    return mf


def optimize(mf, options):
    model = oodh.OODH(mf, AUX, block_size=1392, **options)
    model.conv_tol_grad = 3.e-9
    corr = model.kernel()
    assert model.converged
    assert abs(model.e_ref+corr-model.e_tot) < 2.e-13
    assert model.e_initial >= model.e_tot-1.e-10
    return model


def energy(mf, trial, options):
    """Full spin sum in the noncanonical determinant, no OO solver calls."""
    m = mf.mol
    da, db = [c[:, :n] @ c[:, :n].T for c, n in zip(trial, m.nelec)]
    dm = np.array([da, db]) if m.spin else da+db
    reference_energy = mf.energy_tot(dm=dm)
    fock = mf.get_fock(dm=dm)
    fock = fock if m.spin else [fock, fock]
    # Reconstruct fitted four-index AO integrals using the inverse metric.
    aux = df.make_auxmol(m, AUX)
    three = df.incore.aux_e2(m, aux).reshape(m.nao**2, -1)
    eri = (three @ np.linalg.solve(aux.intor('int2c2e'), three.T)).reshape((m.nao,)*4)
    blocks = [[], []]
    for s, (c, f, n) in enumerate(zip(trial, fock, m.nelec)):
        for b, x in enumerate([c[:, options.get('frozen', 0):n], c[:, n:]]):
            w, u = np.linalg.eigh(x.T @ f @ x)
            blocks[b].extend((s, e, v) for e, v in zip(w, (x @ u).T))
    # Unique occupied and virtual pairs remove the usual 1/4 factor.
    from itertools import combinations
    total = 0.
    for (i, ei, ci), (j, ej, cj) in combinations(blocks[0], 2):
        aorb = np.einsum('pqrs,p,r->qs', eri, ci, cj)
        for (a, ea, ca), (b, eb, cb) in combinations(blocks[1], 2):
            num = 0.
            if i == a and j == b:
                num += ca @ aorb @ cb
            if i == b and j == a:
                num -= cb @ aorb @ ca
            gap = ea+eb-ei-ej
            weight = options['c_ss' if i == j else 'c_os']
            if 'kappa' in options:
                weight *= (1.-np.exp(-options['kappa']*gap))**2
            if 'sigma' in options:
                weight *= 1.-np.exp(-options['sigma']*gap)
            if 'sigma2' in options:
                weight *= 1.-np.exp(-options['sigma2']*gap**2)
            total -= weight*num*num/gap
    return reference_energy+total


@pytest.mark.parametrize('spin,xc,options', [
    (0, oodh.PBE_QIDH_XC, Q), (1, 'b3lyp', K), (0, 'tpss', S), (1, 'wb97x', T)])
def test_trial_energy_and_angular_response(spin, xc, options):
    mf = reference(mol(spin), xc)
    model = oodh.OODH(mf, AUX, **options)
    model._setup()
    rng = np.random.default_rng(12)
    trial, direction = [], []
    for s, x in enumerate(model._c0):
        k = .015*rng.normal(size=(x.shape[1],)*2)
        trial.append(x @ expm(k-k.T))
        t = rng.normal(size=k.shape)*model._rotations(s)
        direction.append(t/np.linalg.norm(t))
    r, g, _, _ = model._orbital_model(trial)
    # Back-transform the gradients from their semicanonical blocks.
    analytic = model.weight*sum(np.sum(k*(u @ a @ u.T)) for k, u, a in
                                zip(direction, r['u'], g))
    values = []
    for step in [-1.e-4, 0., 1.e-4]:
        c = [x @ expm(step*(k-k.T)) for x, k in zip(trial, direction)]
        values.append(energy(mf, c if spin else c*2, options))
    np.testing.assert_allclose(r['e_tot'], values[1], rtol=0., atol=2.e-10)
    np.testing.assert_allclose(analytic, (values[2]-values[0])/2.e-4, rtol=0., atol=8.e-8)


@pytest.mark.parametrize('spin,fit,xc,options', [
    (0, False, oodh.PBE_QIDH_XC, Q), (1, True, oodh.PBE_QIDH_XC, Q),
    (0, True, 'wb97x', K), (1, False, 'tpss', S),
    (0, False, 'svwn', T), (1, True, 'b3lyp', K)])
def test_optimized_derivatives(spin, fit, xc, options):
    m = mol(spin)

    def solve(dz=0., field=0.):
        xyz = m.atom_coords()
        xyz[-1, 2] += dz
        displaced = m.set_geom_(xyz, unit='Bohr', inplace=False)
        return optimize(reference(displaced, xc, fit, field=field), options)

    obj = solve()
    grad = obj.gradient()
    dip = obj.dipole(unit='AU')
    density = obj.make_rdm1()
    overlaps = m.intor('int1e_ovlp')
    np.testing.assert_allclose(np.einsum('...ij,ij->...', density, overlaps),
                               m.nelec if spin else m.nelectron, rtol=0., atol=3.e-10)
    assert abs(grad.sum(axis=0)).max() < 1.e-9
    step = 1.e-4
    de = (solve(step).e_tot-solve(-step).e_tot)/(2*step)
    mu = (solve(field=-step).e_tot-solve(field=step).e_tot)/(2*step)
    mu += m.atom_charges() @ m.atom_coords()[:, 2]
    np.testing.assert_allclose(grad[-1, 2], de, rtol=0., atol=9.e-8)
    np.testing.assert_allclose(dip[2], mu, rtol=0., atol=9.e-8)


@pytest.mark.parametrize('spin,fit', [(0, True), (1, False)])
def test_zero_perturbation(spin, fit):
    mf = reference(mol(spin), 'pbe0', fit)
    obj = optimize(mf, dict(c_os=0., c_ss=0.))
    assert abs(obj.e_tot-mf.e_tot) < 1.e-10
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    np.testing.assert_allclose(obj.gradient(), grad.kernel(), rtol=0., atol=5.e-8)
    np.testing.assert_allclose(obj.make_rdm1(), mf.make_rdm1(), rtol=0., atol=2.e-8)


def test_qidh_fractions_restart_and_spin_limit():
    m = mol()
    a = 3.**(-1./3.)
    ra, ua = [oodh.pbe_qidh(m, auxbasis=AUX, jkfit=JK, grid_level=0, unrestricted=u)
              for u in (False, True)]
    for obj in [ra, ua]:
        mf = obj._scf
        assert abs(mf._numint.hybrid_coeff(mf.xc)-a) < 1.e-14
        assert obj.c_os == obj.c_ss == 1./3
        obj.conv_tol_grad = 3.e-9
        obj.kernel()
        assert obj.converged and obj.e_initial-obj.e_tot > 1.e-6
        e = obj.e_tot
        obj.kernel(obj.mo_coeff)
        assert obj.converged and obj.cycles == 0 and abs(obj.e_tot-e) < 2.e-12
    assert abs(ra.e_tot-ua.e_tot) < 5.e-11
    np.testing.assert_allclose(ra.gradient(), ua.gradient(), rtol=0., atol=1.e-8)
    np.testing.assert_allclose(ra.make_rdm1(), ua.make_rdm1().sum(axis=0), rtol=0., atol=1.e-8)


def test_inputs_and_stale_state():
    m = mol()
    with pytest.raises(TypeError, match='DoubleHybrid'):
        oodh.OODH.from_double_hybrid(dft.RKS(m))
    with pytest.raises(TypeError, match='RKS or UKS'):
        oodh.OODH(scf.RHF(m), **Q)
    with pytest.raises(ValueError, match='open shell'):
        oodh.pbe_qidh(mol(1), unrestricted=False)
    mf = reference(m, oodh.PBE_QIDH_XC)
    with pytest.raises(NotImplementedError):
        OOMP2(mf)
    for bad in [dict(grid_response=0), dict(block_size=False), dict(block_size=0),
                dict(frozen=-1), dict(kappa=1., sigma=1.)]:
        with pytest.raises(ValueError):
            oodh.OODH(mf, **Q, **bad)
    obj = oodh.OODH(mf, AUX, **Q)
    obj.max_cycle = 0
    obj.kernel()
    assert not obj.converged
    with pytest.raises(ValueError, match='converge'):
        obj.gradient()
    obj.max_cycle = 100
    obj.kernel()
    for name, val in [('xc', 'pbe'), ('disp', 'd3bj')]:
        save = getattr(mf, name, None)
        setattr(mf, name, val)
        with pytest.raises(ValueError, match='changed'):
            obj.make_rdm1()
        setattr(mf, name, save)
    obj.grid_response = False
    with pytest.raises(ValueError, match='changed'):
        obj.gradient()
    mf.xc = 'wb97x-v'
    with pytest.raises(NotImplementedError, match='NLC'):
        oodh.OODH(mf, **Q)


def require_device():
    cp = pytest.importorskip('cupy')
    try:
        present = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        present = 0
    if not present:
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')
    return cp


@pytest.mark.parametrize('spin,xc,frozen', [(0, 'B2PLYP', None), (1, 'WB2PLYP', 1),
                                            (1, 'DSD-PBEP86/2013', 0)])
def test_device_double_hybrid(spin, xc, frozen):
    require_device()
    from electrolites.dhdft import DoubleHybrid
    dh = DoubleHybrid(mol(spin), xc, auxbasis=JK, ri_auxbasis=AUX, frozen=frozen)
    dh._scf.grids.level = 0
    dh._scf.small_rho_cutoff = 0.
    with pytest.raises(ValueError, match='run the double hybrid'):
        oodh.OODH.from_double_hybrid(dh)
    dh._scf.run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    dh.kernel()
    original = dh.e_tot
    c = host(dh._scf.mo_coeff).copy()
    model = oodh.OODH.from_double_hybrid(dh)
    model.conv_tol_grad = 5.e-9
    model.kernel()
    assert model.converged
    assert (model.c_os, model.c_ss) == (dh.c_os, dh.c_ss)
    assert model.frozen == (frozen or 0)
    assert abs(model.e_initial-original) < 1.e-8
    assert model.e_tot < original-1.e-6
    assert dh.e_tot == original
    np.testing.assert_array_equal(host(dh._scf.mo_coeff), c)


@pytest.mark.parametrize('spin,fit,xc,options', [
    (0, True, oodh.PBE_QIDH_XC, Q), (1, False, oodh.PBE_QIDH_XC, T),
    (1, True, 'wb97x', K), (0, False, 'tpss', S), (1, True, 'svwn', Q)])
def test_device(spin, fit, xc, options):
    cp = require_device()
    m = mol(spin)
    cpu, gpu = (optimize(reference(m, xc, fit, dev), options) for dev in [False, True])
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    assert isinstance(gpu.make_rdm1(), cp.ndarray)
    for key in ('e_initial', 'e_ref', 'e_os', 'e_ss', 'e_tot'):
        np.testing.assert_allclose(getattr(cpu, key), getattr(gpu, key), atol=5.e-9, rtol=0.)
    np.testing.assert_allclose(host(gpu.make_rdm1()), cpu.make_rdm1(), atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(gpu.gradient(), cpu.gradient(), atol=1.e-7, rtol=0.)
    np.testing.assert_allclose(gpu.dipole('AU'), cpu.dipole('AU'), atol=1.e-7, rtol=0.)
