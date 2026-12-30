"""Overlap fitting, incremental screening and the final-grid SCF."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.sgx import sgx, sgx_jk

from electrolites.cosx import (Exchange, HostExchange, cosx, cosx_grids,
                               energy_on_grid, tile_order)

WATER = 'O .01 .02 .03; H .8 0 .6; H -.7 .01 .6'
NH2 = 'N 0 0 .14; H 0 .80 -.49; H .05 -.80 -.50'


def _gpu():
    try:
        import cupy
        import gpu4pyscf  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu(), reason='needs CUDA')


def water():
    return gto.M(atom=WATER, basis='def2-svp', verbose=0)


def test_placements_and_density_derivative():
    mol = water()
    d = mol.RHF().run().make_rdm1()
    # Compare to a one-block construction of Eqs. (8,9,12,14). The raw
    # output-side K and its adjoint are different at a coarse grid level.
    x, w, _, _ = cosx_grids(mol, 0)
    ao = mol.eval_gto('GTOval', x)
    a = mol.intor('int1e_grids', grids=x)
    s = mol.intor_symmetric('int1e_ovlp')
    r = np.linalg.solve(ao.T @ (w[:, None] * ao), s)
    q = ao @ r
    assert np.max(abs(q.T @ (w[:, None] * ao) - s)) < 1e-12

    def direct(left, right):
        raw = (left * w[:, None]).T @ np.einsum('gij,gj->gi', a, right @ d)
        return .5 * (raw + raw.T)

    ko, ki = direct(q, ao), direct(ao, q)
    raw = HostExchange(mol, 0, 'one-sided', blocksize=119)
    variational = HostExchange(mol, 0, 'variational')
    assert np.max(abs(raw.get_k(d) - ko)) < 2e-12
    assert np.max(abs(variational.get_k(d) - .5 * (ko + ki))) < 2e-12
    assert np.max(abs(ko - ki)) > 1e-4
    assert abs(np.sum((ko - ki) * d)) < 1e-12
    # PySCF 2.13's diagnostic places the correction on the density side.
    s = sgx.SGX(mol)
    s.sgx_tol_energy = s.sgx_tol_potential = None
    s._symm_ovlp_fit = False
    s.build(level=0)
    assert np.max(abs(sgx_jk.get_k_only(s, d, 1, 1e-15) - ki)) < 2e-11
    h = (ko - ki) / np.linalg.norm(ko - ki)

    def energy(x):
        return np.sum(x * raw.get_k(x))

    fd = (energy(d + h) - energy(d - h)) / 2
    assert abs(fd - 2 * np.sum(h * variational.get_k(d))) < 2e-11
    assert abs(fd - 2 * np.sum(h * ko)) > 1e-4
    assert abs(energy(d) - np.sum(HostExchange(mol, 0).get_k(d) * d)) > 1e-7


def test_libcint_moving_grid_derivative():
    mol = water()
    d = mol.RHF().run().make_rdm1()
    rng = np.random.default_rng(501)
    direction = rng.normal(size=(mol.natm, 3))
    direction /= np.linalg.norm(direction)
    x = mol.atom_coords()
    raw = HostExchange(mol, 0, 'one-sided')
    g = raw.grad(d)
    assert np.max(abs(g.sum(axis=0))) < 1e-10
    assert np.max(abs(g - HostExchange(mol, 0, 'variational').grad(d))) < 1e-11
    assert np.max(abs(g - raw.grad(d, .3) - raw.grad(d, -.3))) < 1e-10

    def value(t):
        m = mol.set_geom_(x + t * direction, 'Bohr', inplace=False)
        return np.sum(d * HostExchange(m, 0, 'one-sided').get_k(d))

    for h, tol in ((1e-3, 2e-6), (5e-4, 4e-7), (2.5e-4, 1e-7)):
        derivative = (value(h) - value(-h)) / (2 * h)
        assert abs(derivative - np.sum(g * direction)) < tol


def test_guards():
    mol = water()
    for kw in (dict(fit_ovlp='one-sided'), dict(fit_ovlp='bogus'),
               dict(level=-1), dict(final_level=100), dict(tol=-1e-10),
               dict(tol=np.nan), dict(relative_tol=2), dict(grid_switch=-1),
               dict(rebuild_every=0), dict(rebuild_every=2.5)):
        with pytest.raises(ValueError):
            cosx(mol.RHF(), **kw)
    with pytest.raises(ValueError):
        tile_order(np.zeros((3, 3)), 0)
    with pytest.raises(ValueError):
        HostExchange(mol, blocksize=0)
    xyz, w, a, grids = cosx_grids(mol, 0)
    with pytest.raises(ValueError):
        HostExchange(mol, grids=(xyz, -w, a, grids))
    with pytest.raises(np.linalg.LinAlgError):
        HostExchange(mol, grids=(xyz[:3], w[:3], a[:3], grids))
    eng = HostExchange(mol, 0)
    d = np.eye(mol.nao, dtype=np.int32)
    for bad in (d[:-1], d[None][:0], d * np.nan):
        with pytest.raises(ValueError):
            eng.get_k(bad)
    with pytest.raises(ValueError):
        eng.grad(np.triu(d + 1.))
    with pytest.raises(ValueError):
        eng.get_k(d, hermi=3)
    with pytest.raises(ValueError):
        eng.get_k(d, omega=np.inf)
    with pytest.raises(NotImplementedError):
        eng.grad(d.astype(complex))
    assert eng.get_k(d).dtype == np.float64


@pytest.mark.parametrize('mode', ['symmetric', 'variational'])
def test_cpu_small_dm(mode):
    mol = water()
    d = mol.RHF().run().make_rdm1()
    d /= np.max(abs(d))
    ref = HostExchange(mol, 0, fit_ovlp=mode).get_k(d)
    mf = cosx(mol.RHF(), level=0, final_level=0, fit_ovlp=mode,
              relative_tol=True)
    mf.direct_scf_tol = 1e-10
    mf.build()
    for scale in (1., 1e-6, 1e-14):
        k = mf.get_k(dm=d * scale)
        assert np.max(abs(k / scale - ref)) < 1e-8
    assert not mf.get_k(dm=d * 0.).any()
    # Two distinct omega values which alias in SGX's six-place cache.
    for omega in (.3, .3000001):
        k = mf.get_k(dm=d, omega=omega)
        expected = HostExchange(mol, 0, fit_ovlp=mode).get_k(d, omega=omega)
        assert np.max(abs(k - expected)) < 1e-8


@gpu
@pytest.mark.parametrize('mode', ['one-sided', 'variational', 'symmetric', 'none'])
def test_gpu_placement_and_operator_derivatives(mode):
    mol = water()
    d = mol.RHF().run().make_rdm1()
    cpu = HostExchange(mol, 0, mode)
    dev = Exchange(mol, 0, tol=1e-15, fit_ovlp=mode)
    for omega in (None, .3, -.3):
        assert np.max(abs(cpu.get_k(d, omega=omega)
                          - dev.get_k(d, omega=omega).get())) < 1e-10
        assert np.max(abs(cpu.grad(d, omega) - dev.grad(d, omega))) < 1e-10
    ds = np.array([d, -.2 * d, np.zeros_like(d)])
    assert np.max(abs(cpu.grad(ds) - dev.grad(ds))) < 1e-10
    if mode != 'one-sided':
        a, b = np.random.default_rng(4).normal(size=(2, *d.shape))
        ka, kb = dev.get_k(np.stack((a, b)), hermi=0).get()
        assert abs(np.sum(ka * b - kb * a)) < 1e-9


@gpu
def test_gpu_relative_screening_and_guards():
    mol = water()
    with pytest.raises(ValueError):
        Exchange(mol, 0, relative_tol=1)
    d = mol.RHF().run().make_rdm1()
    d /= np.max(abs(d))
    ref = HostExchange(mol, 0, 'variational').get_k(d)
    old = Exchange(mol, 0, tol=1e-10, fit_ovlp='variational')
    eng = Exchange(mol, 0, tol=1e-10, fit_ovlp='variational', relative_tol=True)
    assert np.max(abs(old.get_k(d * 1e-14).get() / 1e-14 - ref)) > 1.
    for scale in (1., 1e-6, 1e-14):
        k = eng.get_k(np.array([d, d * scale])).get()
        assert np.max(abs(k[1] / scale - ref)) < 1e-8
        assert np.max(abs(k[1] / scale - k[0])) < 1e-10
    assert not eng.get_k(np.array([d * 0., d])).get()[0].any()
    assert eng.get_k(np.eye(mol.nao, dtype=np.int32)).dtype == np.float64
    with pytest.raises(ValueError):
        eng.get_k(d[:-1])
    with pytest.raises(NotImplementedError):
        eng.grad(d.astype(complex))
    with pytest.raises(ValueError):
        eng.grad(np.triu(d))
    with pytest.raises(ValueError):
        eng.get_k(d * np.nan)


def _run(mol, gpu=False, xc=None, **kw):
    if xc:
        mf = mol.UKS(xc=xc)
        mf.grids.atom_grid = (60, 194)
        mf.grids.prune = None
    else:
        mf = mol.UHF() if mol.spin else mol.RHF()
    if gpu:
        mf = mf.to_gpu()
    mf = cosx(mf, tol=1e-14, fit_ovlp='variational', relative_tol=True,
              final_level=1, **kw)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.kernel()
    assert mf.converged
    return mf


@pytest.mark.parametrize('cuda', [False, pytest.param(True, marks=gpu)])
def test_forced_final_and_scanner(cuda):
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = _run(mol, cuda, level=0, grid_switch=0., rebuild_every=3)
    fine = _run(mol, cuda, level=1, rebuild_every=1)
    assert abs(mf.e_tot - fine.e_tot) < 1e-9
    assert abs(energy_on_grid(mf, 1) - fine.e_tot) < 1e-9
    assert not hasattr(mf.undo_cosx(), 'with_df')
    g = mf.nuc_grad_method().kernel()
    assert np.max(abs(g.sum(axis=0))) < 1e-9
    scan = mf.as_scanner()
    x = mol.atom_coords()
    for h in (1e-3, 5e-4):
        t = np.zeros_like(x)
        t[0, 2] = h
        fd = (scan(mol.set_geom_(x + t, 'Bohr', inplace=False))
              - scan(mol.set_geom_(x - t, 'Bohr', inplace=False))) / (2 * h)
        assert abs(fd - g[0, 2]) < 3e-7


@gpu
@pytest.mark.parametrize('xc', [None, 'camb3lyp'])
def test_unrestricted_gradients(xc):
    mol = gto.M(atom=NH2, basis='6-31g', spin=1, verbose=0)
    values = []
    for cuda in (False, True):
        mf = _run(mol, cuda, xc, level=0)
        g = mf.nuc_grad_method()
        g.grid_response = True
        values.append((mf.e_tot, g.kernel()))
    assert abs(values[0][0] - values[1][0]) < 1e-8
    assert np.max(abs(values[0][1] - values[1][1])) < 2e-7
