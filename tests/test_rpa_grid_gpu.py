"""RPA moving grids on CUDA. See docs/M3_RPA_GRID.md for the longer runs."""
import inspect
from importlib import import_module

import numpy as np
import pytest
from pyscf import dft, gto, scf

from electrolites.rpa import RPA, _xc_cross

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
gdft = pytest.importorskip('gpu4pyscf.dft')
gen_grid = import_module('gpu4pyscf.dft.gen_grid')
_rpa_grid = import_module('electrolites._rpa_grid')


WATER = 'O 0 0 .05; H 0 -.757 .587; H .1 .79 .55'


def _reference(xc, spin):
    mol = gto.M(atom=WATER, basis='6-31g', spin=spin, charge=spin, verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
    mf.grids.level = 1
    if xc == 'camb3lyp':
        mf.grids.prune = None
    mf.small_rho_cutoff = 0
    mf.conv_tol_grad, mf.max_cycle = 1e-9, 200
    mf.run(conv_tol=1e-13)
    assert mf.converged
    return mf


def _pair(mf):
    d = mf.make_rdm1()
    if d.ndim == 2:
        d = d[None] * .5
    # Arbitrary symmetric, indefinite P excites off-diagonal and spin terms.
    p = .01*np.random.default_rng(201).normal(size=d.shape)
    return d, p + p.swapaxes(-2, -1)


@pytest.mark.parametrize('spin', (0, 1))
@pytest.mark.parametrize('xc', ('lda,vwn', 'pbe', 'tpss', 'pbe0', 'camb3lyp'))
def test_device_cross_and_total(xc, spin, monkeypatch):
    mf = _reference(xc, spin)
    dev = mf.to_gpu()
    d, p = _pair(mf)
    expected = _xc_cross(mf, d, p, True)
    opts = dict(sigma='PBE_S1') if (xc, spin) == ('pbe', 0) else dict(frozen=1)
    cpu = RPA(mf, **opts).run()
    ref = cpu.gradient(grid_response=True)

    def fail(*args, **kwargs):
        raise AssertionError('unexpected CPU fallback')

    monkeypatch.setattr(dev, 'to_cpu', fail)
    monkeypatch.setattr(dev._numint, 'to_cpu', fail)
    monkeypatch.setattr('electrolites.rpa._xc_cross', fail)
    gpu = RPA(dev, **opts).run()
    fixed = gpu.gradient()
    # An odd block length cuts through atomic and padding boundaries.
    got = _rpa_grid.xc_cross(dev, cp.asarray(d), cp.asarray(p), block_size=1037)
    assert isinstance(got, cp.ndarray)
    np.testing.assert_allclose(got.get(), expected, rtol=0, atol=2e-10)
    actual = gpu.gradient(grid_response=True)
    np.testing.assert_allclose(actual, ref, rtol=0, atol=2e-8)
    assert abs(actual.sum(axis=0)).max() < 1e-9
    assert abs(actual - fixed).max() > 1e-7
    np.testing.assert_allclose(gpu.gradient(), fixed, rtol=0, atol=1e-10)


@pytest.fixture(scope='module')
def water():
    return _reference('pbe', 0)


@pytest.mark.parametrize('scheme', (gen_grid.original_becke, gen_grid.stratmann))
@pytest.mark.parametrize('adjust', (True, False))
@pytest.mark.parametrize('mode', ('sorted', 'atom', 'unsorted', 'pruned'))
def test_grid_order_and_mask(water, scheme, adjust, mode):
    """Differentiate p . Vxc from nr_rks independently of the gradient code."""
    d, p = (cp.asarray(x) for x in _pair(water))
    mol = water.mol

    def build(h):
        x = mol.atom_coords()
        x[2, 1] += h
        moved = mol.set_geom_(x, unit='Bohr', inplace=False)
        mf = gdft.RKS(moved, xc='pbe')
        grids = mf.grids
        grids.level = 1
        grids.becke_scheme = scheme
        if not adjust:
            grids.radii_adjust = None
        if mode == 'atom':
            if 'sort_grids_of_each_atom' not in inspect.signature(grids.build).parameters:
                pytest.skip('This GPU4PySCF build lacks per-atom sorting')
            grids.build(sort_grids_of_each_atom=True)
        else:
            grids.build(sort_grids=(mode == 'sorted'))
        return mf

    dev = build(0)
    keep = None
    if mode == 'pruned':
        g = dev.grids
        rho = dev._numint.get_rho(dev.mol, 2*d[0], g, dev.max_memory)
        keep = abs(rho*g.weights) > 1e-3/len(rho)
        count = int((g.quadrature_weights != 0).sum())
        g.prune_by_density_(rho, threshold=1e-3)
        assert int((g.quadrature_weights != 0).sum()) == int(keep.sum()) < count
    grad = _rpa_grid.xc_cross(dev, d, p, block_size=1037).get()

    def energy(h):
        mf = build(h)
        # Density pruning is a discrete choice. At nearby geometries use the
        # identical retained points in their original atomic order.
        if keep is not None:
            mf.grids.weights[~keep] = 0
        v = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, 2*d[0])[2]
        return float((2*p[0]*v).sum())

    a, b = [(energy(h) - energy(-h))/(2*h) for h in (2e-3, 1e-3)]
    assert abs(grad[2, 1] - (4*b-a)/3) < 1e-9
    assert abs(grad.sum(axis=0)).max() < 1e-11


def test_metadata_and_partition(water, monkeypatch):
    mf = water.to_gpu()
    d, p = (cp.asarray(x) for x in _pair(water))
    g = mf.grids.build()
    expected = _rpa_grid.xc_cross(mf, d, p)
    # A joint permutation of the four arrays preserves the derivative.
    idx = cp.arange(len(g.coords)-1, -1, -1)
    for name in ('coords', 'weights', 'atm_idx', 'quadrature_weights'):
        setattr(g, name, getattr(g, name)[idx])
    cp.testing.assert_allclose(_rpa_grid.xc_cross(mf, d, p), expected, rtol=0, atol=2e-12)
    with monkeypatch.context() as m:
        m.setattr(g, 'atm_idx', None)
        with pytest.raises(NotImplementedError, match='owners'):
            _rpa_grid.xc_cross(mf, d, p)
    with monkeypatch.context() as m:
        m.setattr(g, 'atm_idx', g.atm_idx.astype(cp.int64))
        with pytest.raises(ValueError, match='dtype'):
            _rpa_grid.xc_cross(mf, d, p)
    i = int(abs(g.weights).argmax())
    owner = int(g.atm_idx[i])
    g.atm_idx[i] = (owner + 1) % mf.mol.natm
    with pytest.raises(ValueError, match='partition'):
        _rpa_grid.xc_cross(mf, d, p)
    g.atm_idx[i] = owner
    g.weights[i] *= 1.1
    with pytest.raises(ValueError, match='partition'):
        _rpa_grid.xc_cross(mf, d, p)
    g.atm_idx[i] = -1
    with pytest.raises(ValueError, match='owners'):
        _rpa_grid.xc_cross(mf, d, p)


def test_unsupported(water, monkeypatch):
    from types import SimpleNamespace
    mf = water.to_gpu()
    with monkeypatch.context() as m:
        m.setattr(mf._numint, 'libxc', dft.libxc)
        with pytest.raises(NotImplementedError, match='GPU4PySCF libxc'):
            _rpa_grid.check(mf)
    with monkeypatch.context() as m:
        m.setattr(mf._numint, '_init_xcfuns', lambda *a: [(SimpleNamespace(on_gpu=False), 1.)])
        with pytest.raises(NotImplementedError, match='GPU libxc'):
            _rpa_grid.check(mf)
    mf.grids.becke_scheme = lambda x: x
    with pytest.raises(NotImplementedError, match='scheme'):
        _rpa_grid.check(mf)
    mf.grids.radii_adjust = lambda *a: None
    with pytest.raises(NotImplementedError, match='radii'):
        _rpa_grid.check(mf)


def test_hf_does_not_require_grid(water):
    ref = scf.RHF(water.mol).run(conv_tol=1e-12).to_gpu()
    gpu = RPA(ref).run()
    np.testing.assert_allclose(gpu.gradient(True), gpu.gradient(), rtol=0, atol=1e-10)


def test_native_uks_total_displacements():
    """Fresh GPU SCFs and energies at every displaced geometry."""
    from benchmarks.rpa_grid import run

    result = run('u-tpss')
    analytic, fixed = (np.asarray(result[k]) for k in ('analytic', 'fixed'))
    np.testing.assert_allclose(analytic, result['cpu'], rtol=0, atol=1e-7)
    diff = result['differences'][0]
    i, j = diff['index']
    err = abs(np.asarray(diff['richardson']) - analytic[i, j])
    assert err.max() < 2e-7
    assert abs(fixed[i, j] - analytic[i, j]) > 1e-6


@pytest.mark.parametrize('spin,charge', [(1, 1), (2, 0)])
@pytest.mark.parametrize('xc', ['lda,vwn', 'pbe', 'tpss'])
def test_no_beta_electrons(xc, spin, charge):
    mol = gto.M(atom='H .1 0 -.5; H 0 .1 .5', basis='6-31g', spin=spin,
                charge=charge, verbose=0)
    mf = dft.UKS(mol, xc=xc)
    mf.grids.level = 1
    mf.small_rho_cutoff = 0
    mf.conv_tol_grad = 1e-9
    mf.run(conv_tol=1e-13)
    assert mf.converged and not mf.mo_occ[1].any()
    ref = RPA(mf).run().gradient(grid_response=True)
    got = RPA(mf.to_gpu()).run().gradient(grid_response=True)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)


def test_spin_antisymmetric_tau():
    """A spin-odd P tests unlike-spin XC kernel blocks in the UKS response."""
    mf = _reference('tpss', 1)
    d, p = (cp.asarray(x) for x in _pair(mf))
    p[1] = -p[0]
    grad = _rpa_grid.xc_cross(mf.to_gpu(), d, p).get()
    direction = np.array([[.1, .2, -.3], [.5, -.4, .3], [-.2, .3, .2]])

    def energy(h):
        x = mf.mol.atom_coords() + h*direction
        m = mf.mol.set_geom_(x, unit='Bohr', inplace=False)
        dev = gdft.UKS(m, xc='tpss')
        dev.grids.level = 1
        dev.grids.build()
        v = dev._numint.nr_uks(m, dev.grids, dev.xc, d)[2]
        return float((p*v).sum())

    a, b = [(energy(h) - energy(-h))/(2*h) for h in (2e-3, 1e-3)]
    assert abs((grad*direction).sum() - (4*b-a)/3) < 2e-9


def test_pruned_rpa_displacements(water):
    """Exercise the retained SCF points through the response equations as well."""
    from electrolites import smartscf

    mol = water.mol
    keep = None

    def solve(h):
        nonlocal keep
        x = mol.atom_coords()
        x[2, 1] += h
        moved = mol.set_geom_(x, unit='Bohr', inplace=False)
        mf = gdft.RKS(moved, xc='pbe')
        g = mf.grids
        g.level = 1
        g.build(sort_grids=False)
        if h == 0:
            rho = mf._numint.get_rho(moved, cp.asarray(water.make_rdm1()), g, mf.max_memory)
            keep = abs(rho*g.weights) > 1e-3/len(rho)
            g.prune_by_density_(rho, threshold=1e-3)
            assert int((g.quadrature_weights != 0).sum()) == int(keep.sum())
        else:
            # Zero weights implement the same retained subset for energies.
            g.weights[~keep] = 0
        mf.conv_tol_grad = 1e-7
        mf.run(conv_tol=1e-11)
        assert mf.converged
        smartscf.kernel(mf, start='local', method='nr', check=False, conv_tol_grad=1e-10,
                        mo_coeff=mf.mo_coeff, mo_occ=mf.mo_occ)
        assert mf.converged
        return RPA(mf, frozen=1).run()

    g = solve(0).gradient(grid_response=True)
    a, b = [(solve(h).e_tot - solve(-h).e_tot)/(2*h) for h in (2e-3, 1e-3)]
    assert abs(g[2, 1] - (4*b-a)/3) < 5e-8
