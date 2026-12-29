"""Direct TDA derivative contractions and bounded response actions."""
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, lib, scf
from pyscf.dft import libxc

from benchmarks.tda_hessian_cost import WATER
from benchmarks.tda_hessian_xc import check as xc_check
from benchmarks.triplet_grad import solve
from electrolites import _td_response, _tda_grid, _tda_integrals, tda_hessian


@pytest.mark.parametrize('xc', ['rhf', 'pbe', 'cam-b3lyp', 'tpssh'])
def test_charge_matrix_adjoint(xc):
    """Exercise the matrix used on device against an independent CPU GMRES solve."""
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    td = solve(mol, xc, True, level=0, dense=True, polish=True, singlet=True)
    amps = _td_response._amplitudes(td, 1)
    expected = _td_response.quadratic(td, amps, tol=1.e-12)

    def direct(response, o, v, gap, rhs):
        matrix = tda_hessian._charge_matrix(response, o, v, gap)
        return np.linalg.solve(matrix.T, -rhs.ravel()).reshape(gap.shape)

    actual = _td_response.quadratic(td, amps, orbital_solver=direct)
    assert actual.orbital_residual < 1.e-10
    for key in ('difference', 'weighted'):
        np.testing.assert_allclose(getattr(actual, key), getattr(expected, key), atol=1.e-10, rtol=0.)
    with pytest.raises(RuntimeError, match='unconverged orbital response'):
        _td_response.quadratic(td, amps, orbital_solver=lambda *args: direct(*args)+1.e-4)


@pytest.mark.parametrize('exchange,singlet', [
    ((), True), (((1., 0.),), False), (((.6, .3),), True),
    (((.3, 0.), (-.3, .1)), False), (((.2, 0.), (.6, .4)), True),
])
def test_direct_fixed_density_derivatives(exchange, singlet):
    """Differentiate unperturbed integrals with arbitrary nonsymmetric P."""
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    mf = scf.RHF(mol)
    rng = np.random.default_rng(29)
    d, r, w, p = rng.normal(size=(4, mol.nao, mol.nao))
    d, r, w = [.5*(z+z.T) for z in (d, r, w)]
    direction = rng.normal(size=(mol.natm, 3))
    direction /= np.linalg.norm(direction)

    def fixed(step):
        x = mol.atom_coords()+step*direction
        m = mol.set_geom_(x, unit='Bohr', inplace=False)
        h, s = scf.hf.get_hcore(m), m.intor('int1e_ovlp')
        eri = m.intor('int2e')
        k = np.zeros_like(eri)
        for weight, omega in exchange:
            with m.with_range_coulomb(omega):
                k += weight*m.intor('int2e')

        def potential(dm, j, scale):
            return (j*np.einsum('ijkl,kl->ij', eri, dm)
                    - scale*np.einsum('ikjl,kl->ij', k, dm))

        f, z, t = potential(d, 1., .5), potential(r, 1., .5), potential(p, 2*singlet, 1.)
        e = m.energy_nuc()+np.sum((d+r)*h+(.5*d+r)*f+p*t-w*s)
        return np.stack((s, h+f, z, t)), e

    first = _tda_integrals.first(mf, d, r, p, exchange, singlet)
    expected = np.einsum('axij,x->aij', first, direction.ravel())
    second = _tda_integrals.second(mf, d, r, p, w, exchange, singlet)
    curvature = direction.ravel() @ second @ direction.ravel()
    e0 = fixed(0.)[1]
    slopes, curvatures = [], []
    for step in (.004, .002):
        (vp, ep), (vm, em) = fixed(step), fixed(-step)
        slopes.append((vp-vm)/(2*step))
        curvatures.append((ep+em-2*e0)/step**2)
    np.testing.assert_allclose((4*slopes[1]-slopes[0])/3, expected, rtol=0., atol=2.e-9)
    assert abs((4*curvatures[1]-curvatures[0])/3-curvature) < 3.e-7


def test_no_dense_eri_derivatives_and_workspace_guard(monkeypatch):
    mol = gto.M(atom=WATER, basis='def2-svp', verbose=0)
    intor = mol.intor

    def check(name, *args, **kwargs):
        assert not name.startswith('int2e_ip')
        return intor(name, *args, **kwargs)

    with lib.with_omp_threads(1):
        td = solve(mol, 'rhf', True, dense=True, polish=True, singlet=True)
        monkeypatch.setattr(mol, 'intor', check)
        # Previously the nAO^4 estimate alone exceeded 37 MB.
        result = tda_hessian.analyze(td, max_memory=10.)
        assert 0. < result['workspace_mb'] < 10.
        np.testing.assert_allclose(result['hessian'].sum(axis=0), 0., atol=1.e-9)
        with pytest.raises(MemoryError, match='max_memory'):
            tda_hessian.kernel(td, max_memory=.99*result['workspace_mb'])
        with pytest.raises(MemoryError, match='max_memory'):
            tda_hessian.gradient(td, max_memory=.01)
        # A missing SCF cache may be built by PySCF. Reject the estimate
        # before creating this additional array.
        mol.incore_anyway = True
        td._scf._eri = None
        with pytest.raises(MemoryError, match='max_memory'):
            tda_hessian.kernel(td, max_memory=result['workspace_mb'])
        assert td._scf._eri is None
        mol.incore_anyway = False
        td._scf.max_memory = 1.
        direct = tda_hessian.analyze(td, max_memory=10.)
        assert td._scf._eri is None
        np.testing.assert_allclose(direct['hessian'], result['hessian'], rtol=0., atol=1.e-9)


@pytest.mark.parametrize('singlet', [True, False])
def test_packed_rhf_response_matches_actions(singlet, monkeypatch):
    mol = gto.M(atom=WATER, basis='cc-pvtz', verbose=0)
    mol.incore_anyway = True
    td = solve(mol, 'rhf', True, dense=True, polish=True, singlet=singlet)
    mf = td._scf
    occ = mf.mo_occ > 0
    o, v = mf.mo_coeff[:, occ], mf.mo_coeff[:, ~occ]
    gap = mf.mo_energy[~occ, None]-mf.mo_energy[occ]
    cp, a = tda_hessian._rhf_matrices(td, o, v, gap)
    # A large enough OV space for multiple partial transformations.
    assert gap.size > 128
    x = np.random.default_rng(753).normal(size=(3, gap.size))
    np.testing.assert_allclose(x @ a, td.gen_vind()[0](x), rtol=0., atol=1.e-10)
    u = x.reshape(-1, *gap.shape)
    z = v @ u @ o.T
    f = mf.gen_response(singlet=None, hermi=1)(2*(z+z.transpose(0, 2, 1)))
    ref = (gap*u+v.T @ f @ o).reshape(x.shape)
    np.testing.assert_allclose(x @ cp, ref, rtol=0., atol=1.e-10)
    monkeypatch.setattr(td, 'gen_vind', td.gen_vind)
    assert tda_hessian._rhf_matrices(td, o, v, gap) == (None, None)


@pytest.mark.parametrize('packed,expected', [(True, [32, 32, 7]), (False, [16, 16, 16, 16, 7])])
def test_response_actions_are_batched(packed, expected):
    n = 71
    energy = np.arange(1., n+1)
    calls = []

    class Root:
        _scf = SimpleNamespace(_eri=np.ones(1) if packed else None)

        def gen_vind(self):
            def vind(block):
                calls.append(len(block))
                return energy*block

            return vind, energy

    x = np.zeros((n, 1))
    x[0] = 1.
    rhs = np.random.default_rng(75).normal(size=(6, n, 1))
    h, gap, residual = tda_hessian._excitation(Root(), 1., x, rhs, 1.e-6, 1.e-7)
    b = rhs[:, 1:, 0]
    np.testing.assert_allclose(h, 2*(b/(1-energy[1:])) @ b.T, atol=1.e-12)
    assert calls == expected
    assert gap == 1. and residual < 1.e-12


def test_local_becke_derivatives(monkeypatch):
    rng = np.random.default_rng(44)
    atoms = rng.normal(size=(7, 3))
    coords = rng.normal(size=(19, 3))
    adjust = rng.uniform(-.2, .2, size=(7, 7))
    adjust -= adjust.T
    distance = _tda_grid._distance

    def local(delta, shift):
        assert len(shift) <= 3
        return distance(delta, shift)

    monkeypatch.setattr(_tda_grid, '_distance', local)
    a = 4
    p, g, h = _tda_grid._partition(atoms, a, coords, adjust)
    assert (p >= 0.).all() and (p <= 1.).all()
    np.testing.assert_allclose(g.reshape(7, 3, -1).sum(axis=0), 0., atol=1.e-12)
    np.testing.assert_allclose(h, h.swapaxes(0, 1), atol=1.e-12)
    direction = rng.normal(size=atoms.shape)
    direction /= np.linalg.norm(direction)
    delta = .00001*direction
    gp, gm = [_tda_grid._partition(atoms+d, a, coords+d[a], adjust)[1] for d in (delta, -delta)]
    target = np.einsum('x,xyp->yp', direction.ravel(), h)
    np.testing.assert_allclose((gp-gm)/.00002, target, rtol=0., atol=2.e-8)


def test_lxc_roundoff_probe():
    if not libxc.test_deriv_order('tpssh', 4):
        pytest.skip('Libxc without fourth derivatives')
    r = xc_check('tpssh', basis='sto-3g', level=0, lxc_roundoff=True)
    p = r['lxc_roundoff']
    assert np.isfinite(p['max_change']) and p['max_change'] >= 0.
    point = p['largest_point']
    assert np.isfinite(point['change']) and point['change'] >= 0.
    assert len(point['coords_bohr']) == 3 and np.isfinite(point['density'])
