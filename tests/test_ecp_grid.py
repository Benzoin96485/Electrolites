"""CPU moving-grid partitions must agree with the energy on ECP sites."""
import numpy as np
from numpy.testing import assert_allclose
from pyscf import dft, gto
from pyscf.dft import gen_grid
from pyscf.grad.rks import grids_response_cc
import pytest

from benchmarks import ecp_grid_response as b
from electrolites._ecp_grid import response_grid


def _molecule():
    # Both Cs with a 46-electron core and all-electron F have q=9,
    # but the two atoms require different partition radii.
    return gto.M(atom='Cs 0 0 0; F .2 .1 2.4', basis='def2-svp', ecp={'Cs': 'def2-svp'},
                 verbose=0, parse_arg=False)


@pytest.mark.parametrize('scheme', ['treutler', 'becke', 'none'])
@pytest.mark.parametrize('partition', [gen_grid.original_becke, gen_grid.stratmann])
def test_partition(scheme, partition):
    mol = _molecule()
    charge = mol.atom_charges().copy()
    grids = b.grids_for(mol, 0, scheme)
    grids.becke_scheme = partition
    grids.build(sort_grids=False)
    coords, weights = grids.coords.copy(), grids.weights.copy()
    response = response_grid(grids)
    assert b.weight_error(grids, response) < 2.e-10
    for _, _, derivative in grids_response_cc(response):
        assert_allclose(derivative.sum(axis=0), 0., rtol=0., atol=2.e-11)
    assert grids.mol is mol
    assert_allclose(mol.atom_charges(), charge, atol=0., rtol=0.)
    assert_allclose(grids.coords, coords, atol=0., rtol=0.)
    assert_allclose(grids.weights, weights, atol=0., rtol=0.)
    if scheme == 'none':
        assert grids is response


def test_all_electron_and_unchanged_radii():
    mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='sto-3g', verbose=0, parse_arg=False)
    grids = gen_grid.Grids(mol)
    assert response_grid(grids) is grids
    grids = gen_grid.Grids(_molecule())
    grids.atomic_radii = np.ones_like(grids.atomic_radii)
    assert response_grid(grids) is grids


def test_derivative_of_partition():
    mol = _molecule()
    grids = b.grids_for(mol, 1)
    coords = mol.atom_coords()
    indices = np.where(grids.atm_idx == 0)[0]
    _, _, dw = next(grids_response_cc(response_grid(grids)))

    def sample(t):
        xyz = coords.copy()
        xyz[1, 2] += t
        m = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        return b.grids_for(m, 1).weights[indices]

    h = 2.e-4
    slope = (sample(-2*h)-8*sample(-h)+8*sample(h)-sample(2*h))/(12*h)
    assert np.max(abs(slope)) > 1.
    assert_allclose(dw[1, 2], slope, rtol=1.e-7, atol=3.e-8)


def test_cross_derivative():
    """RPA XC cross term against an independent fixed-density potential."""
    from electrolites.rpa import _xc_cross
    mol = _molecule()
    mf = dft.RKS(mol, xc='pbe')
    mf.grids = b.grids_for(mol, 0)
    d = np.eye(mol.nao)*.1
    p = np.random.default_rng(678).normal(size=d.shape)
    p = .01*(p+p.T)
    derivative = _xc_cross(mf, [d/2], [p/2], True)

    def sample(t):
        xyz = mol.atom_coords()
        xyz[-1, 2] += t
        m = mol.set_geom_(xyz, unit='Bohr', inplace=False)
        v = mf._numint.nr_rks(m, b.grids_for(m, 0), mf.xc, d)[-1]
        return (v*p).sum()

    h = .0005
    slope = (sample(-2*h)-8*sample(-h)+8*sample(h)-sample(2*h))/(12*h)
    assert_allclose(derivative[-1, 2], slope, rtol=0., atol=1.e-8)


@pytest.mark.parametrize('name, method', [('csf', 'B3LYP-3c'), ('agh', 'HSE-3c'),
                                         ('sbh2', 'PBEh-3c')])
def test_force(name, method):
    pytest.importorskip('pyscf.dispersion')
    mf = b.solve(name, method)
    z = mf.mol.atom_charges().copy()
    g = b.gradient(mf)
    assert_allclose(g.sum(axis=0), 0., rtol=0., atol=1.e-8)
    assert_allclose(g[-1, 2], b.displaced(mf), rtol=0., atol=2.e-8)
    assert_allclose(mf.mol.atom_charges(), z, rtol=0., atol=0.)


@pytest.mark.parametrize('name', ['csf', 'sbh2'])
def test_gpu(name):
    pytest.importorskip('pyscf.dispersion')
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    cpu, gpu = [b.solve(name, 'B3LYP-3c', gpu=device) for device in (False, True)]
    assert_allclose(gpu.e_tot, cpu.e_tot, rtol=0., atol=1.e-7)
    assert_allclose(b.gradient(gpu), b.gradient(cpu), rtol=0., atol=3.e-7)
