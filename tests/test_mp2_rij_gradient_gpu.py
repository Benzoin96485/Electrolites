"""SCF and RI-MP2 derivatives for fitted Coulomb and direct exchange."""
import pytest
from numpy.testing import assert_allclose

import electrolites
from benchmarks.mp2_rij_gradient import J, check, molecule, reference

cp = pytest.importorskip('cupy')
try:
    devices = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    devices = 0
if not devices:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.fixture(scope='module', autouse=True)
def install():
    electrolites.patch('fastdfj')
    electrolites.enable('dfmp2_grad')


@pytest.mark.parametrize('kind', ['RHF', 'UHF', 'ROHF'])
@pytest.mark.parametrize('fit,frozen,os,ss', [('exact', 1, 1.2, 1/3), ('jk', 1, 1.2, 1/3),
                                              ('j', 1, 1.2, 1/3), ('j', 0, 1., 1.)])
def test_response(kind, fit, frozen, os, ss):
    r = check(kind, fit, frozen, os=os, ss=ss)
    assert r['only_j'] == (fit == 'j')
    assert r['energy'] < 1.e-9
    assert r['density'] < 1.e-7
    assert r['total'] < 5.e-8
    assert r['translation'] < 1.e-8
    assert r['scf'] < 1.e-8
    assert r['corr'] < 5.e-8


@pytest.mark.parametrize('kind', ['RKS', 'UKS'])
def test_double_hybrid(kind):
    r = check(kind, 'j', 1, xc='b3lyp')
    assert r['only_j']
    assert r['energy'] < 1.e-9
    assert r['density'] < 1.e-6
    assert r['total'] < 1.e-6
    assert r['scf'] < 1.e-6
    assert r['corr'] < 1.e-6


@pytest.mark.parametrize('kind,xc', [('RHF', None), ('UHF', None), ('RKS', 'b3lyp'),
                                     ('UKS', 'pbe'), ('RKS', 'camb3lyp'), ('UKS', 'camb3lyp')])
def test_scf_components_and_cache(kind, xc):
    from electrolites._rij_gradient import _GPUJOnly

    host = reference(molecule(kind), kind, 'j', xc)
    gpu = host.to_gpu()
    density = gpu.make_rdm1()
    gpu.get_jk(gpu.mol, density)
    g = gpu.nuc_grad_method()
    fit = gpu.with_df
    keep = fit.auxmol, fit._cderi
    assert isinstance(g, _GPUJOnly) and fit.auxbasis == J
    a = host.nuc_grad_method()
    if xc:
        a.grid_response = g.grid_response = True
    exact = a.kernel()
    for _ in range(2):
        assert_allclose(g.kernel(), exact, atol=4.e-7 if xc else 1.e-8, rtol=0.)
        assert gpu.with_df is fit
        assert fit.auxmol is keep[0] and fit._cderi is keep[1]


@pytest.mark.parametrize('fit', ['exact', 'jk'])
def test_unrelated_gradients(fit):
    from electrolites._rij_gradient import _GPUJOnly

    r = reference(molecule('RHF'), 'RHF', fit, None)
    g = r.to_gpu().nuc_grad_method()
    assert not isinstance(g, _GPUJOnly)
    assert g.__class__.__module__ == ('gpu4pyscf.grad.rhf' if fit == 'exact'
                                       else 'gpu4pyscf.df.grad.rhf')


def test_transferred_rohf_uses_the_full_density():
    host = reference(molecule('ROHF'), 'ROHF', 'j', None)
    gpu = host.to_gpu()
    # CPU J-only fitting allows the incremental option. The GPU ROHF
    # adapter requires a full-density build even on transferred objects.
    gpu.direct_scf = True
    fock = gpu.get_fock()
    ref = host.get_fock()
    assert gpu.direct_scf
    for key in ('focka', 'fockb'):
        assert_allclose(cp.asnumpy(getattr(fock, key)), getattr(ref, key), atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('kind', ['UHF', 'ROHF'])
def test_triplet(kind):
    r = check(kind, 'j', 1, os=1.3, ss=0., triplet=True)
    assert r['only_j'] and r['spin'] == 2
    assert r['energy'] < 1.e-9
    assert r['density'] < 1.e-7
    assert r['total'] < 5.e-8
    assert r['translation'] < 1.e-8


def test_incompatible_gradient():
    from electrolites.dfmp2_grad import _direct_exchange

    gpu = reference(molecule('UHF'), 'UHF', 'j', None).to_gpu()
    with pytest.raises(NotImplementedError, match='fastdfj'):
        _direct_exchange(gpu, gpu.undo_df().Gradients())
