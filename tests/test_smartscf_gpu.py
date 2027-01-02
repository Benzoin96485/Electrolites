"""A100 device response and optimizer parity, CPU SCF as independent control."""
import numpy as np
import pytest
from scipy.linalg import expm

from benchmarks.smartscf import small_reference as reference, tight
from electrolites import smartscf, trah

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('no CUDA device', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no CUDA driver', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


def on_device(kind, monkeypatch):
    mf = reference(kind, fit=True).to_gpu()

    def forbid_copy(*args, **kwargs):
        raise AssertionError('optimizer moved to the host')

    monkeypatch.setattr(mf, 'to_cpu', forbid_copy)
    return mf


@pytest.mark.parametrize('kind,method', [
    ('RHF', 'bfgs'), ('UHF', 'ah'), ('RKS', 'nr'), ('UKS', 'auto'),
])
def test_gpu_from_guess(kind, method, monkeypatch):
    ref = tight(reference(kind, fit=True))
    mf = on_device(kind, monkeypatch)
    r = smartscf.kernel(mf, method=method, conv_tol_grad=1.e-8)
    assert r['converged'] and r['stable'] and r['backend'] == 'gpu'
    assert r['fallback'] is None and r['gradient_norm'] < 1.e-8
    assert abs(r['e_tot']-ref.e_tot) < 2.e-8
    assert isinstance(mf.mo_coeff, cp.ndarray) and isinstance(mf.mo_occ, cp.ndarray)
    np.testing.assert_allclose(mf.make_rdm1().get(), ref.make_rdm1(), rtol=0., atol=1.e-6)
    kinds = {v['kind'] for v in r['history'] if v['accepted']}
    assert ('bfgs' if method == 'auto' else method) in kinds
    if method == 'bfgs':
        assert 'bdiis' in kinds


@pytest.mark.parametrize('kind,method', [('RKS', 'ah'), ('UKS', 'nr'), ('UHF', 'bfgs')])
def test_gpu_local_and_constrained_response(kind, method, monkeypatch):
    ctrl = tight(reference(kind, fit=True))
    frozen = ([0, 2], [0]) if kind.startswith('U') else [0]
    rng = np.random.default_rng(12)
    c = np.array(ctrl.mo_coeff)
    k = rng.normal(size=c.shape[:-2]+(c.shape[-1],)*2)
    c = c @ expm(.0002*(k-k.swapaxes(-1, -2)))
    occ = ctrl.mo_occ
    mf = on_device(kind, monkeypatch)
    mf.build()
    _, g, h, _ = trah.gradient_hessian(ctrl, c, occ, frozen=frozen)
    _, dg, dh, _ = trah.gradient_hessian(mf, cp.asarray(c), cp.asarray(occ), frozen=frozen)
    assert isinstance(dg, cp.ndarray)
    np.testing.assert_allclose(dg.get(), g, rtol=0., atol=1.e-8)
    z = rng.normal(size=(1, g.size))
    z /= np.linalg.norm(z)
    np.testing.assert_allclose(dh(cp.asarray(z)).get(), h(z), rtol=0., atol=1.e-8)
    args = dict(mo_coeff=c, mo_occ=occ, frozen=frozen, method=method,
                start='local', conv_tol_grad=1.e-8)
    cpu, gpu = (smartscf.kernel(a, **args) for a in (ctrl, mf))
    assert cpu['converged'] and gpu['converged'] and gpu['stable'] and gpu['constrained']
    assert gpu['backend'] == 'gpu' and gpu['fallback'] is None
    assert abs(cpu['e_tot']-gpu['e_tot']) < 2.e-8
    np.testing.assert_allclose(mf.make_rdm1().get(), ctrl.make_rdm1(), rtol=0., atol=1.e-6)
    assert any(t['kind'] == method for t in gpu['history'])


@pytest.mark.parametrize('kind,method', [
    ('RHF', 'diis'), ('UHF', 'ah'), ('RKS', 'bfgs'), ('UKS', 'nr'),
])
def test_device_ao_opening(kind, method, monkeypatch):
    ref = tight(reference(kind, fit=True))
    mf = on_device(kind, monkeypatch)
    r = smartscf.kernel(mf, start='ao', method=method, conv_tol_grad=1.e-8,
                        max_first_order=.04)
    assert r['converged'] and r['stable'] and r['backend'] == 'gpu'
    assert isinstance(mf.mo_coeff, cp.ndarray) and r['fallback'] is None
    assert abs(r['e_tot']-ref.e_tot) < 2.e-8
    np.testing.assert_allclose(mf.make_rdm1().get(), ref.make_rdm1(), rtol=0., atol=1.e-6)
    assert r['history'][0]['kind'] == 'fdii'
    assert any(t['kind'] == 'aodiis' and t['accepted'] for t in r['history'])
    assert max(t.get('first_order', 0.) for t in r['history']) <= .04+1.e-12


@pytest.mark.parametrize('kind,start,method', [
    ('RHF', 'mo', 'bfgs'), ('UHF', 'mixed', 'nr'),
    ('RKS', 'mixed', 'diis'), ('UKS', 'mo', 'diis'),
])
def test_device_kdiis(kind, start, method, monkeypatch):
    ref = tight(reference(kind, fit=True))
    mf = on_device(kind, monkeypatch)
    r = smartscf.kernel(mf, start=start, method=method, conv_tol_grad=1.e-8,
                        mo_collect=.2, mo_start=.05, mo_min=2)
    assert r['converged'] and r['stable'] and r['backend'] == 'gpu'
    assert isinstance(mf.mo_coeff, cp.ndarray) and r['fallback'] is None
    assert abs(r['e_tot']-ref.e_tot) < 2.e-8
    np.testing.assert_allclose(mf.make_rdm1().get(), ref.make_rdm1(), rtol=0., atol=1.e-6)
    rotations = [t for t in r['history'] if t['kind'] == 'modiis' and t['accepted']]
    assert rotations and max(t['displacement'] for t in rotations) <= .1+1.e-12
    if start == 'mo':
        assert not any(t['kind'] == 'aodiis' for t in r['history'])


@pytest.mark.parametrize('kind,start,method', [
    ('RHF', 'lean', 'bfgs'), ('UHF', 'lean2ah', 'ah'),
    ('RKS', 'lean2ah', 'ah'), ('UKS', 'lean', 'nr'),
])
def test_gpu_handover(kind, start, method, monkeypatch):
    ref = tight(reference(kind, fit=True))
    mf = on_device(kind, monkeypatch)
    r = smartscf.kernel(mf, start=start, method=method, conv_tol_grad=1.e-8)
    assert r['converged'] and r['stable'] and r['backend'] == 'gpu'
    assert r['fallback'] is None and isinstance(mf.mo_coeff, cp.ndarray)
    assert abs(r['e_tot']-ref.e_tot) < 2.e-8
    np.testing.assert_allclose(mf.make_rdm1().get(), ref.make_rdm1(), rtol=0., atol=1.e-6)
    n = r['events'][0]['macro']
    kinds = [t['kind'] for t in r['history'] if t['accepted']]
    assert n and kinds[:n] == ['lean']*n
    assert kinds[n] == ('ah' if start == 'lean2ah' else 'fdii')


def test_gpu_handover_resume(monkeypatch):
    ref = tight(reference('RHF', fit=True))
    mf = on_device('RHF', monkeypatch)
    monkeypatch.setattr(smartscf, '_krylov', lambda *a: (None, dict(products=0, residual=.1)))
    r = smartscf.kernel(mf, start='lean2ah', method='ah', conv_tol_grad=1.e-8)
    assert r['converged'] and r['stable'] and r['fallback'] == 'lean'
    assert r['history'][-1]['kind'] == 'lean_resume'
    assert isinstance(mf.mo_coeff, cp.ndarray)
    assert abs(r['e_tot']-ref.e_tot) < 2.e-8


@pytest.mark.parametrize('kind', ['RHF', 'UKS'])
def test_gpu_multistart(kind, monkeypatch):
    mf = on_device(kind, monkeypatch)
    ref = tight(reference(kind, fit=True))
    result = smartscf.multistart(mf, routes=(('mo', 'bfgs'), ('lean2ah', 'ah')),
                                 conv_tol_grad=1.e-8)
    assert result['converged'] and result['stable'] and mf.converged
    assert result['verification']['backend'] == 'gpu'
    assert result['selected'] == np.argmin([r['e_tot'] for r in result['runs']])
    assert all(r['backend'] == 'gpu' for r in result['runs'])
    assert isinstance(mf.mo_coeff, cp.ndarray)
    assert abs(mf.e_tot-ref.e_tot) < 2.e-8
    np.testing.assert_allclose(mf.make_rdm1().get(), ref.make_rdm1(), rtol=0., atol=1.e-6)


def test_gpu_multistart_named_densities():
    from pyscf import gto, scf

    mol = gto.M(atom='H 0 0 0; H 0 0 2.5', basis='6-31g', verbose=0)
    closed = tight(scf.RHF(mol).density_fit())
    mf = scf.UHF(mol).density_fit().to_gpu()
    dm = np.stack([closed.make_rdm1()/2]*2)
    broken = cp.zeros(dm.shape)
    for s, i in enumerate(mol.aoslice_by_atom()[:, 2]):
        broken[s, i, i] = 1.
    result = smartscf.multistart(mf, guesses={'broken': broken, 'symmetric': dm},
                                 routes=[('ao', 'diis')], fallback=False)
    assert result['selected'] == 0 and result['runs'][1]['status'] == 'unstable'
    assert result['stable'] and mf.converged and mf.e_tot < closed.e_tot-.1
    assert isinstance(mf.mo_coeff, cp.ndarray)


@pytest.mark.parametrize('start', ['diis', 'ao'])
def test_gpu_saddle_handoff(start):
    from pyscf import gto, scf

    mol = gto.M(atom='H 0 0 0; H 0 0 2.5', basis='6-31g', verbose=0)
    ctrl = tight(scf.RHF(mol).density_fit())
    c = np.stack([ctrl.mo_coeff]*2)
    occ = np.stack([ctrl.mo_occ/2]*2)
    mf = scf.UHF(mol).density_fit().to_gpu()
    r = smartscf.kernel(mf, mo_coeff=c, mo_occ=occ, method='ah', start=start)
    assert r['backend'] == 'gpu' and isinstance(mf.mo_coeff, cp.ndarray)
    assert r['converged'] and r['stable'] and r['fallback'] == 'trah' and r['saddles']
    assert float(mf.e_tot) < ctrl.e_tot-.1
