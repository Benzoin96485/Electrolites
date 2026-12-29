"""Restricted TDA Hessians on native GPU4PySCF references."""
import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.dft import libxc

from benchmarks.tda_cpcm import ATOMS, METHODS
from benchmarks.tda_hessian_gpu import check, reference, same_vectors
from electrolites import _td_response, _tda_grid, _tda_integrals, tda_hessian

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.fixture
def water():
    return gto.M(atom=ATOMS['water'], basis='sto-3g', verbose=0)


def test_rys_spin_pair_and_skew_k():
    """Random asymmetric transitions and signed short/long-range exchange."""
    from electrolites import _tda_gpu
    mol = gto.M(atom=ATOMS['water'], basis='def2-svp', verbose=0)
    cpu = scf.RHF(mol)
    gpu = cpu.to_gpu()
    d, r, w, p = np.random.default_rng(29).normal(size=(4, mol.nao, mol.nao))
    d, r, w = [.5*(z+z.T) for z in (d, r, w)]
    exchange = ((.35, 0.), (-.35, .23))
    terms = (d, r, p)
    driver = _tda_gpu.hess.transpose_sum
    first = _tda_gpu.first(gpu, *map(cp.asarray, terms), exchange, True)
    second = _tda_gpu.second(gpu, *map(cp.asarray, (*terms, w)), exchange, True)
    assert _tda_gpu.hess.transpose_sum is driver
    for device, control in zip(first, _tda_integrals.first(cpu, *terms, exchange, True)):
        np.testing.assert_allclose(device.get(), control, atol=2e-9, rtol=0.)
    control = _tda_integrals.second(cpu, *terms, w, exchange, True)
    np.testing.assert_allclose(second.get(), control, atol=2e-9, rtol=0.)


@pytest.mark.parametrize('case', [
    'hf-s1-vac', 'hf-t1-opt', 'hf-s2-eqswig', 'lda-s1-vac', 'pbe-t1-vac',
    'cam-s1-opt', 'tpssh-t1-eq', 'm11-s1-vac',
])
def test_native_tda_and_controls(water, case, monkeypatch):
    from electrolites import _tda_gpu
    method, root, solvent = case.split('-')
    state = int(root[1:])
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('Libxc without fourth derivatives')
    cpu = reference(water, case, gpu=False)
    gpu = reference(water, case, gpu=True, iterative=True)
    control = tda_hessian.analyze(cpu, state)
    same = same_vectors(cpu, gpu)
    original = gpu._scf
    transition = getattr(gpu, 'with_solvent', None)

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected host response or integral driver')

    for obj, key in ((gpu, 'to_cpu'), (original, 'to_cpu'), (same, 'to_cpu'),
                     (same._scf, 'to_cpu'), (_tda_integrals, 'first'), (_tda_integrals, 'second'),
                     (_td_response, '_adjoint')):
        monkeypatch.setattr(obj, key, forbidden, raising=False)
    hits = []

    def watch(func):
        def checked(*args, **kwargs):
            result = func(*args, **kwargs)
            assert isinstance(result[0] if isinstance(result, tuple) else result, cp.ndarray)
            hits.append(func.__name__)
            return result
        return checked

    for obj, key in ((_tda_gpu, 'first'), (_tda_gpu, 'second'), (tda_hessian, '_charge_matrix'),
                     (tda_hessian, '_orbitals'),
                     (tda_hessian, '_excitation'), (tda_hessian, '_stationary')):
        monkeypatch.setattr(obj, key, watch(getattr(obj, key)))
    for td in (same, gpu):
        output = tda_hessian.analyze(td, state, block_size=397)
        assert output['backend'] == 'gpu' and output['device'] == cp.cuda.runtime.getDevice()
        assert output['reused_cpscf']
        assert isinstance(output['gradient'], np.ndarray) and isinstance(output['hessian'], np.ndarray)
        assert ('spin_xc_through_lxc' in output['host_terms']) == (method not in ('hf', 'lda'))
        assert max(output[k] for k in ('orbital_residual', 'root_residual', 'asymmetry',
                                       'cpscf_residual', 'cptda_residual')) < 1e-8
        assert abs(output['energy']-control['energy']) < 1e-8
        np.testing.assert_allclose(output['gradient'], control['gradient'], atol=2e-8, rtol=0.)
        np.testing.assert_allclose(output['hessian'], control['hessian'], atol=5e-8, rtol=0.)
        if solvent != 'vac':
            assert output['cpcm']['equilibrium'] == solvent.startswith('eq')
            assert output['cpcm']['points'] == len(original.with_solvent.v_grids_n)
            assert abs(output['cpcm']['coupling']-control['cpcm']['coupling']) < 1e-9
    assert hits == ['_charge_matrix', 'first', '_orbitals', 'second', '_stationary', '_excitation']*2
    assert gpu._scf is original and getattr(gpu, 'with_solvent', None) is transition


def test_optional_driver_queues(monkeypatch):
    """Model cold caches without installing any global patches."""
    import sys
    from functools import lru_cache
    from types import SimpleNamespace
    from electrolites import _tda_gpu

    def driver():
        return SimpleNamespace(_PATCHED=True, BLOCKS_PER_SM=3, POOL_STRIDE=7, LANES=2,
                               _workspace=lru_cache(lambda: None), _lanes=lru_cache(lambda: None))

    k, jk, td = driver(), driver(), driver()
    td.E = driver()
    for key, mod in (('fastk', k), ('fastjk', jk), ('fasttdejk', td)):
        monkeypatch.setitem(sys.modules, f'electrolites.{key}', mod)
    workers = 4
    private = 4*(workers*3*7+1)
    shared = 4*(workers*_tda_gpu.hess.QUEUE_DEPTH+1)
    td_cache = 8*workers*_tda_gpu.hess.DD_CACHE_MAX
    assert _tda_gpu._optional_queues(workers) == 5*private+3*shared+8+td_cache
    assert _tda_gpu._optional_queues(workers, hybrid=False) == private+shared+td_cache
    k._workspace()
    k._lanes()
    jk._OFF = True
    assert _tda_gpu._optional_queues(workers) == private+shared+td_cache
    td.E._workspace()
    assert _tda_gpu._optional_queues(workers) == 0


def test_gpu_guards(water, monkeypatch):
    from electrolites import _tda_gpu
    td = reference(water, 'pbe-s1-opt', gpu=True)
    with monkeypatch.context() as ctx:
        ctx.setattr(td._scf, 'mo_coeff', td._scf.mo_coeff.astype(cp.float32))
        with pytest.raises(NotImplementedError, match='double precision'):
            tda_hessian.gradient(td)
    with pytest.raises(MemoryError, match='max_memory'):
        tda_hessian.analyze(td, max_memory=1.)
    with monkeypatch.context() as ctx:
        ctx.setattr(_tda_gpu, 'get_avail_mem', lambda: 1024)
        with pytest.raises(MemoryError, match='available GPU'):
            tda_hessian.analyze(td)
    with monkeypatch.context() as ctx:
        ctx.setattr(td.with_solvent, 'lowmem_intermediate_storage', True)
        with pytest.raises(NotImplementedError, match='stored K'):
            tda_hessian.analyze(td)
    td.with_solvent.eps += 1.
    with pytest.raises(ValueError, match='stale'):
        tda_hessian.gradient(td)
    td.with_solvent.eps -= 1.
    with monkeypatch.context() as ctx:
        test_order = libxc.test_deriv_order
        ctx.setattr(libxc, 'test_deriv_order',
                    lambda code, order, **kw: order != 4 and test_order(code, order, **kw))
        with pytest.raises(NotImplementedError, match='fourth XC'):
            tda_hessian.analyze(td)
        assert np.isfinite(tda_hessian.gradient(td)).all()
    td._scf.grids.weights *= .9
    with pytest.raises(ValueError, match='inconsistent with Becke'):
        next(_tda_grid._blocks(td._scf, 512))


def test_gpu_displaced_gradient_and_energy():
    row = check('hf-s1-opt', fd='direction')
    assert row['differences']['overlap'] > .999
    for key, threshold in (('gradient_fd', 1e-8), ('diagonal_fd', 1e-6), ('hessian_fd', 1e-7)):
        assert row['differences'][key][-1] < threshold
