"""Scalar ECP sTDA and sTD-DFT roots, canonical strengths and forces."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks import stda_ecp as bench
from electrolites import stda, stda_grad


@pytest.fixture(scope='module')
def native():
    with np.load(bench.DATA, allow_pickle=False) as archive:
        cases = json.loads(str(archive['metadata']))
        assert len(cases) == 50
        for key, text in bench.inputs():
            assert cases[key]['input'] == text
        yield archive, cases


def _spectra(native, gpu):
    roots = 0
    for name in bench.CASES:
        for mode in bench.MODES:
            result, _ = bench.replay(name, mode, *native, gpu=gpu)
            roots += result['roots']
            assert result['max_abs'][0] < 1.3e-4
            assert result['grouped'].max() < 2.5e-5
            assert result['stable'] == (name != 'pbh2')
            if name == 'agh' and mode == 'sTDDFT':
                # The summed strength survives a rotation within the pair.
                assert result['max_abs'][2] > .04
    assert roots == 1100


def test_native_spectra(native):
    _spectra(native, False)


@pytest.mark.parametrize('name,mode', [('hio', 'sTDA'), ('sbh2', 'sTDDFT')])
def test_native_slopes(native, name, mode):
    a = bench.compare(name, mode, *native)
    assert abs(a['delta_replayed']).max() < 1.e-6
    assert abs(a['delta_excitation']).max() < 6.e-7
    assert abs(a['delta_printed']).max() > 1.e-5


@pytest.mark.parametrize('name,mode', [('hio', 'sTDDFT'), ('sbh2', 'sTDA'), ('pbh2', 'sTDA'),
                                       ('agh', 'sTDDFT'), ('xehf', 'sTDDFT')])
def test_energy_slopes(name, mode):
    a = bench.directional(name, mode, full=name in ('pbh2', 'agh', 'xehf'))
    assert a['translation'] < 2.e-9
    assert_allclose(a['errors'], 0., atol=1.e-7, rtol=0.)


def test_selection_change(native):
    a = bench.compare('pbh2', 'sTDA', *native)
    assert 'selection changes' in a['excluded']
    assert 'gradient' not in a


def test_element_and_guards(monkeypatch):
    mf, opts = bench.solve('pbh2', 'sTDDFT')
    mol = mf.mol
    a = stda.analyze(mf, nroots=2, **opts)
    assert_array_equal(a['ecp_core_electrons'], [60, 0, 0])
    assert a['velocity_convention'] == 'canonical'
    b = stda.analyze(mf, hardness=[stda.HARDNESS[s] for s in ('Pb', 'H', 'H')], nroots=2, **opts)
    assert_allclose(a['energy'], b['energy'], atol=1.e-12, rtol=0.)
    with monkeypatch.context() as ctx:
        ctx.setattr(mol, 'has_ecp_soc', lambda: True)
        for method in (stda.analyze, stda_grad.analyze):
            with pytest.raises(NotImplementedError, match='spin-orbit'):
                method(mf, **opts)
    for field, value in [('cart', True), ('pseudo', {'Pb': 'gth-pbe'})]:
        with monkeypatch.context() as ctx:
            ctx.setattr(mol, field, value)
            with pytest.raises(NotImplementedError, match='spherical'):
                stda.analyze(mf, **opts)


@pytest.fixture(scope='module')
def device():
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('GPU required')
    pytest.importorskip('gpu4pyscf')
    return cp


def test_gpu_replay(native, device):
    _spectra(native, True)


@pytest.mark.parametrize('name,mode', [('hio', 'sTDDFT'), ('sbh2', 'sTDA')])
def test_gpu_moving_grid(name, mode, device):
    cpu, opts = bench.solve(name, mode, level=1)
    gpu = cpu.to_gpu()
    mol = gpu.mol
    table = mol._ecpbas.copy()
    a = stda_grad.analyze(cpu, **opts)
    b = stda_grad.analyze(gpu, **opts)
    assert gpu.mol is mol and gpu._numint.gdftopt.mol is mol
    assert_array_equal(mol._ecpbas, table)
    assert isinstance(b['density'], device.ndarray)
    for key in ('gradient', 'excitation_gradient', 'ground_gradient', 'grid_gradient'):
        assert_allclose(a[key], b[key], atol=3.e-7, rtol=0.)
