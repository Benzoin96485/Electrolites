"""CUDA contractions and independent finite-field angular and determinant checks."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import adc_mcd_field as bench
from electrolites import adc_ee, adc_soc, mcd, somf

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('name', bench.CASES)
def test_determinants(name):
    result = bench.determinants(name, gpu=True)
    assert result['df_max'] > 1.e-7


def test_angular_momentum():
    assert bench.argon(gpu=True)['transitions'] == 72


@pytest.mark.parametrize('core', [False, True])
def test_operator_and_fourier_device(core, monkeypatch):
    mf = bench.soc.reference()
    opts = dict(ncvs=1) if core else dict(frozen=1)

    def solve(gpu):
        return tuple(adc_ee.solve(mf, 2, gpu=gpu, triplet=t,
                                  auxbasis='cc-pvdz-ri', **opts) for t in (False, True))

    cpu = solve(False)
    host = mcd.from_adc(*cpu, somf_device='cpu', mean_field='average')
    setting = dict(field=6., angular_points=6, semiclassical=True)
    reference = mcd.analyze(host, **setting)
    calls = []
    contract, density = adc_soc._contract, mcd._adc_density

    def forbidden(*args, **options):
        raise AssertionError('unexpected CPU diagonalization or exact two-electron SOMF')

    def check(op, dm):
        assert isinstance(op, cp.ndarray) and isinstance(dm, cp.ndarray)
        out = contract(op, dm)
        assert isinstance(out, cp.ndarray)
        assert op.dtype.kind == dm.dtype.kind == 'f'
        calls.append('operator')
        return out

    def wave(data):
        original = density(data)

        def wrapped(bra, ket):
            assert isinstance(bra, cp.ndarray) and isinstance(ket, cp.ndarray)
            out = original(bra, ket)
            assert isinstance(out, cp.ndarray)
            calls.append('wave')
            return out

        return wrapped

    monkeypatch.setattr(adc_ee, '_eigenpairs', forbidden)
    monkeypatch.setattr(somf, '_jk_p1vxp1', forbidden)
    monkeypatch.setattr(adc_soc, '_contract', check)
    monkeypatch.setattr(mcd, '_adc_density', wave)
    gpu = solve(True)
    with pytest.raises(ValueError, match='backend'):
        mcd.from_adc(cpu[0], gpu[1])
    device = mcd.from_adc(*gpu, somf_device='gpu', mean_field='average')
    assert device.metadata['backend'] == device.metadata['somf_device'] == 'gpu'
    assert device.metadata['fitted'] and device.metadata['verified_count']
    # Two blocks for SOC, two for the electric dipole and four for L,p.
    assert calls.count('operator') == 8
    actual = mcd.analyze(device, **setting)
    assert calls.count('wave') == 2
    assert_allclose(actual['levels'], reference['levels'], atol=1.e-9, rtol=0.)
    grid = np.linspace(min(reference['energy_ev'][0])-.5,
                       max(reference['energy_ev'][0])+.5, 501)
    for gauge in ('length', 'velocity', 'semiclassical'):
        a, b = (mcd.spectrum(r, grid, gauge=gauge) for r in (actual, reference))
        for key in ('absorption', 'cd', 'natural_cd', 'mcd'):
            assert_allclose(a[key], b[key], atol=1.e-8, rtol=0.)
