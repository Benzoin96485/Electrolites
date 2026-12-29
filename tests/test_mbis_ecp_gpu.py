"""Single-grid MBIS and Hirshfeld with ECPs on A100."""
import numpy as np
import pytest

from benchmarks.hirshfeld_heavy import converge, molecule
from electrolites import stockholder

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('no GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no GPU', allow_module_level=True)


@pytest.mark.parametrize('name', ['rbcl', 'i2m', 'agoh', 'baf', 'lao', 'auh', 'hi-ae'])
def test_effective_cores(name):
    mf = converge(molecule(name))
    dm = mf.make_rdm1()
    args = dict(level=3, tail_bounds=True)
    cpu = stockholder.analyze(mf, dm=dm, **args)
    gpu = stockholder.analyze(mf, dm=cp.asarray(dm), block_size=30587, **args)
    assert gpu['mbis']['backend'] == gpu['hirshfeld']['backend'] == 'gpu'
    for tag, host in cpu.items():
        other = gpu[tag]
        assert host.keys() == other.keys()
        for key in host.keys() - {'backend'}:
            if isinstance(host[key], dict):
                assert host[key].keys() == other[key].keys()
                for part, value in host[key].items():
                    if value is None:
                        assert other[key][part] is None
                    else:
                        np.testing.assert_allclose(other[key][part], value, atol=3e-9, rtol=0.)
            elif isinstance(host[key], (str, int)) or np.asarray(host[key]).dtype.kind in 'biu':
                np.testing.assert_array_equal(other[key], host[key], err_msg=key)
            else:
                np.testing.assert_allclose(other[key], host[key], rtol=3e-10, atol=3e-9,
                                           err_msg=key)


def test_gpu_charge_stopping_point():
    mf = converge(molecule('i2m'))
    with pytest.raises(RuntimeError, match='did not converge'):
        stockholder.mbis(mf, dm=cp.asarray(mf.make_rdm1()), level=2, max_cycle=3)


def test_population_driver_preserves_restart_diagnostics():
    from electrolites import population

    mf = converge(molecule('auh'))
    x = population.analyze(mf, methods=('mbis', 'hirshfeld'),
                           stockholder_options=dict(level=2, tail_bounds=True), verbose=0)
    assert x['mbis']['mbis_start'] == 'diffuse'
    assert x['mbis']['backend'] == x['hirshfeld']['backend'] == 'gpu'
    assert 'charge_bounds' in x['hirshfeld']
    ref = stockholder.analyze(mf, level=2, tail_bounds=True)
    for kind in x:
        np.testing.assert_allclose(ref[kind]['charges'], x[kind]['charges'], rtol=0, atol=1e-9)
