"""Device-resident full X,Y quadratic response and independent optical checks."""
import numpy as np
import pytest

from benchmarks import td_esa
from electrolites import _td_esa, ops

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('xc', ['hf', 'lda,vwn', 'pbe', 'pbe0', 'camb3lyp', 'tpss'])
@pytest.mark.parametrize('singlet', [True, False])
def test_device_operators_and_phases(xc, singlet):
    atom, basis, _, count = td_esa.TIMING['h4']
    calculations = [td_esa.roots(td_esa.reference(atom, basis, 'Angstrom', xc, gpu, 0),
                                 count, singlet) for gpu in (False, True)]
    for method in ('quadratic', 'unrelaxed'):
        cpu, gpu = [ops.transient(td, 'all', method=method, multipoles=True, return_density=True,
                                  block_size=1024, semiclassical=True, angular_points=26)
                    for td in calculations]
        assert gpu['backend'] == 'gpu'
        assert max(gpu['root_residual']) < 1e-8
        if method == 'quadratic':
            assert max(gpu['response_residual']) < 1e-9
            np.testing.assert_allclose(gpu['pole_distance'], cpu['pole_distance'], atol=5e-7)
        for key in ('initial', 'final'):
            np.testing.assert_array_equal(gpu[key], cpu[key])
        for key in ('energy', 'f_length', 'f_velocity', 'f_semiclassical',
                    'f_second_velocity', 'f_second_length', 'R_length', 'R_velocity'):
            np.testing.assert_allclose(gpu[key], cpu[key], rtol=2e-5, atol=2e-6, err_msg=key)
        a, b = [r['transition_density'] for r in (cpu, gpu)]
        # Apply one sign to all signed operators of a pair, even the odd ones.
        sign = np.sign((a*b).sum(axis=(1, 2)))
        np.testing.assert_allclose(a, b*sign[:, None, None], rtol=1e-5, atol=2e-6)
        for key in ('dipole', 'velocity', 'angular_momentum'):
            np.testing.assert_allclose(cpu[key], gpu[key]*sign[:, None], rtol=1e-5, atol=2e-6)


def test_cuda_kernels(monkeypatch):
    atom, basis, _, count = td_esa.TIMING['h4']
    td = td_esa.roots(td_esa.reference(atom, basis, 'Angstrom', 'pbe0', True, 0), count, False)
    stages = []

    def track(module, name):
        previous = getattr(module, name)

        def checked(*args, **kwargs):
            values = previous(*args, **kwargs)
            if name == '_solve':
                assert isinstance(values[0], cp.ndarray) and isinstance(values[1], cp.ndarray)
            elif name == 'matrices':
                assert all(isinstance(x, cp.ndarray) for x in values)
            else:
                assert isinstance(values, cp.ndarray)
            stages.append(name)
            return values

        monkeypatch.setattr(module, name, checked)

    for name in ('_potential', '_kxc', '_solve'):
        track(_td_esa, name)
    track(_td_esa._td_resolvent, 'matrices')
    result = ops.transient(td, 'all', method='quadratic', return_density=True)
    assert isinstance(result['transition_density'], np.ndarray)
    assert stages == ['_potential', 'matrices', '_potential', '_kxc', '_solve']
    with pytest.raises(ValueError, match='pole near'):
        ops.transient(td, 'all', method='quadratic', pole_tol=1.)


@pytest.mark.parametrize('xc', ['hf', 'pbe', 'pbe0'])
def test_dalton_device(xc):
    mf = td_esa.dalton_reference(xc, gpu=True, level=3)
    for singlet in (True, False):
        td = td_esa.roots(mf, 3, singlet)
        r = ops.transient(td, 'all', method='quadratic', return_density=True)
        err = td_esa.errors(r, xc if singlet else xc+'-t')
        assert err['energy'] < 1e-6
        assert err['dipole'] < 3e-5 and err['velocity'] < 5e-6
        assert max(err['f_length'], err['f_velocity']) < 3e-6


@pytest.mark.parametrize('xc', ['hf', 'pbe', 'pbe0'])
@pytest.mark.parametrize('singlet', [True, False])
def test_iterative_roots(xc, singlet):
    # Exercise the actual user path, including pure KS Casida amplitudes.
    mf = td_esa.dalton_reference(xc, gpu=True, level=1)
    solver = mf.TDHF() if xc == 'hf' else mf.TDDFT()
    td = solver.set(nstates=3, singlet=singlet, conv_tol=1e-8, lindep=1e-18).run()
    dense = td_esa.roots(mf, 3, singlet)
    result, ref = (ops.transient(roots, 'all', method='quadratic') for roots in (td, dense))
    assert result['backend'] == 'gpu'
    for key in ('energy', 'f_length', 'f_velocity', 'nearest_pole'):
        np.testing.assert_allclose(result[key], ref[key], rtol=2e-6, atol=2e-7)
