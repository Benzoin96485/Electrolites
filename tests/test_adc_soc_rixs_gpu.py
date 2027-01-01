"""A100 spin-orbit RIXS. Four device windows through coherent spectra."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data.nist import HARTREE2EV

from benchmarks.adc_soc_rixs import P_SHELL, argon_space, explicit, reference, roots
from electrolites import adc_ee, adc_rixs, adc_soc_rixs, somf

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.mark.parametrize('fit,both', [(False, False), (True, True)])
def test_device_paths_and_independent_resolvent(fit, both, monkeypatch):
    mf = reference()
    args = (mf, (0, 6), (1, 2), 2, 2)
    opts = dict(fit=fit, both=both)
    cpu = roots(*args, **opts)
    control = adc_soc_rixs.analyze(*cpu, somf_device='cpu', mean_field='average')

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected host ADC solve or exact two-electron SOMF')

    monkeypatch.setattr(adc_ee, '_eigenpairs', forbidden)
    monkeypatch.setattr(somf, '_jk_p1vxp1', forbidden)
    gpu = roots(*args, gpu=True, **opts)
    for root in gpu:
        assert root.rank_check['complete'] and root.rank_check['counts']['backend'] == 'gpu'
    data = adc_soc_rixs.transitions(*gpu)
    for block in (data.valence, data.core):
        assert all(isinstance(d, cp.ndarray) for d in
                   (block._ss, block._tt, block._ts_spin, block._tt_spin))
    assert explicit(mf, data, (0, 6), fit)['average']['tensor_relative'] < 1.e-8
    result = data.mix(somf_device='gpu', mean_field='average')
    assert result['metadata']['somf_device'] == result['backend'] == 'gpu'
    for key in ('valence_levels', 'core_levels', 'ground_shift'):
        assert_allclose(result[key], control[key], atol=1.e-10, rtol=0.)
    x = control['core_energy']*HARTREE2EV
    y = np.r_[0., control['valence_energy']*HARTREE2EV]
    options = dict(gamma_ev=.25, fwhm_ev=.2, elastic=True, block_size=2,
                   polarization=([1., 0., 0.], np.array([1., 1j, 0.])/np.sqrt(2.)))
    a = adc_rixs.spectrum(control, x, y, **options)
    b = adc_rixs.spectrum(result, x, y, **options)
    assert b['backend'] == 'gpu'
    peak = np.max(a['total'])
    for key in ('total', 'direct', 'interference'):
        assert_allclose(a[key]/peak, b[key]/peak, atol=1.e-8, rtol=0.)
    with pytest.raises(ValueError, match='backend'):
        adc_soc_rixs.transitions(*cpu[:2], *gpu[2:])


@pytest.mark.parametrize('odd', [False, True])
def test_device_argon_parity_and_unresolved_shell(odd):
    mf = reference(basis='6-31g', atom='Ar 0 0 0')
    opts = dict(frozen=argon_space(mf, odd), core_orbitals=P_SHELL)
    control = adc_soc_rixs.run(mf, 1, 1, somf_device='cpu', **opts)
    result = adc_soc_rixs.run(mf, 1, 1, gpu=True, somf_device='gpu', **opts)
    assert tuple(map(len, result['core_groups'])) == (5, 3, 1, 3)
    x = control['core_energy']*HARTREE2EV
    tensors = [adc_rixs.amplitudes(r, x, gamma_ev=.4, elastic=True)['tensor']
               for r in (control, result)]
    assert_allclose(tensors[0][:, 0], tensors[1][:, 0], atol=1.e-9, rtol=0.)
    if odd:
        assert_allclose(tensors[1][:, 1:], 0., atol=1.e-10)
    else:
        # Compare all Cartesian coherences after tracing over the final triplet.
        gram = [np.einsum('ifyx,ifab->iyxab', t[:, 1:4], t[:, 1:4].conj()) for t in tensors]
        assert abs(gram[1]).max() > .01
        assert_allclose(*gram, atol=1.e-9, rtol=0.)
