"""Device-projected charged matrices, independent packing and K-edge moments."""
from itertools import product

import numpy as np
from numpy.testing import assert_allclose
from pyscf import scf
import pytest

from benchmarks import adc_cvs_ip_window as cases, radc_triplet
from electrolites import _adc_ion_solve, _adc_symmetric, adc_charged as ions, adc_ion_vibration

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(autouse=True)
def _device(monkeypatch):
    original = _adc_symmetric.solve_block
    calls = []

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected CPU charged solve')

    def device(es, sigma, diag, *args, **kwargs):
        assert kwargs['xp'] is cp and isinstance(diag, cp.ndarray)
        assert es.method_type == 'ip'
        result = original(es, sigma, diag, *args, **kwargs)
        assert isinstance(result[1], cp.ndarray)
        calls.append(len(diag))
        return result

    monkeypatch.setattr(_adc_ion_solve, '_block', forbidden)
    monkeypatch.setattr(_adc_symmetric, 'solve_block', device)
    yield
    assert calls


@pytest.mark.parametrize('uhf,fit,corr,both', product((False, True), repeat=4))
def test_complete_projected_spaces(uhf, fit, corr, both):
    cases.tiny(uhf, fit, corr, both, gpu=True)


@pytest.mark.parametrize('uhf', [False, True])
@pytest.mark.parametrize('solver', ['lanczos', 'rootwise', ions.Rootwise(method='lanczos')])
def test_iterative(uhf, solver):
    cases.tiny(uhf, True, False, False, solver=solver, gpu=True, complete=False)


@pytest.mark.parametrize('case', ['water', 'nh2', 'ch2', 'co'])
def test_native_packing(case):
    cases.prefix(case, gpu=True)


@pytest.mark.parametrize('corr,both', product((False, True), repeat=2))
def test_closed_shell_limit(corr, both):
    cases.closed(corr, both, gpu=True)


@pytest.mark.parametrize('fit', [False, True])
def test_carbon_only_multiplet(fit):
    cases.satellite(fit, gpu=True)


@pytest.mark.parametrize('uhf', [False, True])
def test_nonprefix_scanner(uhf):
    mol, reference, core, frozen = cases.model(uhf)
    scanner = adc_ion_vibration.Scanner(
        (scf.UHF if uhf else scf.RHF)(mol), 'cvs-ip', nroots=3, core_orbitals=core,
        frozen=frozen, correlate_core=False, include_double_core=False, backend='gpu',
        verify_count=True, min_weight=.15)
    positions = mol.atom_coords()
    positions[1, 1] += 2.e-4
    for current in (mol, mol.set_geom_(positions, unit='Bohr', inplace=False)):
        energy, _ = scanner(current)
        mf = reference(current)[0]
        exact = cases.control.full(mf, 'ip', frozen, current.intor('int2e'), core=core,
                                   corr=False, both=False)
        assert scanner.result.response.backend == 'gpu'
        assert scanner.result.overlap > .999
        assert_allclose(energy, mf.e_tot+exact.mp2+exact.energy[0], rtol=0., atol=1.e-8)


@pytest.mark.parametrize('uhf', [False, True])
def test_one_hole_space(uhf):
    mf = radc_triplet.reference('hydrogen')
    if uhf:
        mf = mf.to_uhf()
    a = ions.solve(mf, 'ip', ncvs=1, correlate_core=False, include_double_core=False, gpu=True)
    assert len(a.E) == a.dimension == (2 if uhf else 1)
    assert a.rank_check['counts']['backend'] == 'gpu'
    assert isinstance(a.U, np.ndarray)
    assert_allclose(a.E, -mf.mo_energy.flat[0], atol=1.e-12, rtol=0.)
    assert_allclose(a.pole_groups[0].pole_strength, 2., atol=1.e-12)
