"""CUDA charged spin diagnostics with a host Fock-space reference."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf

from benchmarks import adc_df, uadc_grad
from benchmarks import uadc_ion_spin as checks
from electrolites import _uadc_spin, adc_charged, uadc_spin

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def _cuda():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


SECTORS = [('ip', False), ('ea', False), ('ip', True)]


@pytest.mark.parametrize('sector,core', SECTORS)
@pytest.mark.parametrize('complete', [False, True])
def test_full_fock_basis(sector, core, complete):
    result = checks.tiny(sector, not complete, core=core, complete=complete,
                         corr=not core, both=not core or complete, gpu=True)
    assert result['spin'] < 2.e-9


@pytest.mark.parametrize('sector,core', SECTORS)
def test_doublet_pairs(sector, core):
    errors = checks.closed(sector, not core, core=core, gpu=True)
    assert errors['spin'] < 1.e-9 and errors['projection'] < 1.e-9


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_large_degenerate_group(sector):
    mol = gto.M(atom='He 0 0 0; He 0 0 25', basis='6-31g', unit='Bohr', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-13).to_uhf()
    a = adc_charged.solve(mf, sector, 5, max_roots=24, gpu=True)
    g, = uadc_spin.analyze(a, (4,))
    assert g.indices == tuple(range(4, 20))
    assert_allclose(g.eigenvalues, [.75]*12+[3.75]*4, atol=1.e-10)
    for value in g.by_projection.values():
        assert_allclose(value, [.75]*6+[3.75]*2, atol=1.e-10)


@pytest.mark.parametrize('sector', ['ip', 'ea'])
def test_device_resident_rebuild_and_contractions(monkeypatch, sector):
    from electrolites import uadc_gpu

    mf = uadc_grad.reference(uadc_grad.radical())[0]
    a = adc_charged.solve(mf, sector, 4, ncvs=1 if sector == 'ip' else None,
                          auxbasis=adc_df.RI, gpu=True)
    contract, eris = _uadc_spin._contract, uadc_gpu._eris
    events = []

    def guard(data, primary, xp):
        assert xp is cp and all(isinstance(v, cp.ndarray) for v in data.values())
        events.append(primary)
        values = contract(data, primary, xp)
        assert all(isinstance(v, cp.ndarray) for v in values)
        return values

    def rebuild(dev):
        assert dev.method_type == 'ee' and dev is not a._adc_es
        assert dev.with_df is a.with_df
        events.append('amplitudes')
        return eris(dev)

    def forbidden(*args, **kwargs):
        raise AssertionError('unexpected diagonalization or density evaluation')

    t2 = a.t2
    monkeypatch.setattr(a, 'kernel', forbidden)
    monkeypatch.setattr(a, 'get_spin_square', forbidden)
    monkeypatch.setattr(a, 'make_rdm1', forbidden)
    monkeypatch.setattr(_uadc_spin, '_contract', guard)
    monkeypatch.setattr(uadc_gpu, '_eris', rebuild)
    result = uadc_spin.analyze(a, (1, 0))
    assert events == ['amplitudes', 'o' if sector == 'ip' else 'v']
    assert a.t2 is t2 and a._adc_es.method_type == sector
    assert all(isinstance(g.matrix, np.ndarray) for g in result)
    assert [g.indices for g in result] == [(1,), (0,)]
