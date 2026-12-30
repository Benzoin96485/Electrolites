"""Device derivatives and reoptimized point-solute TDA Hessians."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.dft import libxc

from benchmarks.tda_cpcm import ATOMS, METHODS
from benchmarks.tda_point_hessian import check
from benchmarks.triplet_cpcm import solve
from electrolites import _tda_cpcm, tda_hessian

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


def test_direct_point_integrals(monkeypatch):
    from gpu4pyscf.gto import int3c1e_ipip
    mol = gto.M(atom=ATOMS['water'], basis='sto-3g', verbose=0)
    opts = dict(point=True, tda=True, singlet=True, order=11)
    a = tda_hessian.analyze(solve(mol, **opts))
    td = solve(mol, **opts, gpu=True, iterative=True)

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected host auxiliary charges or conversion')

    monkeypatch.setattr(_tda_cpcm, '_charges', forbidden)
    monkeypatch.setattr(td, 'to_cpu', forbidden)
    monkeypatch.setattr(td._scf, 'to_cpu', forbidden)
    seen = set()

    def watch(kernel):
        def call(*args, **kw):
            assert kw['charge_exponents'] is None
            assert isinstance(kw['charges'], cp.ndarray)
            seen.add(kernel.__name__)
            return kernel(*args, **kw)
        return call

    for key in ('int1e_grids_ipip1', 'int1e_grids_ipvip1'):
        monkeypatch.setattr(int3c1e_ipip, key, watch(getattr(int3c1e_ipip, key)))
    result = tda_hessian.analyze(td)
    assert seen == {'int1e_grids_ipip1', 'int1e_grids_ipvip1'}
    assert result['reused_cpscf'] and result['backend'] == 'gpu'
    assert 'nucleus_surface_integrals' not in result['host_terms']
    assert 'surface_ao_integral_staging' in result['host_terms']
    assert abs(result['energy']-a['energy']) < 1.e-8
    np.testing.assert_allclose(result['hessian'], a['hessian'], atol=1.e-7, rtol=0)
    with pytest.raises(MemoryError, match='max_memory'):
        tda_hessian.kernel(td, max_memory=.001)
    td._scf.with_solvent.lowmem_intermediate_storage = True
    with pytest.raises(NotImplementedError, match='stored surface'):
        tda_hessian.kernel(td)


@pytest.mark.parametrize('case,surface', [
    ('water-hf-s2-eq', 'ISWIG'), ('water-hf-t1-opt', 'SWIG'),
    ('water-pbe0-s1-opt', 'SWIG'), ('water-cam-t1-eq', 'ISWIG'),
])
def test_point_gpu_differences(case, surface):
    method = case.split('-')[1]
    if method != 'hf' and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    row = check(case, surface=surface, width_table='jpcb2005', switch_cutoff=1.e-7, gpu=True)
    field = row['cpcm']
    assert field['solute_potential'] == 'point' and field['width_table'] == 'jpcb2005'
    assert row['backend'] == 'gpu' and row['reused_cpscf']
    assert row['cpu']['points'] == field['points']
    assert row['cpu']['overlap'] > .999
    assert row['cpu']['gradient_delta'] < 1.e-8
    assert row['cpu']['hessian_delta'] < 5.e-8
    assert len(row['displaced']) == 4 and row['overlap'] > .999
    assert row['gradient_fd'][-1] < 2.e-8
    assert row['diagonal_fd'][-1] < 5.e-6
    assert row['hessian_fd'][-1] < 5.e-8
