"""Fitted SCF, projected response and doubles on an actual CUDA device."""
import pytest

from benchmarks.td_df_control import check

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('only_j', [True, False])
@pytest.mark.parametrize('model,spin,singlet,tda', [
    (None, 0, True, True), (None, 0, False, True), (None, 1, None, True),
    ('B2PLYP', 0, False, False), ('B2PLYP', 1, None, True),
    ('WB2PLYP', 0, True, True), ('WB2PLYP', 1, None, False),
])
def test_device_parent_and_determinants(model, spin, singlet, tda, only_j, monkeypatch):
    from gpu4pyscf.df.df_jk import _DFHF

    def forbid(*args, **kwargs):
        raise AssertionError('unexpected transfer of the reference to the host')

    monkeypatch.setattr(_DFHF, 'to_cpu', forbid)
    errors = check(model, spin, singlet, tda, only_j, gpu=True,
                   solver='iterative' if only_j else 'dense')
    assert max(errors['fock'], errors['canonical']) < 2e-7
    assert max(errors['action'], errors['roots']) < 2e-7
    assert errors['residual'] < 1e-8
    assert max(errors['x+y'], errors.get('x', 0.)) < 1e-9


@pytest.mark.parametrize('spin', [0, 1])
def test_device_frozen(spin):
    import numpy as np
    from pyscf import gto
    from benchmarks.td_df_control import AUX, JFIT, JKFIT, NH2, WATER
    from electrolites import cis_d, dh_td

    mol = gto.M(atom=NH2 if spin else WATER, basis='sto-3g', spin=spin, verbose=0)
    if spin:
        api, args = dh_td, ('WB2PLYP',)
        mf = api.reference(mol, *args, gpu=True, jkfit=JKFIT)
        mf.grids.level, mf.small_rho_cutoff = 1, 0.
    else:
        api, args = cis_d, ()
        mf = api.reference(mol, gpu=True, jfit=JFIT)
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
    td = (mf.TDDFT() if spin else mf.TDA()).set(nstates=2, conv_tol=1e-9)
    occ = tuple(list(range(n-1, 0, -1)) for n in mol.nelec)
    frozen = api.solve_frozen(td, 1, solver='dense')
    window = api.solve_window(td, occupied=occ if spin else occ[0], solver='dense')
    a, b = [api.analyze(obj, *args, auxbasis=AUX) for obj in (frozen, window)]
    assert a['backend'] == b['backend'] == 'gpu'
    assert a['ncore'] == 1 and b['ncore'] is None and td.xy is None
    for key in ('excitation', 'components'):
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-9)
