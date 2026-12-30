"""Nonrectangular singles projection and unrestricted doubles on CUDA."""
import numpy as np
import pytest
from pyscf import gto

from benchmarks.td_df_control import AUX, JFIT, JKFIT, NH2, WATER
from benchmarks.td_pair_mask import check, selection
from electrolites import cis_d, dh_td


cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('model,singlet,tda,fit', [
    (None, False, True, 'ri-jk'), (None, None, True, 'ri-j'),
    ('B2PLYP', True, False, 'ri-j'), ('B2PLYP', None, True, 'ri-jk'),
    ('WB2PLYP', False, False, 'ri-jk'), ('WB2PLYP', None, False, 'ri-j'),
])
def test_device_principal_block_and_determinants(model, singlet, tda, fit, monkeypatch):
    from gpu4pyscf.df.df_jk import _DFHF

    def fail(*args, **kwargs):
        raise AssertionError('device reference transferred to host')

    monkeypatch.setattr(_DFHF, 'to_cpu', fail)
    errors, _ = check(model, singlet, tda, fit, gpu=True)
    assert errors.pop('residual') < 1e-8
    assert max(errors.values()) < 2e-7


@pytest.mark.parametrize('spin,model', [(0, None), (1, None), (0, 'WB2PLYP'), (1, 'B2PLYP')])
def test_device_mask_arrays_and_list_limit(spin, model):
    mol = gto.M(atom=NH2 if spin else WATER, basis='6-31g', spin=spin, verbose=0)
    api, args = (dh_td, (model,)) if model else (cis_d, ())
    fits = {} if model == 'WB2PLYP' else dict(jkfit=JKFIT) if spin else dict(jfit=JFIT)
    mf = api.reference(mol, *args, gpu=True, **fits)
    if model:
        mf.grids.level, mf.small_rho_cutoff = 1, 0.
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
    td = (mf.TDDFT() if model else mf.TDA()).set(nstates=2, conv_tol=1e-9)
    opts = selection(spin)
    masks = opts.pop('pair_mask')
    masks = [cp.asarray(v) for v in (masks if spin else [masks])]
    ones = [cp.ones_like(m) for m in masks]
    regular = api.solve_window(td, **opts)
    complete = api.solve_window(td, **opts, pair_mask=ones if spin else ones[0])
    control = dict(doubles='orca7-nori') if model == 'WB2PLYP' else {}

    def analyze(root):
        return api.analyze(root, *args, auxbasis=AUX, **control)

    a, b = analyze(regular), analyze(complete)
    for key in ('excitation', 'components'):
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-9)
    if spin:
        masks[0].fill(False)
    root = api.solve_window(td, **opts, pair_mask=masks if spin else masks[0], solver='iterative')
    assert all(isinstance(v, cp.ndarray) for v in (root.xy[0][0] if spin else [root.xy[0][0]]))
    assert root.pair_count == sum(int(cp.count_nonzero(v)) for v in masks)
    for mask in masks:
        mask.fill(True)
    result = analyze(root)
    assert result['backend'] == 'gpu' and max(result['root_residual']) < 1e-8
    if spin:
        assert not result['pair_mask'][0].any()
        assert not bool(cp.any(root.xy[0][0][0]))
    # A tiny off-mask entry survives the normalization tolerance but must
    # still fail the support check, including Y in full response.
    value = root.xy[0][int(bool(model))]
    first = value[0] if spin else value
    mask = result['pair_mask'][0] if spin else result['pair_mask']
    first[cp.asarray(~mask)] = 1e-15
    with pytest.raises(ValueError, match='outside pair_mask'):
        analyze(root)
