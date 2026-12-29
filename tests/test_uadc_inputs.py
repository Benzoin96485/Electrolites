"""UADC input checks run before allocating CUDA tensors."""
from copy import copy

import numpy as np
import pytest
from pyscf import dft, gto, scf

pytest.importorskip('cupy')
pytest.importorskip('pyscf.adc.uadc_ee')
from electrolites.adc_gpu import UADC  # noqa: E402
from electrolites.uadc_gpu import _blocks  # noqa: E402


@pytest.fixture(scope='module')
def nh2():
    mol = gto.M(atom='N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45', spin=1,
                basis='sto-3g', verbose=0)
    return scf.UHF(mol).run(conv_tol=1.e-12)


def test_frozen_layout(nh2):
    a = UADC(nh2, frozen=1)
    assert a._nocc == (4, 3) and a._nvir == (2, 3)
    a = UADC(nh2, frozen=([0], [0, 6]))
    assert a._nocc == (4, 3) and a._nvir == (2, 2)
    x, y = a.get_frozen_mask()
    assert not x[0] and x[6] and not y[0] and not y[6]
    x[0] = True
    assert not a.get_frozen_mask()[0][0]
    b = UADC(nh2, frozen=(None, 1))
    assert b._nocc == (5, 3) and b._nvir == (2, 3)
    assert _blocks('ip', (5, 4), (2, 3)) == (5, 4, 20, 60, 40, 18)
    assert _blocks('ea', (5, 4), (2, 3)) == (2, 3, 5, 24, 30, 12)
    assert _blocks('ee', (5, 4), (2, 3)) == (10, 12, 10, 120, 18)


def test_reject_reference(nh2):
    for mf in (scf.ROHF(nh2.mol), dft.UKS(nh2.mol)):
        with pytest.raises(TypeError, match='UHF'):
            UADC(mf)
    for key, val, error in [
        ('converged', False, RuntimeError),
        ('with_df', object(), NotImplementedError),
        ('mo_coeff', nh2.mo_coeff.astype(complex), NotImplementedError),
        ('mo_energy', nh2.mo_energy * np.nan, ValueError),
        ('mo_occ', nh2.mo_occ * .5, ValueError),
        ('mo_occ', nh2.mo_occ[:, ::-1], ValueError),
        ('mo_energy', nh2.mo_energy * 0, ValueError),
    ]:
        mf = copy(nh2)
        setattr(mf, key, val)
        with pytest.raises(error):
            UADC(mf)


def test_options_and_frozen(nh2):
    for frozen in (True, -1, 4, (0, 9), (None,), (1, 1, 1), np.array(1),
                   ([-1], []), ([0, 0], None), (None, [7]), ([5, 6], []),
                   ([True], None), ([.5], [])):
        with pytest.raises(ValueError):
            UADC(nh2, frozen=frozen)
    for k, v in (('method_type', 'sf'), ('method', 'adc(2)-x'), ('method', 'adc(3)')):
        with pytest.raises(NotImplementedError):
            UADC(nh2, **{k: v})
    with pytest.raises(ValueError):
        UADC(nh2, compute_properties=1)
    for k, v in (('ncvs', 1), ('method', 'adc(3)'), ('with_df', object())):
        a = UADC(nh2)
        setattr(a, k, v)
        with pytest.raises(NotImplementedError):
            a.kernel()


def test_invalid_kernel_inputs(nh2):
    a = UADC(nh2)
    for roots in (False, 0, -1, 1.5, 171):
        with pytest.raises(ValueError, match='nroots'):
            a.kernel(roots)
    with pytest.raises(NotImplementedError):
        a.kernel(eris=object())
    for attr in ('get_spin_square', 'make_ref_rdm1', 'make_rdm1',
                 'compute_dyson_mo', 'transition_density'):
        with pytest.raises(RuntimeError, match='kernel'):
            getattr(a, attr)()
    for k, v in (('max_cycle', 0), ('max_space', False), ('tol_residual', np.inf),
                 ('conv_tol', 0.)):
        a = UADC(nh2)
        setattr(a, k, v)
        with pytest.raises(ValueError):
            a.kernel()


def test_packed_last_pair(nh2):
    """The triangular pair in a UHF OVvv transform is always the final axis."""
    from benchmarks.uadc import axis_case

    case = axis_case(nh2)
    assert case['packed'] == (3, 3, 3)
    assert case['required'] == (3, 3, 2, 2)
    assert case['direct_error'] < 2.e-12
    if case['native'] != case['required']:
        assert case['native'] == (2, 2, 3, 3)
        assert set(case['errors']) == {'ip', 'ea', 'ee'}
        assert all('broadcast' in exc for exc in case['errors'].values())
