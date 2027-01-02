"""Fitted and conventional common-origin orbital magnetic curvature."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from benchmarks import mp2_magnetizability_orca as native
from benchmarks.mp2_magnetizability import MODELS, POINT, check, mag, ri, system
from electrolites import magnetizability as hf
from electrolites import mp2_magnetic


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('label,frozen', [('water', 1), ('water', 0), ('cart', 0), ('peroxide', 2)])
def test_complex_fields(model, label, frozen):
    x = check(model, label, frozen)
    assert x['e_corr'] < 1.e-10
    assert max(x['asymmetry'], x['residual']) < 1.e-10
    assert max(x['scf'], x['total']) < 3.e-7
    assert x['corr'] < 3.e-9


@pytest.mark.parametrize('method', ri.METHODS)
def test_density_and_weights(method):
    mf = ri.solve(system('water'), method=method)
    kw = dict(frozen=1, auxbasis=ri.PAIR)
    opts = dict(c_os=1.2, c_ss=1/3, **kw)
    d = mp2_magnetic.relaxed_density(mf, tol=1.e-12, **opts)
    a = mag.kernel(mf, **opts)
    assert a['gauge'] == 'common'
    assert_allclose(a['diamagnetic'], hf._langevin(mf.mol, d, a['origin']), atol=1.e-9, rtol=0)
    assert_allclose(a['total'], a['diamagnetic']+a['paramagnetic'], atol=1.e-12, rtol=0)
    assert_allclose(a['principal'].mean()*hf.AU2SI, a['isotropic_si'], atol=1.e-12)
    os, ss, ref = [mag.kernel(mf, c_os=x, c_ss=y, **kw) for x, y in ((1, 0), (0, 1), (0, 0))]
    assert_allclose(a['scf'], ref['total'], atol=1.e-11, rtol=0)
    assert_allclose(a['corr'], 1.2*os['corr']+ss['corr']/3, atol=1.e-11, rtol=0)
    assert_allclose(ref['corr'], 0., atol=1.e-12)


@pytest.mark.parametrize('model', ['mp2', 'sos', 'scs'])
def test_rotation_translation_and_origin(model):
    method, auxbasis, os, ss = MODELS[model]
    mol = system('peroxide')
    mf = ri.solve(mol, method=method)
    rot = Rotation.from_rotvec([.55, -.22, .36]).as_matrix()
    rot[:, 0] *= -1
    other = mol.set_geom_(mol.atom_coords() @ rot+POINT, unit='Bohr', inplace=False)
    kw = dict(frozen=2, auxbasis=auxbasis, c_os=os, c_ss=ss)
    a = mag.kernel(mf, origin=np.zeros(3), **kw)
    with mol.with_common_orig(-POINT):
        before = mol._env.copy()
        b = mag.kernel(mf, origin=POINT, **kw)
        assert np.array_equal(before, mol._env)
    c = mag.kernel(ri.solve(other, method=method), origin=POINT, **kw)
    for key in ('total', 'corr', 'diamagnetic', 'paramagnetic'):
        assert_allclose(c[key], rot.T @ a[key] @ rot, atol=2.e-9, rtol=0)
    assert np.max(abs(a['total']-b['total'])) > .1


def test_invalid_inputs():
    mf = ri.solve(system('water'), method='exact')
    with pytest.raises(NotImplementedError, match='real'):
        mag.kernel(mf, origin=[1, 2, 1j])
    for origin in ([1, 2], [1, 2, np.inf]):
        with pytest.raises(ValueError):
            mag.kernel(mf, origin=origin)
    for args in (dict(c_os=True), dict(c_ss=np.nan), dict(auxbasis=''), dict(frozen=True)):
        with pytest.raises(ValueError):
            mag.kernel(mf, **args)
    with pytest.raises(NotImplementedError, match='explicit MP2 fit'):
        mag.kernel(ri.solve(mf.mol, method='jk'))
    mf.max_memory = 0
    with pytest.raises(MemoryError):
        mag.kernel(mf, auxbasis=ri.PAIR)


def test_native_scope():
    data = json.loads(native.DATA.read_text())
    assert len(data) == 20
    for name, row in data.items():
        if name in native.REJECT:
            assert row['diagnostic'] == native.REJECT[name]
            assert not row['normal']
        else:
            assert row['normal']
        if row['printed']:
            assert name.endswith('-london') and row['method'] == 'SCF'
        else:
            assert 'tensor' not in row
    for key, x in native.compare(data).items():
        assert x['energy'] < 2.e-9
        assert x['common_correlation'] > .04
        if key in native.REFERENCES:
            assert x['native_change'] == 0.
