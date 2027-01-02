"""Independent polynomial London phases, magnetic origins and frame changes."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from benchmarks.mp2_london_magnetizability import MODELS, POINT, check, mag, ri, system
from electrolites import magnetizability as hf


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('label,frozen', [('water', 1), ('water', 0), ('cart', 0), ('peroxide', 2)])
def test_complex_fields(model, label, frozen):
    x = check(model, label, frozen)
    assert x['e_corr'] < 1.e-10
    assert max(x['asymmetry'], x['residual']) < 1.e-10
    assert max(x['scf'], x['total']) < 3.e-7
    assert x['corr'] < 5.e-9


@pytest.mark.parametrize('model', ['mp2', 'scs', 'sos', 'os'])
def test_origin_and_frame(model):
    method, auxbasis, os, ss = MODELS[model]
    m = system('peroxide')
    mf = ri.solve(m, method=method)
    kw = dict(frozen=2, auxbasis=auxbasis, c_os=os, c_ss=ss)
    a = mag.kernel(mf, gauge='london', **kw)
    with m.with_common_orig(-POINT):
        before = m._env.copy()
        b = mag.kernel(mf, gauge='london', origin=POINT, **kw)
        assert np.array_equal(before, m._env)
    common = mag.kernel(mf, origin=POINT, **kw)
    assert_allclose(a['total'], a['explicit']+a['response'], atol=1.e-10)
    assert np.max(abs(a['diamagnetic']-b['diamagnetic'])) > 1.
    assert_allclose(b['diamagnetic'], common['diamagnetic'], atol=1.e-11)
    assert np.max(abs(b['total']-common['total'])) > .1
    rot = Rotation.from_rotvec([.55, -.22, .36]).as_matrix()
    rot[:, 0] *= -1
    other = m.set_geom_(m.atom_coords() @ rot+POINT, unit='Bohr', inplace=False)
    c = mag.kernel(ri.solve(other, method=method), gauge='london', **kw)
    for key in ('total', 'corr', 'scf'):
        assert_allclose(a[key], b[key], atol=1.e-10, rtol=0)
        assert_allclose(c[key], rot.T @ a[key] @ rot, atol=2.e-9, rtol=0)


@pytest.mark.parametrize('label', ['cart', 'peroxide'])
def test_hf_limit(label):
    mf = ri.solve(system(label), method='exact')
    ref = hf.magnetizability(mf, origin=-POINT, tol=1.e-11)
    val = mag.kernel(mf, origin=-POINT, gauge='london', c_os=0., c_ss=0.)
    for key in ('total', 'diamagnetic', 'paramagnetic', 'explicit', 'response'):
        assert_allclose(val[key], ref[key], atol=3.e-9, rtol=0)
    assert_allclose(val['corr'], 0., atol=1.e-11)


def test_rijk_uses_only_charge_integrals(monkeypatch):
    m = system('water')
    mf = ri.solve(m, method='jk')
    original = type(m).intor

    def guarded(self, name, *args, **kwargs):
        if name.startswith('int2e'):
            assert name == 'int2e_gg1'
            sh = kwargs['shls_slice']
            assert sh[5] == sh[6] and sh[7] == sh[6]+1
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(type(m), 'intor', guarded)
    x = mag.kernel(mf, auxbasis=ri.PAIR, gauge='london')
    assert np.isfinite(x['total']).all()
    with pytest.raises(ValueError, match='gauge'):
        mag.kernel(mf, auxbasis=ri.PAIR, gauge='giao')


def test_native_scf_terms():
    import json
    from benchmarks import mp2_london_magnetizability_orca as native

    data = json.loads(native.DATA.read_text())
    results = native.compare(data)
    assert len(results) == 9
    for name, row in results.items():
        assert row['energy'] < 3.e-9
        assert row['hf_limit'] < 3.e-9
        assert row['probe'] < 2.e-9
        assert row['corr'] > .02
        if name.endswith('exact'):
            assert row['scf'] < 2.e-9
        else:
            assert row['scf'] > 3.e-6
        if name.endswith('jk'):
            assert row['exact_second'] > 1.e-6
