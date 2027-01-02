"""Independent differential and integral checks for fitted MP2 density response."""
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df
from scipy.linalg import solve as positive_solve

from benchmarks import mp2_ri_motion as bench
from benchmarks import mp2_ri_motion_orca as native
from benchmarks.spinor_hessian import _diff, molecule
from electrolites import mp2_density_motion as md
from electrolites import mp2_spatial_raman as mr
from electrolites._mp2_ri_response import Interactions


@pytest.mark.parametrize('method', native.METHODS)
@pytest.mark.parametrize('label,frozen,corr', [('water', 0, False), ('water', 1, True),
                                              ('LiH', 1, False), ('cart', 0, False)])
def test_independent_derivatives(method, label, frozen, corr):
    r = bench.check(label, method, frozen, corr=corr)
    assert max(r[k] for k in ('density', 'alpha', 'electrons', 'residual')) < 1.e-9
    assert max(r['density_derivative'], r['dipole_derivative']) < 1.e-7
    assert r['raman'] < 3.e-7


@pytest.mark.parametrize('method', native.METHODS)
def test_energy_probe(method):
    result = bench.energy('water', method, 1)
    for tag in ('total', 'correlation'):
        assert result[tag]['error'] < 2.e-7


def test_move_auxiliary_and_metric():
    """Keep the orbital basis still and isolate both auxiliary terms."""
    m = molecule('water')
    v = bench.direction(m)
    x = native.solve(m, method='jk')
    op = Interactions(x, native.PAIR, True)
    c = np.eye(m.nao)
    g, w = op.build(c)
    dg, dw = op.derivative(v)
    for idx, aux, original, derivative in ((0, op.jk, g, dg), (-1, op.mp2, w, dw)):
        fixed = aux.intor('int2c2e')

        def product(mol, fitted, metric):
            raw = df.incore.aux_e2(mol, fitted).reshape(-1, fitted.nao)
            return (raw @ positive_solve(metric, raw.T, assume_a='pos')).reshape(original.shape)

        def moved(t):
            p = m.atom_coords()+t*v
            mol = m.set_geom_(p, unit='Bohr', inplace=False)
            a = aux.set_geom_(p, unit='Bohr', inplace=False)
            return (product(mol, a, a.intor('int2c2e')), product(mol, a, fixed),
                    product(mol, aux, fixed))

        assert_allclose(original, product(m, aux, fixed), atol=1.e-11, rtol=0.)
        full, no_metric, only_ao = _diff(moved, .001)
        assert_allclose(derivative, full, atol=3.e-9, rtol=0.)
        assert np.max(abs(full-no_metric)) > .01
        assert np.max(abs(no_metric-only_ao)) > .01
        assert_allclose(op.derivative(np.ones_like(v))[idx], 0., atol=2.e-12)


@pytest.mark.parametrize('method', native.METHODS)
def test_modes_and_invariants(method):
    m = molecule('water')
    mf = native.solve(m, method=method)
    xyz = m.atom_coords()
    v = bench.direction(m)
    rotation = np.cross([.3, -.53, .15], xyz)
    vecs = np.array([v, v*1.e-12, -v*2., xyz*0.+.3, rotation, v*0.])
    kw = dict(auxbasis=native.PAIR, frozen=1)
    ref = md.nuclear(mf, **kw)
    got = md.nuclear(mf, vecs, **kw)
    assert_allclose(got.derivative, np.einsum('ij,jkl->ikl', vecs.reshape(6, -1), ref.derivative),
                    atol=1.e-10, rtol=0.)
    assert_allclose(got.derivative[1], got.derivative[0]*1.e-12, atol=1.e-22, rtol=0.)
    z = np.array([.2, .5, .8])
    a = got.project(z, bond=(0, 1), fractional=True)
    assert_allclose(a.derivative.electrons, 0., atol=2.e-11)
    for key in ('charge', 'density', 'first_moment'):
        assert_allclose(getattr(a.derivative, key)[3:], 0., atol=2.e-10)
    b = md.kernel(mf, z, np.zeros_like(v), **kw)
    assert_allclose(b.derivative.charge, 0., atol=1.e-15)
    assert_allclose(b.reference.charge, ref.project(z).reference.charge, atol=1.e-11)


def test_automatic_auxiliary():
    mol = molecule('water')
    mf = native.solve(mol, method='jk')
    v = bench.direction(mol)
    kw = dict(frozen=1, correlation_only=True)
    a = md.nuclear(mf, v, auxbasis='auto', **kw)
    b = md.nuclear(mf, v, auxbasis=df.make_auxbasis(mol, mp2fit=True), **kw)
    assert_allclose(a.derivative, b.derivative, atol=1.e-11)
    s = mr.kernel(mf, [.5], v, auxbasis='auto', **kw)
    e = md.electric(mf, [.5], auxbasis='auto', **kw)
    assert_allclose(s.first.reference.charge, e.first.charge, atol=1.e-11)


def test_errors():
    mol = molecule('water')
    mf = native.solve(mol, method='jk')
    with pytest.raises(NotImplementedError, match='explicit MP2 fit'):
        md.nuclear(mf)
    for bad in [True, False, {}, '', []]:
        with pytest.raises(ValueError, match='auxiliary basis'):
            md.electric(mf, [0.], auxbasis=bad)
    duplicate = {'default': [[0, [1., 1.]], [0, [1., 1.]]]}
    with pytest.raises(ValueError, match='full-rank'):
        md.nuclear(mf, auxbasis=duplicate)
    mf.max_memory = .1
    with pytest.raises(MemoryError):
        mr.kernel(mf, [0.], auxbasis=native.PAIR)


@pytest.mark.parametrize('method,group,study,key', [
    (method, group, study, key)
    for method, group, study, names in native.cases() for key in names
])
def test_native(method, group, study, key):
    rows = json.loads(native.DATA.read_text())[f'{method}-{group}'][key]
    result = native.compare(key, rows, method, study)
    assert result['residual'] < 1.e-9
    if group == 'motion':
        assert result['static'] < 1.e-9
        assert result['unrelaxed'] > 1.e-3
        assert result['motion']['large'] < 1.e-7
        assert result['first']['large'] < 2.e-8
        assert result['second']['large'] < 3.e-5
        assert result['third']['large'] < .003
    else:
        assert result['first']['large'] < 1.e-6
        assert result['second']['large'] < .001
        assert result['second']['trace'] < 1.e-9
