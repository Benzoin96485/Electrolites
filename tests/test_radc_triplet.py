"""Spin projection, complete spectra and independent transition operators."""
from copy import copy
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import dft, gto, scf

pytest.importorskip('pyscf.adc.uadc_ee')
from benchmarks.adc_df import RI, ao_fit  # noqa: E402
from benchmarks import radc_triplet as bench, radc_triplet_orca as native  # noqa: E402
from benchmarks.uadc_xas import errors  # noqa: E402
from electrolites import adc_ops, radc_triplet, uadc_grad, uadc_population  # noqa: E402


@pytest.fixture(scope='module')
def water():
    return bench.reference()


@pytest.mark.parametrize('no,nv', [(1, 1), (1, 6), (2, 1), (2, 3), (3, 2), (4, 7)])
def test_odd_space(no, nv):
    rng = np.random.default_rng(481)
    q = radc_triplet._Space(no, nv)
    v = rng.normal(size=q.size)
    x = q.expand(v)
    y = rng.normal(size=q.full)
    assert_allclose(q.reduce(x), v, atol=1.e-14)
    assert_allclose(x @ y, v @ q.reduce(y), atol=1.e-13)
    n, m = no*nv, no*(no-1)*nv*(nv-1)//4
    assert q.size == n + m + n*(n-1)//2
    single_a, single_b, aa, ab, bb = np.split(x, [n, 2*n, 2*n+m, 2*n+m+n*n])
    assert_allclose(single_a, -single_b)
    assert_allclose(aa, -bb)
    t = ab.reshape(no, no, nv, nv)
    assert_allclose(t, -t.transpose(1, 0, 3, 2))
    assert_allclose(q.expand(q.reduce(y)), .5*np.concatenate([
        y[:n]-y[n:2*n], y[n:2*n]-y[:n], y[2*n:2*n+m]-y[2*n+m+n*n:],
        (y[2*n+m:2*n+m+n*n].reshape(no, no, nv, nv) -
         y[2*n+m:2*n+m+n*n].reshape(no, no, nv, nv).transpose(1, 0, 3, 2)).ravel(),
        y[2*n+m+n*n:]-y[2*n:2*n+m]]), atol=1.e-13)


@pytest.mark.parametrize('name,frozen,fit,nroots', [
    ('water', 0, False, 5), ('water', 1, False, 5), ('water', 0, True, 4),
    ('water', (0, 3), False, 4), ('water', (1, 5), False, 3),
    ('lih', 0, False, 6), ('ammonia', 1, True, 5), ('methylene', 1, False, 4)])
def test_independent_spin_operator(name, frozen, fit, nroots):
    mf = bench.reference(name)
    eri = ao_fit(mf.mol) if fit else None
    ref = bench.independent(mf, frozen, nroots=nroots, eri=eri)
    a = radc_triplet.solve(mf, nroots, frozen=frozen, auxbasis=RI if fit else None)
    assert a.conv.all() and max(a.residual) < 1.e-11
    assert a.spin_channels == ('triplet',)*nroots
    assert not a.truncated_multiplet
    actual = bench.result(a)
    for key, value in errors(ref, actual).items():
        assert value < 1.e-9, (key, value)
    assert_allclose(a.X[0], -a.X[1], atol=1.e-12)
    assert_allclose(a.P, 0., atol=1.e-22)
    assert_allclose(actual.difference[0], actual.difference[1], atol=2.e-12)
    if name == 'methylene':
        assert a.E[0] < 0.  # RHF is not the lowest spin state.
        with pytest.raises(ValueError, match='positive'):
            adc_ops.analyze(a)
    else:
        assert_allclose(adc_ops.analyze(a, group_degenerate=True)['f_length'], 0., atol=1.e-22)


def test_complete_and_one_dimension():
    mf = bench.reference('hydrogen')
    a = radc_triplet.solve(mf)
    assert len(a.E) == a.triplet_dimension == 1 and np.isposinf(a.next_energy)
    assert_allclose(a.E, bench.independent(mf).energy, atol=2.e-13, rtol=0.)
    with pytest.raises(ValueError, match='nroots'):
        radc_triplet.solve(mf, 2)
    mf = bench.reference('lih')
    ref = bench.independent(mf)
    a = radc_triplet.solve(mf, len(ref.energy))
    assert len(a.E) == a.triplet_dimension and np.isposinf(a.next_energy)
    assert_allclose(a.E, ref.energy, atol=2.e-12, rtol=0.)


@pytest.mark.parametrize('aux', [None, RI])
def test_ordered_operators(water, aux):
    from pyscf.adc import radc_ao2mo, uadc_ao2mo

    # Three occupied and two virtual orbitals. A packed virtual pair
    # then coincides in size with the occupied axis.
    funcs = radc_ao2mo.unpack_eri_1, uadc_ao2mo.unpack_eri_1
    pairs = [(0, 1), (2, 0), (0, 3)]
    frozen = (0, 3)
    ref = bench.independent(water, frozen, 4, eri=ao_fit(water.mol) if aux else None,
                            state_pairs=pairs)
    a = radc_triplet.solve(water, 4, frozen=frozen, auxbasis=aux)
    assert funcs == (radc_ao2mo.unpack_eri_1, uadc_ao2mo.unpack_eri_1)
    actual = bench.result(a)
    phases = np.sign(np.einsum('snpq,snpq->n', ref.transition, actual.transition))
    for k, (i, j) in enumerate(pairs):
        x = adc_ops.transition_density(a, i, j, spin_resolved=True)
        assert_allclose(x*phases[i]*phases[j], ref.state_pairs[:, k], atol=3.e-11, rtol=0.)
        assert_allclose(x.sum(0).T, adc_ops.transition_density(a, j, i), atol=1.e-12)
    state = uadc_population.solve(a)[0]
    assert_allclose(state.difference, actual.difference[:, 0], atol=1.e-11)
    assert_allclose(state.dm_0k, actual.transition[:, 0], atol=1.e-11)
    assert_allclose(state.nto().singular_values, 0., atol=1.e-11)
    assert state.nto(spin_resolved=True).singular_values.max() > .4
    assert max(adc_ops.transient(a)['f_length']) > .01
    if aux:
        a.with_df = None
        with pytest.raises(ValueError, match='density fitting'):
            uadc_population.solve(a)


def test_truncated_spatial_group():
    mf = bench.reference('ammonia')
    with pytest.warns(RuntimeWarning, match='degenerate'):
        partial = radc_triplet.solve(mf, 2, frozen=1)
    assert partial.truncated_multiplet
    for fn in (lambda: uadc_population.solve(partial, [1]),
               lambda: uadc_grad.kernel(partial, 1), lambda: adc_ops.analyze(partial)):
        with pytest.raises(ValueError, match='complete|increase nroots'):
            fn()
    complete = radc_triplet.solve(mf, 3, frozen=1)
    assert_allclose(complete.E[:2], partial.E, atol=3.e-12, rtol=0.)
    assert_allclose(complete.E[2], partial.next_energy, atol=3.e-12, rtol=0.)
    partial.kernel(nroots=3)
    assert not partial.truncated_multiplet
    assert_allclose(partial.next_energy, complete.next_energy)
    assert_allclose(partial.E, complete.E)
    partial.method_type = 'ip'
    with pytest.raises(NotImplementedError, match='triplet'):
        partial.kernel()
    p = uadc_population.solve(complete, [1, 2], group_degenerate=True)[0]
    assert p.indices == (1, 2)
    assert_allclose(p.difference[0], p.difference[1], atol=3.e-11)


def test_implicit_buffer_and_dark_states(water):
    single = radc_triplet.solve(water)
    multiple = radc_triplet.solve(water, 4)
    a, b = (uadc_grad.kernel(calc) for calc in (single, multiple))
    assert_allclose(a.gap, multiple.E[1]-multiple.E[0], atol=1.e-11)
    assert_allclose(a.gradient, b.gradient, atol=2.e-10)
    assert_allclose(a.dm1, b.dm1, atol=2.e-10)
    assert_allclose(a.spin_dm1, 0., atol=1.e-10)
    assert_allclose(multiple._adc_es.get_spin_square()[0], 2., atol=1.e-10)
    assert_allclose(a.gradient.sum(0), 0., atol=5.e-10)
    state = uadc_population.solve(single, relaxed=True)[0]
    assert_allclose(a.dm1, state.excited, atol=1.e-10)


def test_davidson_and_omitted_properties():
    mf = bench.reference('water', '6-31g')
    a = radc_triplet.solve(mf, 3, compute_properties=False)
    b = radc_triplet.solve(mf, 5, tol_residual=1.e-9)
    assert a.triplet_dimension > 512
    assert a.X is a.P is None
    assert_allclose(a.E, b.E[:3], atol=1.e-11, rtol=0.)
    assert_allclose(a.next_energy, b.E[3], atol=1.e-11)
    assert_allclose(np.abs(a.U.T @ b.U[:, :3]), np.eye(3), atol=2.e-8)
    with pytest.raises(ValueError, match='properties'):
        uadc_population.solve(a)
    with pytest.raises(RuntimeError, match='converge'):
        radc_triplet.solve(mf, 3, max_cycle=1, tol_residual=1.e-12)


@pytest.mark.parametrize('kw', [
    dict(frozen=-1), dict(frozen=[1, 1]), dict(frozen=5), dict(frozen=[5, 6]),
    dict(frozen=[7]), dict(frozen=[[1], [1]]), dict(frozen=True),
    dict(gpu='no'), dict(tol_residual=np.nan), dict(tol_residual=False),
    dict(nroots=0), dict(nroots=True), dict(nroots=2.5), dict(max_cycle=0)])
def test_invalid_options(water, kw):
    with pytest.raises((TypeError, ValueError)):
        radc_triplet.solve(water, **kw)


def test_reference_checks(water):
    for mf in (water.to_uhf(), dft.RKS(water.mol),
               scf.ROHF(gto.M(atom='Li 0 0 0', spin=1, verbose=0))):
        with pytest.raises(TypeError):
            radc_triplet.solve(mf)
    with pytest.raises(RuntimeError, match='converge'):
        radc_triplet.solve(scf.RHF(water.mol))
    mf = copy(water)
    mf.mo_occ = water.mo_occ[::-1]
    with pytest.raises(ValueError, match='occupied'):
        radc_triplet.solve(mf)
    mf.mo_occ = water.mo_occ
    mf.mo_coeff = water.mo_coeff*1.1
    with pytest.raises(ValueError, match='orthonormal'):
        radc_triplet.solve(mf)


def test_native_spin_and_selected_roots():
    data = json.loads(native.DATA.read_text())
    assert native.validate(data) == 45
    ad = json.loads(native.DATA.with_name('radc_triplet_adcc.json').read_text())
    for name, ref in ad.items():
        assert_allclose(ref['projected'], ref['triplet'], atol=2.e-11, rtol=0.)
        assert max(ref['residual']) <= 1.e-9
        x = data[name+'-adc-true']
        for val in x['rhs']:
            assert min(abs(np.array(ref['singlet'])-val)) < 1.e-4
            assert min(abs(np.array(ref['triplet'])-val)) > 1.e-3
        assert max(line[-1] for line in x['length']) > .01
    assert ad['formaldehyde']['count'] == [0, 1, 2, 3, 4]
    def roots(key):
        return data['formaldehyde-'+key]['rhs']
    full = roots('roots12-default')[:4]
    assert roots('adc-default') == [full[i] for i in (0, 2, 3)]
    assert roots('adc-true') == [full[i] for i in (0, 1, 3)]
    for n in (4, 6, 8, 10, 12):
        for flag in ('default', 'true'):
            assert_allclose(roots(f'roots{n}-{flag}')[:4], full, atol=1.e-6, rtol=0.)
