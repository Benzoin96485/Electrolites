"""Host UADC populations, independent AO checks and manifold invariance."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf

pytest.importorskip('pyscf.adc.uadc_ee')
from benchmarks.uadc import cpu, reference  # noqa: E402
from benchmarks.uadc_population import comparison, control  # noqa: E402
from electrolites.uadc_population import solve  # noqa: E402


@pytest.fixture(scope='module')
def nh2():
    return reference()


def restricted(atom, basis):
    mol = gto.M(atom=atom, basis=basis, verbose=0)
    return scf.RHF(mol).run(conv_tol=1.e-12).to_uhf()


def check_state(state, delta):
    s = state.mol.intor_symmetric('int1e_ovlp')
    assert_allclose(state.excited, state.excited.swapaxes(-1, -2), atol=1.e-11, rtol=0.)
    assert_allclose(np.einsum('spq,pq->s', state.difference, s), state.delta_occupations,
                    atol=1.e-11, rtol=0.)
    assert_allclose(sum(state.delta_occupations), delta, atol=1.e-10, rtol=0.)
    for spin in (False, True):
        ndo = state.ndo(spin_resolved=spin)
        identity = np.eye(s.shape[0])
        c = ndo.coefficients
        assert_allclose(c.swapaxes(-1, -2) @ s @ c, [identity]*2 if spin else identity,
                        atol=1.e-10, rtol=0.)
        pos, neg = ndo.split()
        assert_allclose(pos-neg, state.difference if spin else state.difference.sum(0),
                        atol=1.e-10, rtol=0.)
        result = state.analyze(spin_resolved=spin)
        assert_allclose(result['attachment_weight'] - result['detachment_weight'],
                        delta, atol=1.e-10, rtol=0.)
        for key in ('mulliken', 'lowdin'):
            t = result[key]
            assert_allclose(t['delta_charges'].sum(), -delta, atol=1.e-10, rtol=0.)
            assert_allclose(t['detachment']-t['attachment'], t['delta_charges'],
                            atol=1.e-10, rtol=0.)
            if spin:
                assert_allclose(t['attachment_spin']-t['detachment_spin'], t['delta_spin'],
                                atol=1.e-10, rtol=0.)
            if delta:
                assert 'f' not in result and 'weight' not in result and 'transition_0k' not in t
                assert_allclose(t['dyson'].sum(), state.pole_strength, atol=1.e-10, rtol=0.)
            else:
                assert 'pole_strength' not in result and 'dyson' not in t
        if delta == 0 and state.index is not None:
            for direction in ('0k', 'k0'):
                w, hole, particle = state.nto(direction, spin_resolved=spin)
                actual = (particle * w[..., None, :]) @ hole.swapaxes(-1, -2)
                assert_allclose(actual, state.dm_0k if spin else state.dm_0k.sum(0),
                                atol=1.e-10, rtol=0.)
    if delta:
        assert state.f is state.dm_0k is state.dm_k0 is None
        with pytest.raises(ValueError, match='EE'):
            state.nto()
    elif state.index is not None:
        assert state.dyson is state.dyson_density is state.pole_strength is None
        dip = state.mol.intor('int1e_r', comp=3)
        mu = np.einsum('spq,xpq->x', state.dm_0k, dip)
        assert_allclose(2./3*state.excitation*(mu @ mu), state.f, atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('kind,delta', [('ee', 0), ('ip', -1), ('ea', 1), ('cvs', -1)])
def test_host_operators(nh2, kind, delta):
    ref = control(nh2, kind)
    before = ref._adc_es.U.copy()
    states = solve(ref, (1, 0))
    assert [s.index for s in states] == [1, 0]
    assert np.array_equal(before, ref._adc_es.U)
    for state in states:
        check_state(state, delta)
        assert max(comparison(ref, state).values()) < 1.e-10
        assert_allclose(state.energy, ref.scf_energy+ref.e_corr+state.excitation)
        assert state.method.startswith('CVS-') == (kind == 'cvs')
        if delta:
            assert abs(state.pole_strength - 1.) > 1.e-5
            assert state.dyson.shape == (2, nh2.mol.nao)


@pytest.mark.parametrize('kind', ['ip', 'ea'])
def test_complete_charged_manifold(kind):
    mf = restricted('H 0 0 0; H 0 0 .74', 'sto-3g')
    ref = control(mf, kind)
    with pytest.raises(ValueError, match='isolated'):
        solve(ref, (0,))
    with pytest.raises(ValueError, match='degenerate'):
        solve(ref, (0,), group_degenerate=True)
    state, = solve(ref, (1, 0), group_degenerate=True)
    delta = -1 if kind == 'ip' else 1
    assert state.index is None and state.indices == (0, 1) and state.dyson is None
    assert_allclose(state.delta_occupations, [.5*delta]*2, atol=1.e-10, rtol=0.)
    check_state(state, delta)
    es = ref._adc_es
    assert_allclose(state.pole_strength, sum(es.P[:2]))
    rotation = np.array([[.6, .8], [-.8, .6]])
    es.U[:, :2] = es.U[:, :2] @ rotation
    es.P, es.X = es.get_properties(3)
    rotated, = solve(ref, (0, 1), group_degenerate=True)
    assert_allclose(rotated.excited, state.excited, atol=1.e-11, rtol=0.)
    assert_allclose(rotated.dyson_density, state.dyson_density, atol=1.e-11, rtol=0.)


def test_complete_ee_manifold():
    ref = control(restricted('He 0 0 0', 'cc-pvdz'), 'ee', nroots=9)
    es = ref._adc_es
    group = np.flatnonzero(abs(es.E - es.E[np.argmax(es.P)]) < 1.e-8)
    assert len(group) == 3
    state, = solve(ref, group, group_degenerate=True)
    check_state(state, 0)
    assert state.dm_0k is state.dm_k0 is None
    with pytest.raises(ValueError, match='isolated'):
        state.nto()
    rotation, _ = np.linalg.qr(np.random.default_rng(22).standard_normal((3, 3)))
    es.U[:, group] = es.U[:, group] @ rotation
    es.P, es.X = es.get_properties(9)
    other, = solve(ref, group, group_degenerate=True)
    assert_allclose(other.excited, state.excited, atol=1.e-10, rtol=0.)
    assert_allclose(other.f, state.f, atol=1.e-10, rtol=0.)


def test_reject_invalid(nh2):
    with pytest.raises(TypeError):
        solve(nh2)
    with pytest.raises(RuntimeError, match='kernel'):
        solve(cpu(nh2, 'ip', None))
    approx = cpu(nh2, 'ip', None, approximate=True)
    approx.kernel(nroots=2)
    with pytest.raises(ValueError, match='approx_trans_moments'):
        solve(approx)
    ref = control(nh2, 'ee')
    for indices in (None, (), (0, 0), (-1,), (3,), (False,), (1.,)):
        with pytest.raises(ValueError):
            solve(ref, indices)
    for kwargs in ({'group_degenerate': 1}, {'degeneracy_tol': np.inf},
                   {'degeneracy_tol': -1}, {'degeneracy_tol': True}):
        with pytest.raises(ValueError):
            solve(ref, **kwargs)
    state, = solve(ref)
    for fn in (state.ndo, state.analyze):
        with pytest.raises(NotImplementedError):
            fn(relaxed=True)
    with pytest.raises(ValueError, match='direction'):
        state.nto('xx')
    with pytest.raises(ValueError, match='boolean'):
        state.ndo(spin_resolved=1)
    bad = copy(ref)
    bad.method = 'adc(3)'
    with pytest.raises(NotImplementedError):
        solve(bad)
    es = ref._adc_es
    es.E[0] += .1
    with pytest.raises(RuntimeError, match='residual'):
        solve(ref)
    es.U[0, 0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        solve(ref)


def test_restricted_singlet_limit():
    from pyscf.adc import radc
    from electrolites import adc_population

    mol = gto.M(atom='O 0 0 0; H 0 .75 .49; H 0 -.8 .52', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    adc = radc.RADC(mf)
    adc.method_type = 'ee'
    adc.compute_properties = True
    adc.approx_trans_moments = False
    adc.conv_tol, adc.tol_residual = 1.e-12, 1.e-7
    adc.kernel(nroots=1)
    singlet, = adc_population.solve(adc)
    dark, bright = solve(control(mf.to_uhf(), 'ee'), (0, 1))
    assert abs(dark.f) < 1.e-12
    assert_allclose(bright.excitation, singlet.excitation, atol=1.e-8, rtol=0.)
    assert_allclose(bright.f, singlet.f, atol=1.e-8, rtol=0.)
    assert_allclose(bright.ground, singlet.ground, atol=1.e-9, rtol=0.)
    assert_allclose(bright.excited, singlet.excited, atol=2.e-7, rtol=0.)
    assert_allclose(bright.nto().singular_values, singlet.nto().singular_values,
                    atol=2.e-7, rtol=0.)
    assert_allclose(bright.analyze()['lowdin']['charges'], singlet.analyze()['lowdin']['charges'],
                    atol=2.e-7, rtol=0.)
