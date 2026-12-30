"""Independent checks of restricted charged ADC(2) densities and tracking."""
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto
from pyscf.adc import radc, radc_ip, radc_ea, uadc_ip, uadc_ea

from benchmarks.radc_charged import bend, comparison, control, determinants
from benchmarks.radc_cvs import CO, WATER, reference
from electrolites import adc_population
from electrolites._radc_charged import _density_operator
from electrolites.adc_population import solve
from electrolites.adc_tracking import RADCTracker


@pytest.fixture(scope='module')
def water():
    return reference()


def test_minimal_hydrogen_pair():
    """Parity separates the main line and satellite in each ionic sector."""
    mf = reference('H 0 0 0; H 0 0 .74')
    c, e = mf.mo_coeff, mf.mo_energy
    ao_to_mo = c.T @ mf.get_ovlp()
    gu = np.outer(c[:, 0], c[:, 1])
    eri = mf.mol.intor('int2e')
    t = np.einsum('ij,ijkl,kl', gu, eri, gu) / (2 * (e[0]-e[1]))
    for kind in ('ip', 'ea'):
        adc = control(mf, kind, nroots=2)
        lines = solve(adc, (0, 1), component='alpha')
        for i, line in enumerate(lines):
            alpha = np.eye(2) if kind == 'ea' else np.zeros((2, 2))
            beta = np.diag([1-i, i])
            assert_allclose(ao_to_mo @ line.excited @ ao_to_mo.T, [alpha, beta], atol=1.e-13)
            orbital = 1-i if kind == 'ea' else i
            amplitude = abs(t) if i else 1-.5*t*t
            assert_allclose(abs(ao_to_mo @ line.dyson[0]), amplitude*np.eye(2)[orbital],
                            atol=1.e-13, rtol=0.)
            assert_allclose(line.pole_strength, amplitude**2, atol=1.e-13, rtol=0.)


@pytest.mark.parametrize('kind', ['ip', 'ea'])
@pytest.mark.parametrize('o,v', [(1, 1), (2, 3), (4, 2)])
def test_spatial_action_against_both_pyscf_spin_equations(kind, o, v):
    """Arbitrary doublet with no eigensolver error or orbital symmetry."""
    rng = np.random.default_rng(7653)
    n, m = (o, v) if kind == 'ip' else (v, o)
    s = .1*rng.standard_normal((o, v))
    t = .1*rng.standard_normal((o, o, v, v))
    t = .5*(t+t.transpose(1, 0, 3, 2))
    u, d = rng.standard_normal(n), rng.standard_normal((m, n, n))
    norm = np.sqrt(u@u + np.vdot(d, 2*d-d.swapaxes(1, 2)))
    u, d = u/norm, d/norm
    re = SimpleNamespace(method='adc(2)', method_type=kind, t1=(s,), t2=(t,), _nocc=o, _nvir=v)
    y = np.r_[u, d.ravel()]
    rmod, umod = (radc_ip, uadc_ip) if kind == 'ip' else (radc_ea, uadc_ea)
    actual = _density_operator(re, adc_population._reference(re, np), np)(y)
    assert_allclose(actual.sum(axis=0), rmod.make_rdm1_eigenvectors(re, y, y),
                    atol=2.e-13, rtol=0.)
    same = t-t.swapaxes(2, 3)
    ue = SimpleNamespace(method='adc(2)', t1=((s, s),), t2=((same, t, same),),
                         nocc_a=o, nocc_b=o, nvir_a=v, nvir_b=v)
    i, j = np.tril_indices(n, -1)
    like = (d-d.swapaxes(1, 2))[:, i, j].ravel()
    z = np.r_[u, 0*u, like, d.ravel(), 0*d.ravel(), 0*like]
    assert_allclose(actual, umod.make_rdm1_eigenvectors(ue, z, z), atol=2.e-13, rtol=0.)


@pytest.mark.parametrize('kind,cvs,frozen', [
    ('ip', False, ()), ('ea', False, ()), ('ip', True, ()),
    ('ip', False, (0, 6)), ('ea', False, (0, 6)), ('ip', True, (0, 6)),
])
def test_spin_projected_determinants(water, kind, cvs, frozen):
    core = (int(bool(frozen)),) if cvs else ()
    count = 2 if frozen else 4
    ref = determinants(water, kind, core=core, frozen=frozen)
    while count < len(ref.energy) and ref.energy[count]-ref.energy[count-1] < 1.e-8:
        count += 1
    p = control(water, kind, ncvs=1 if cvs else None, frozen=frozen or None, nroots=count)
    es = p._adc_es
    before = es.U.copy()
    delta = -1 if kind == 'ip' else 1
    for component, counts in [('average', (delta/2, delta/2)),
                              ('alpha', (delta, 0)), ('beta', (0, delta))]:
        states = solve(p, range(count), component=component, group_degenerate=True)
        for st in states:
            assert isinstance(st, adc_population.ChargedState)
            assert st.method.startswith('CVS-') == cvs
            assert_allclose(st.delta_occupations, counts, atol=1.e-11, rtol=0.)
            assert max(comparison(ref, st).values()) < 1.e-10
            assert_allclose(st.energy, p.scf_energy+ref.mp2+st.excitation, atol=1.e-12)
            out = st.analyze(spin_resolved=True)
            assert out['component'] == component
            assert_allclose(out['attachment_weight']-out['detachment_weight'], delta, atol=1.e-10)
            assert_allclose(out['lowdin']['dyson'].sum(), st.pole_strength, atol=1.e-11)
    assert np.array_equal(es.U, before)
    avg, = solve(p)
    assert_allclose(avg.pole_strength, es.P[0], atol=1.e-12)
    with pytest.raises(ValueError, match='Dyson'):
        avg.nto()
    with pytest.raises(NotImplementedError, match='relaxation'):
        avg.ndo(relaxed=True)


def test_degenerate_spatial_basis_changes():
    """Orthogonal or nonorthogonal normalized vectors yield the same projector."""
    p = control(reference(CO), 'ea', frozen=(0, 9), nroots=3)
    es = p._adc_es
    assert abs(es.E[0]-es.E[1]) < 1.e-10 < abs(es.E[1]-es.E[2])
    with pytest.raises(ValueError, match='degenerate'):
        solve(p)
    with pytest.raises(ValueError, match='degenerate'):
        solve(p, group_degenerate=True)
    st, = solve(p, (1, 0), group_degenerate=True)
    assert st.dyson is None and st.index is None
    vectors = es.U[:, :2].copy()
    for transform in (np.array([[.6, .8], [-.8, .6]]), np.array([[1., .8], [0., .6]])):
        es.U[:, :2] = vectors @ transform
        es.P, es.X = es.get_properties(3)
        new, = solve(p, (0, 1), group_degenerate=True)
        assert_allclose(new.dyson_density, st.dyson_density, atol=1.e-11)
        assert_allclose(new.excited, st.excited, atol=1.e-11)
        assert_allclose(new.pole_strength, st.pole_strength, atol=1.e-11)
    es.U[:, 1] = es.U[:, 0]
    es.P, es.X = es.get_properties(3)
    with pytest.raises(ValueError, match='dependent'):
        solve(p, (0, 1), group_degenerate=True)


@pytest.mark.parametrize('kind,core', [('ip', ()), ('ea', ()), ('ip', (0,))])
def test_complete_water_spaces(water, kind, core):
    """Include satellites and dark states with tiny or vanishing Dyson norm."""
    ref = determinants(water, kind, core=core)
    parent = control(water, kind, ncvs=1 if core else None, nroots=None)
    component = 'beta' if kind == 'ip' else 'alpha'
    assert len(parent._adc_es.E) == len(ref.energy)
    states = solve(parent, range(len(ref.energy)), component=component, group_degenerate=True)
    for st in states:
        assert max(comparison(ref, st).values()) < 1.e-7


def test_raw_pyscf_cvs_pair():
    mf = reference(WATER, 'cc-pvdz')
    raw = radc.RADC(mf)
    raw.method_type, raw.ncvs = 'ip', 1
    raw.max_space, raw.max_cycle = 70, 200
    raw.conv_tol, raw.tol_residual = 1.e-12, 1.e-9
    raw.kernel(nroots=4)
    ref = control(mf, 'ip', ncvs=1, nroots=4)
    pair, = solve(raw, (1, 2), group_degenerate=True)
    orth, = solve(ref, (1, 2), group_degenerate=True)
    assert_allclose(pair.pole_strength, orth.pole_strength, atol=1.e-11, rtol=0.)
    assert_allclose(pair.excited, orth.excited, atol=1.e-9, rtol=0.)
    assert_allclose(pair.dyson_density, orth.dyson_density, atol=1.e-11, rtol=0.)


def _solver(mf, kind):
    if kind == 'ee':
        adc = radc.RADC(mf)
        adc.method_type = 'ee'
        adc.kernel(nroots=3)
        return adc
    return control(mf, 'ip' if kind == 'cvs' else kind, ncvs=1 if kind == 'cvs' else None)


@pytest.mark.parametrize('kind', ['ee', 'ip', 'ea', 'cvs'])
def test_ao_tracking(water, kind):
    a, b = _solver(water, kind), _solver(reference(WATER.replace('.75', '.77')), kind)
    tracker = RADCTracker()
    assert tracker.update(a).accepted
    selection = tracker.update(b)
    assert selection.accepted and selection.index == 0
    left, = solve(a)
    right, = solve(b)
    s = gto.intor_cross('int1e_ovlp', a.mol, b.mol)

    def product(x, y, metric):
        if kind == 'ee':
            return np.einsum('sij,ik,jl,skl->', x.dm_0k, metric, metric, y.dm_0k)
        return np.einsum('si,ij,sj->', x.dyson, metric, y.dyson)

    aa = product(left, left, a._scf.get_ovlp())
    bb = product(right, right, b._scf.get_ovlp())
    assert_allclose(selection.weights[0], bb, atol=1.e-12)
    assert_allclose(selection.overlaps[0, 0], product(left, right, s)/np.sqrt(aa*bb), atol=2.e-12)
    if kind == 'cvs':
        assert selection.core_overlap > .999
    with pytest.raises(RuntimeError, match='reject'):
        with tracker.trial(a) as trial:
            assert trial.accepted
            raise RuntimeError('reject geometry')
    assert tracker.update(b).scores[0, 0] == 1.


def test_subspace_tracking_and_phase():
    a = control(reference(CO), 'ea', frozen=(0, 9), nroots=3)
    with pytest.raises(ValueError, match='degenerate'):
        RADCTracker().update(a)
    tracker = RADCTracker((0, 1), subspace=True, threshold=1.)
    tracker.update(a)
    es = a._adc_es
    rot = np.array([[.6, .8], [-.8, .6]])
    es.U[:, :2] = es.U[:, :2] @ rot
    es.P, es.X = es.get_properties(3)
    result = tracker.update(a)
    assert result.accepted and result.indices == (0, 1)
    assert_allclose(result.principal_cosines, 1., atol=2.e-12)
    assert_allclose(result.rotation, rot.T, atol=2.e-12)


def test_water_bend_crossing():
    a, b = (control(bend(angle), 'ip') for angle in (60, 64))
    t = RADCTracker((1, 2))
    assert t.update(a).accepted
    with t.trial(b) as choice:
        assert choice.accepted and choice.indices == (2, 1)
        assert_allclose(choice.scores[[0, 1], [2, 1]], [.999690264, .999509964], atol=1.e-8)
        assert t.indices == (1, 2)
    assert t.indices == (2, 1)
    assert t.update(a).indices == (1, 2)


def test_reject_stale_or_incomplete_inputs(water):
    solver = control(water, 'ip')
    es = solver._adc_es
    with pytest.raises(ValueError, match='component'):
        solve(solver, component='hole')
    with pytest.raises(ValueError, match='component'):
        solve(_solver(water, 'ee'), component='alpha')
    for indices in ((), (-1,), (1, 1), (True,), (4,)):
        with pytest.raises(ValueError):
            solve(solver, indices)
    with pytest.raises(ValueError, match='tolerance'):
        solve(solver, degeneracy_tol=-1.e-5)
    solver.ncvs = 1
    with pytest.raises(ValueError, match='CVS selection'):
        solve(solver)
    solver.ncvs = None
    solver.frozen = (0, 6)
    with pytest.raises(ValueError, match='frozen selection'):
        solve(solver)
    solver.frozen = None
    es.P[0] += .2
    with pytest.raises(ValueError, match='strengths'):
        solve(solver)
    es.P[0] -= .2
    es.approx_trans_moments = True
    with pytest.raises(ValueError, match='approx_trans_moments'):
        solve(solver)
    es.approx_trans_moments = False
    es.U[0, 0] += .02
    with pytest.raises(RuntimeError, match='residual'):
        solve(solver)
    solver.method_type = 'ea'
    with pytest.raises(NotImplementedError):
        solve(solver)
