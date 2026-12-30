"""Spin-adapted neutral core holes and mixed E1 operators on RHF."""
from copy import copy

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from pyscf import scf

pytest.importorskip('pyscf.adc.uadc_ee')

from benchmarks.adc_df import RI  # noqa: E402
from benchmarks.adc_ops import solver  # noqa: E402
from benchmarks.radc_triplet import reference, result  # noqa: E402
from benchmarks.radc_triplet_cvs import exact, forbidden, mixed  # noqa: E402
from benchmarks.uadc_xas import errors  # noqa: E402
from electrolites import _uadc_ee, adc_ops, adc_rixs, radc_triplet, uadc_grad, uadc_population  # noqa: E402


@pytest.fixture(scope='module')
def water():
    return reference()


@pytest.mark.parametrize('no,nv,core', [(1, 1, (0,)), (3, 1, (1,)), (4, 3, (1, 3)), (6, 5, (4,))])
@pytest.mark.parametrize('both', [False, True])
def test_odd_coordinates(no, nv, core, both):
    mask = np.isin(np.arange(no), core)
    full = radc_triplet._Space(no, nv)
    q = radc_triplet._Space(no, nv, holes=mask, include_double_core=both)
    selected = np.concatenate(_uadc_ee.projector((no, no), (nv, nv), (mask, mask), both))
    keep = np.isin(full.plus, selected)
    assert_array_equal(keep, np.isin(full.minus, selected))
    assert_array_equal(q.plus, full.plus[keep])
    assert_array_equal(q.minus, full.minus[keep])
    x = np.random.default_rng(165).normal(size=q.size)
    assert_allclose(q.reduce(q.expand(x)), x, atol=1.e-14)


@pytest.mark.parametrize('frozen,core,fit,correlate,both', [
    ((), (0,), False, False, False), ((1, 3), (0,), False, True, False),
    ((0, 6), (1,), True, False, True), ((0,), (1, 3), True, True, True)])
def test_all_roots(water, frozen, core, fit, correlate, both):
    settings = dict(frozen=frozen, correlate_core=correlate, include_double_core=both)
    expected = exact(water, core, fit=fit, **settings)
    n = len(expected.energy)
    b = radc_triplet.solve(water, n, core_orbitals=core, auxbasis=RI if fit else None, **settings)
    assert b.core_orbitals == (core, core)
    assert b.triplet_dimension == n and np.isposinf(b.next_energy)
    assert b.spin_channels == ('triplet',)*n and b.conv.all()
    assert max(b.residual) < 1.e-10
    wa, wb = b.single_weights()
    assert wa.shape == (len(core), n)
    assert_allclose(wa, wb, atol=1.e-13)
    # Complete triplet spectrum exhausts one odd single per (hole, particle).
    assert_allclose((wa+wb).sum(axis=1), b._nvir[0], atol=1.e-12)
    assert_allclose(b.X[0], -b.X[1], atol=1.e-12)
    assert_allclose(b.P, 0., atol=1.e-23)
    delta = errors(expected, result(b))
    assert max(delta.values()) < 1.e-8, delta
    grad = uadc_grad.kernel(b, index=0)
    assert_allclose(grad.gradient.sum(0), 0., atol=5.e-9)
    assert_allclose(grad.spin_dm1, 0., atol=1.e-9)
    p = uadc_population.solve(b, relaxed=True)[0]
    assert_allclose(grad.dm1, p.excited, atol=1.e-9)


@pytest.mark.parametrize('disk,fit', [(False, False), (True, False), (False, True)])
def test_unchanged_secular_eris(water, monkeypatch, disk, fit):
    mf = copy(water)
    if disk:
        mf._eri = None
        mf.max_memory = 1
    original = _uadc_ee.masked_amplitudes
    checked = []

    def record(dev, eris, *args):
        before = {k: getattr(eris, k)[:].copy() for k in ('ovvo', 'ovVO', 'OVVO')}
        amplitudes = original(dev, eris, *args)
        for k, block in before.items():
            assert np.max(abs(block[0])) > 1.e-6
            assert_array_equal(getattr(eris, k)[:], block)
        checked.append(True)
        return amplitudes

    monkeypatch.setattr(_uadc_ee, 'masked_amplitudes', record)
    b = radc_triplet.solve(mf, 3, ncvs=1, auxbasis=RI if fit else None)
    assert checked
    assert_allclose(b.E, exact(water, fit=fit).energy[:3], atol=1.e-10, rtol=0.)


def test_all_holes_and_no_valence(water):
    a = radc_triplet.solve(water, 4)
    b = radc_triplet.solve(water, 4, ncvs=5, correlate_core=True, include_double_core=True)
    assert a.triplet_dimension == b.triplet_dimension
    assert_allclose(a.E, b.E, atol=1.e-12, rtol=0.)
    assert_allclose(a.e_corr, b.e_corr, atol=1.e-12)
    h = radc_triplet.solve(reference('hydrogen'), ncvs=1)
    assert h.triplet_dimension == 1 and np.isposinf(h.next_energy)
    assert_allclose(h.e_corr, 0., atol=1.e-15)
    assert_allclose(h.P, 0., atol=1.e-22)


def test_optical_spin_and_reverse(water):
    a = radc_triplet.solve(water, 3, frozen=(0, 2))
    b = adc_ops.core_states(a, (0,), nroots=3)
    assert b.core_orbitals == ((0,), (0,))
    assert_allclose(adc_ops.core_states(a, b.core_orbitals).E, b.E, atol=1.e-13)
    assert_allclose(adc_ops.analyze(b)['f_length'], 0., atol=1.e-22)
    assert_allclose(adc_rixs.analyze(a, b)['absorption'], 0., atol=1.e-12)
    x = adc_ops.core_valence(a, b, 'all', return_density=True)
    y = adc_ops.core_valence(a, b, 'all', direction='emission', return_density=True)
    for data in (x, y, adc_ops.analyze(b), adc_ops.transient(b)):
        assert (data['reference'], data['multiplicity'], data['ms']) == ('RHF', 3, 0)
    assert np.max(x['f_length']) > 1.e-5
    assert_allclose(*x['spin_transition_density'], atol=1.e-13)
    assert_allclose(x['transition_density'], y['transition_density'].swapaxes(-1, -2), atol=1.e-13)
    assert_allclose(x['dipole'], y['dipole'], atol=1.e-13)
    assert_allclose(x['velocity'], -y['velocity'], atol=1.e-13)
    assert_allclose(x['f_length'], y['f_length'], atol=1.e-13)
    assert_allclose(x['f_velocity'], y['f_velocity'], atol=1.e-13)
    for triplet_core in (False, True):
        spin = forbidden(water, triplet_core)
        assert np.max(abs(spin)) > 1.e-3
        assert_allclose(spin.sum(axis=0), 0., atol=1.e-12)


def test_nonprefix_operator(water):
    b, x, delta = mixed(water, (1,), frozen=(0, 6), fit=True, both=True)
    assert max(delta.values()) < 1.e-8, delta
    assert b.core_orbitals == ((1,), (1,))
    assert len(x['energy']) == 9


def test_invalid_matching(water):
    triplet = radc_triplet.solve(water, 3, frozen=(0,))
    singlet = solver(water, 3, frozen=(0,))
    for valence, other in [(triplet, singlet), (singlet, triplet)]:
        with pytest.raises(ValueError, match='triplet solves for both'):
            adc_ops.core_valence(valence, adc_ops.core_states(other, (0,)))
    with pytest.raises(ValueError, match='identical'):
        adc_ops.core_states(radc_triplet.solve(water, 3, frozen=(0, 1)), ((0,), (1,)))
    with pytest.raises(ValueError, match='freeze'):
        adc_ops.core_states(triplet, (2,))
    with pytest.raises(ValueError, match='correlate_core'):
        adc_ops.core_valence(triplet, radc_triplet.solve(water, 3, ncvs=1, correlate_core=True))


def test_even_spin_contamination(water):
    b = radc_triplet.solve(water, 3, ncvs=1)
    q = radc_triplet._space_for(b, np)
    b._adc_es.U[q.minus, 0] *= -1.
    for fn in (uadc_grad.kernel, uadc_population.solve, adc_ops.analyze):
        with pytest.raises(ValueError, match='outside the selected triplet space'):
            fn(b)


@pytest.mark.parametrize('options', [
    dict(ncvs=0), dict(ncvs=True), dict(ncvs=6), dict(ncvs=1, core_orbitals=(0,)),
    dict(core_orbitals=()), dict(core_orbitals=1), dict(core_orbitals=(1, 1)),
    dict(core_orbitals=(True,)), dict(core_orbitals=(5,)), dict(ncvs=1, frozen=1),
    dict(correlate_core=True), dict(include_double_core=True), dict(include_double_core=1),
    dict(ncvs=1, correlate_core='False'), dict(ncvs=1, nroots=23)])
def test_invalid_selection(water, options):
    with pytest.raises((TypeError, ValueError)):
        radc_triplet.solve(water, **options)


def test_guard_and_rotated_groups():
    mf = reference('lih')
    val = radc_triplet.solve(mf, 3, frozen=1)
    with pytest.warns(RuntimeWarning, match='degenerate'):
        core = adc_ops.core_states(val, (0,), nroots=2)
    assert core.truncated_multiplet
    for fn in (lambda: adc_ops.analyze(core), lambda: uadc_population.solve(core, [1]),
               lambda: uadc_grad.kernel(core, index=1),
               lambda: adc_ops.core_valence(val, core, 'all', group_degenerate=True)):
        with pytest.raises(ValueError, match='complete|increase nroots'):
            fn()
    assert len(adc_ops.analyze(core, [0])['energy']) == 1
    edge = core.next_energy
    core.kernel(3)
    assert not core.truncated_multiplet
    assert_allclose(core.E[2], edge, atol=1.e-12, rtol=0.)
    with pytest.raises(ValueError, match='degenerate'):
        adc_ops.core_valence(val, core, 'all', core_indices=(0, 1), group_degenerate=True)

    def compare():
        g = uadc_grad.kernel(core, 1, group_degenerate=True)
        p = uadc_population.solve(core, [1, 2], group_degenerate=True)[0]
        x = adc_ops.core_valence(val, core, 'all', group_degenerate=True)
        assert ((1, 2), (1, 2)) in zip(x['initial_groups'], x['final_groups'])
        return g.gradient, g.dm1, p.difference, x['f_length_tensor'], x['f_velocity_tensor']

    expected = compare()
    for a, phi in ((val, .4), (core, -.6)):
        r, t = np.cos(phi), np.sin(phi)
        es = a._adc_es
        es.U[:, 1:3] = es.U[:, 1:3] @ [[r, t], [-t, r]]
        a.P, a.X = es.P, es.X = es.get_properties(3)
    for x, y in zip(expected, compare()):
        assert_allclose(x, y, rtol=0., atol=1.e-10)


def test_custom_cluster_tolerance(water):
    b = radc_triplet.solve(water, 1, ncvs=1)
    tol = 1.001*(b.next_energy-b.E[0])
    with pytest.raises(ValueError, match='increase nroots'):
        adc_ops.analyze(b, degeneracy_tol=tol)


@pytest.mark.parametrize('core,frozen,fit,correlate', [
    ((0,), (1, 3), False, False), ((1,), (0, 6), True, True)])
def test_reoptimized_determinant_derivatives(water, core, frozen, fit, correlate):
    # Reoptimize every displaced RHF point and reconstruct the MP2
    # energy and all CVS roots in an explicit S²=2 determinant space.
    opts = dict(frozen=frozen, correlate_core=correlate, include_double_core=True)
    b = radc_triplet.solve(water, 2, core_orbitals=core, auxbasis=RI if fit else None, **opts)
    g = uadc_grad.kernel(b)
    mol = water.mol
    op = np.random.default_rng(8752).normal(size=(mol.nao, mol.nao))
    op = (op + op.T)/np.linalg.norm(op)
    d = np.zeros((mol.natm, 3))
    d[1, 1] = 1.

    def energy(displacement, field):
        other = mol.set_geom_(mol.atom_coords()+displacement*d, unit='Bohr', inplace=False)
        mf = scf.RHF(other)
        h = mf.get_hcore()+field*op
        mf.get_hcore = lambda *args, **kw: h
        mf.run(conv_tol=1.e-13, conv_tol_grad=5.e-10, max_cycle=200)
        assert mf.converged
        det = exact(mf, core, fit=fit, **opts)
        return mf.e_tot+det.mp2+det.energy[0]

    def deriv(fn):
        f1, f2 = [(fn(h)-fn(-h))/(2*h) for h in (.0004, .0002)]
        return (4*f2-f1)/3

    assert_allclose(g.energy, energy(0., 0.), atol=2.e-10, rtol=0.)
    assert_allclose(g.gradient[1, 1], deriv(lambda h: energy(h, 0.)), atol=2.e-7, rtol=0.)
    assert_allclose((op*g.dm1.sum(axis=0)).sum(), deriv(lambda h: energy(0., h)),
                    atol=2.e-7, rtol=0.)
