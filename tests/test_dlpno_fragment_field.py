"""Whole and selected one-electron derivatives of converged fragment energies."""
from itertools import combinations_with_replacement

import numpy as np
import pytest
from pyscf.data.nist import AU2DEBYE

from benchmarks import dlpno_fragment_field as fields
from benchmarks.dlpno_fragment_field_dfmp2 import check as native_check
from electrolites import dlpno_field


def _device():
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    pytest.importorskip('gpu4pyscf')


def _project(response, mol, mode):
    op, _, axis = fields.perturbation(mol, mode)
    if axis is not None:
        return response.dipole() @ axis
    return response.contract(op, spin=mode == 'spin')


def _field_check(parent, opts, targets, responses, mode, settings, *, full=False, tol=2.e-8):
    mol = fields.solver(parent).mol
    exact = np.array([_project(r, mol, mode) for r in responses])
    if full:
        exact = np.append(exact, exact[0])
    rows = list(fields.derivatives(parent, opts, mode, (2.e-4, 1.e-4), targets,
                                   full=full, **settings))
    extrapolated = (4*rows[1][1]-rows[0][1])/3
    np.testing.assert_allclose(extrapolated, exact, atol=tol, rtol=0.)


@pytest.mark.parametrize('kind,level', [('rhf', 'mp2'), ('rhf', 'ccsd'),
                                         ('rohf', 'mp2'), ('qro', 'ccsd')])
def test_relaxed_and_selected_ao_derivatives(kind, level):
    m, opts = fields.problem('mixed', kind, level)
    settings = dict(kind=kind, level=level)
    parent = fields.solve(m, opts, **settings)
    targets = [('total', None), ('reference', None), ('correlation', None),
               ('pairs', (1, 0)), ('dipole', None), ('pno_trunc', None)]
    targets += [('weak', None)] if level == 'ccsd' else [('lmp2_iter', None)]
    terms = {k: v.copy() for k, v in parent.fragment_plan.pair_terms.items()}
    responses = [dlpno_field.kernel(parent, term=t, pair=p) for t, p in targets]
    total, ref, corr = responses[:3]
    np.testing.assert_allclose([r.energy for r in responses], fields.energies(parent, targets),
                               atol=1.e-10, rtol=0.)
    dense = dlpno_field.kernel(parent, integral_backend='dense')
    np.testing.assert_allclose(dense.dm, total.dm, atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(ref.dm+corr.dm, total.dm, atol=1.e-9, rtol=0.)
    assert responses[3].pair == (0, 1)
    s = m.intor('int1e_ovlp')
    assert abs(total.contract(s)-m.nelectron) < 1.e-9
    for r in responses:
        assert abs(r.contract(s)-(m.nelectron if r is total or r is ref else 0.)) < 1.e-8
        np.testing.assert_array_equal(r.dm, r.dm.T)
        np.testing.assert_allclose(r.dipole([.4, -.1, .2]), r.dipole(), atol=1.e-10, rtol=0.)
    if m.spin:
        np.testing.assert_allclose(total.spin_dm.sum(axis=0), total.dm, atol=1.e-12)
        np.testing.assert_allclose(total.spin_dm, ref.spin_dm+corr.spin_dm, atol=1.e-9, rtol=0.)
        vs = np.array([[s, np.zeros_like(s)], [np.zeros_like(s), s]])
        np.testing.assert_allclose(total.contract(vs, spin=True), m.nelec, atol=1.e-9, rtol=0.)
        _field_check(parent, opts, targets, responses, 'spin', settings)
    else:
        assert total.spin_dm is None
        np.testing.assert_allclose(ref.dm, parent.mf.make_rdm1(), atol=1.e-12)
    for mode in ('electric', 'ao'):
        _field_check(parent, opts, targets, responses, mode, settings)
    for k, value in terms.items():
        np.testing.assert_array_equal(parent.fragment_plan.pair_terms[k], value)


def test_reference_charge_origin_and_empty_entries():
    m, opts = fields.problem('all-hf', 'rhf', 'mp2')
    parent = fields.solve(m, opts, kind='rhf', level='mp2')
    total = dlpno_field.kernel(parent)
    ref = dlpno_field.kernel(parent, term='reference')
    assert len(parent.pl) == 0
    np.testing.assert_allclose(total.dm, ref.dm, atol=1.e-13, rtol=0.)
    shift = np.array([.3, -.17, .1])
    np.testing.assert_allclose(total.dipole(shift), total.dipole()-m.charge*shift, atol=1.e-12)
    np.testing.assert_allclose(total.dipole(unit='Debye'), total.dipole()*AU2DEBYE, atol=1.e-12)
    for pair in combinations_with_replacement(range(2), 2):
        part = dlpno_field.kernel(parent, pair=pair)
        assert part.energy == 0.
        np.testing.assert_array_equal(part.dm, np.zeros_like(ref.dm))
        np.testing.assert_array_equal(part.dipole(shift), np.zeros(3))


def test_response_validation_and_selection_checks():
    m, opts = fields.problem('charged', 'rhf', 'mp2')
    s = fields.solve(m, opts, kind='rhf', level='mp2')
    for kwargs in (dict(pair=(0, 1), term='total'), dict(pair=(1, False)),
                   dict(pair=(0, 2)), dict(term='singles'), dict(term='weak'),
                   dict(integral_backend='dense', ri_backend='gpu'),
                   dict(backend='auto'), dict(energy_tolerance=np.nan)):
        with pytest.raises(ValueError):
            dlpno_field.kernel(s, **kwargs)
    r = dlpno_field.kernel(s)
    for bad in (np.ones(3), np.eye(m.nao)*np.nan, 1j*np.eye(m.nao),
                np.triu(np.ones_like(r.dm))):
        with pytest.raises(ValueError):
            r.contract(bad)
    with pytest.raises(NotImplementedError):
        r.contract([r.dm, r.dm], spin=True)
    with pytest.raises(ValueError):
        r.dipole([1., 2.])
    with pytest.raises(ValueError):
        r.dipole(unit='angstrom')
    s.mf.converged = False
    with pytest.raises(RuntimeError, match='converged RHF'):
        dlpno_field.kernel(s)
    s.mf.converged = True
    s.e['tot'] += .1
    with pytest.raises(RuntimeError, match='total energy'):
        dlpno_field.kernel(s)
    s.e['tot'] -= .1
    t = s.fragment_plan.pair_terms['lmp2_iter']
    t[0, 0] += 1.e-5
    t[1, 1] -= 1.e-5
    with pytest.raises(RuntimeError, match='fragment energies'):
        dlpno_field.kernel(s, pair=(0, 1))
    mu = r.dipole()
    m.set_geom_(m.atom_coords()*1.05, unit='Bohr')
    np.testing.assert_array_equal(r.dipole(), mu)


@pytest.mark.parametrize('level', ['mp2', 'ccsd'])
def test_gross_unordered_fields(level):
    m, opts = fields.problem('mixed', 'rhf', level)
    opts['cc_convention' if level == 'ccsd' else 'mp2_convention'] = 'gross_unordered'
    settings = dict(kind='rhf', level=level)
    s = fields.solve(m, opts, **settings)
    targets = [('total', None), ('pairs', (0, 1))]
    r = [dlpno_field.kernel(s, term=t, pair=p) for t, p in targets]
    _field_check(s, opts, targets, r, 'ao', settings)
    if level == 'ccsd':
        s.triples = 't0'
        with pytest.raises(NotImplementedError, match='triples'):
            dlpno_field.kernel(s)


@pytest.mark.parametrize('case', ['full', 'charged'])
def test_expanded_rhf_mp2_against_native_cphf_source(case):
    row = native_check(case)
    assert abs(row['energy_error']) < 1.e-10
    assert row['direct_residual'] < 1.e-12
    assert row['tighter_residual'] < 1.e-10
    assert row['direct_dm_error'] < 1.e-10


@pytest.mark.parametrize('kind,level', [('rhf', 'ccsd'), ('rohf', 'mp2')])
def test_expanded_canonical_energy_and_first_derivative(kind, level):
    m, opts = fields.problem('full', kind, level)
    settings = dict(kind=kind, level=level)
    s = fields.solve(m, opts, **settings)
    d = dlpno_field.kernel(s)
    assert abs(d.energy-fields.canonical(s, level, opts['auxbasis'])) < 1.e-9
    _field_check(s, opts, [('total', None)], [d], 'electric', settings, full=True)


def test_device_reference_qro():
    _device()
    import cupy as cp
    m, opts = fields.problem('mixed', 'qro', 'ccsd')
    opts['qro_fock'] = 'average'
    parent = fields.high_spin.solve(m, opts, kind='qro', driver='gpu-scf', ccsd=True)
    assert isinstance(parent.mf.mo_coeff, cp.ndarray)
    gpu = dlpno_field.kernel(parent, backend='cupy', ri_backend='gpu')
    cpu = fields.high_spin.from_scf(parent.mf.to_cpu(), opts, kind='qro',
                                   previous=parent, ccsd=True)
    expected = dlpno_field.kernel(cpu)
    np.testing.assert_allclose(gpu.spin_dm, expected.spin_dm, atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('kind,level', [('rhf', 'ccsd'), ('qro', 'mp2'), ('rohf', 'ccsd')])
def test_device_replay_and_global_mp2_singles(kind, level):
    _device()
    m, opts = fields.problem('mixed', kind, level)
    settings = dict(kind=kind, level=level, driver='gpu', singles=level == 'mp2')
    parent = fields.solve(m, opts, **settings)
    device = dict(backend='cupy', ri_backend='gpu')
    total = dlpno_field.kernel(parent, **device)
    host = dlpno_field.kernel(parent, integral_backend='dense')
    dense = dlpno_field.kernel(parent, backend='cupy', integral_backend='dense')
    np.testing.assert_allclose(total.dm, host.dm, atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(dense.dm, host.dm, atol=1.e-9, rtol=0.)
    assert abs(total.energy-parent.e['tot']) < 1.e-9
    if m.spin:
        np.testing.assert_allclose(total.spin_dm, host.spin_dm, atol=1.e-9, rtol=0.)
    if level == 'mp2':
        singles = dlpno_field.kernel(parent, term='singles', **device)
        pairs = dlpno_field.kernel(parent, term='pairs', **device)
        corr = dlpno_field.kernel(parent, term='correlation', **device)
        assert abs(singles.energy) > 1.e-8
        assert np.max(abs(singles.dm)) > 1.e-7
        np.testing.assert_allclose(pairs.spin_dm+singles.spin_dm, corr.spin_dm,
                                   atol=1.e-9, rtol=0.)
        with pytest.raises(ValueError, match='whole-system'):
            dlpno_field.kernel(parent, term='singles', pair=(0, 1))
        targets = [('total', None), ('singles', None)]
        _field_check(parent, opts, targets, [total, singles], 'spin', settings, tol=1.e-7)
    else:
        x = dlpno_field.kernel(parent, pair=(1, 2), term='weak', **device)
        y = dlpno_field.kernel(parent, pair=(2, 1), term='weak')
        np.testing.assert_allclose(x.dm, y.dm, atol=1.e-9, rtol=0.)
        parent.e['tot'] += .1
        with pytest.raises(RuntimeError, match='total energy'):
            dlpno_field.kernel(parent, **device)
