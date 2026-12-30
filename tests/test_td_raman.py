"""Third derivatives of isolated, stable restricted full TD roots."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.data import nist
from pyscf.dft import libxc

from benchmarks import td_raman_orca as archive
from benchmarks.tda_cpcm import METHODS
from benchmarks.tda_raman import benchmark, orca, primitives
from benchmarks.tda_response import ORIGIN, reference
from benchmarks.triplet_cpcm import solve
from electrolites import _td_resolvent, _tda_field, td_response


def test_signed_field_archive():
    rows = archive.archive()
    assert rows.keys() == dict(archive.inputs()).keys() and len(rows) == 245
    for row in rows.values():
        assert row['overlap'] > .9996 and row['other'] < .025 and row['gap'] > .018
    cases = list(orca(full=True))
    assert [r['case'] for r in cases] == list(archive.ir.CASES)
    for row in cases:
        assert max(row[k] for k in ('translation', 'rotation', 'beta_symmetry')) < 1.e-8
        assert max(row['errors'][4:6]) < .0004
        assert max(row['beta_errors'][4:6]) < .003
        if row['case'].startswith('lih'):
            # Independent mixed coordinate/field derivative of the relaxed dipole.
            assert row['gradient'] < 1.e-8 and abs(row['axial'][3]) < 4.e-6
            target = (798.22715, 977.22039) if row['case'] == 'lih-s1' else (840.33576, 62.25433)
            np.testing.assert_allclose([row['frequency'], row['activity']], target, atol=.0001)
        else:
            assert row['errors'][3] < .01 < row['errors'][2] < .04 < row['errors'][1]


def test_one_pair_energy_derivatives():
    pytest.importorskip('mpmath')
    cases = list(primitives(full=True))
    assert len(cases) == 19
    for row in cases:
        assert max(row[k] for k in ('dipole', 'alpha', 'derivative', 'beta')) < 2.e-8, row
    assert max(abs(r['axial']['beta']) for r in cases) > 90.


@pytest.mark.parametrize('case,point', [
    ('hf-s2-vac', False), ('hf-s1-opt', True), ('hf-t1-eq', False),
    ('lda-s1-vac', False), ('pbe0-s1-opt', False), ('cam-t1-eq', True)])
def test_independent_nuclear_and_electric_stencils(case, point):
    method = case.split('-')[0]
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    row = benchmark(case, fd='axis', point=point, full=True)
    assert row['count'] == 12 and row['minimum_overlap'] > .999
    assert row['field_solves'] == (0 if method == 'hf' else 12)
    assert row['translation'] < 2.e-8
    if case == 'hf-s2-vac':
        assert row['rotation'] < 1.e-9
    assert max(row[k+'_error'] for k in ('gradient', 'dipole_dipole', 'dipole_derivative')) < 1.e-8
    assert row['polar'][-1] < 3.e-6 and row['force'][-1] < 4.e-5
    assert row['moment'][-1] < 1.e-4
    if not case.endswith('vac'):
        assert (row['cpcm']['solute_potential'] == 'point') is point


def test_two_signed_orders_without_reoptimization(monkeypatch):
    build, state = reference('hf-s2-vac')
    td = build(tda=False)
    first = td_response.raman(td, state, laser_nm=785.)
    calls = []
    original = _td_resolvent.Spectrum.solve

    def record(self, rx, ry):
        calls.append((len(rx), float(np.linalg.norm(ry))))
        return original(self, rx, ry)

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected reoptimization')

    monkeypatch.setattr(_td_resolvent.Spectrum, 'solve', record)
    monkeypatch.setattr(_tda_field, '_biased', forbidden)
    monkeypatch.setattr(type(td._scf), 'kernel', forbidden)
    monkeypatch.setattr(td.mol, 'set_geom_', forbidden)
    td.xy[state-1] = tuple(-v for v in td.xy[state-1])
    a = td_response.raman(td, state, hessian=first['hessian'], origin=ORIGIN, laser_nm=785.)
    assert [count for count, norm in calls] == [3, 6] and min(norm for count, norm in calls) > .001
    assert a['method'] == 'analytic' and a['field_solves'] == 0
    assert max(a[k] for k in ('cptd_residual', 'adjoint_residual', 'beta_asymmetry')) < 1.e-9
    for k in ('derivative', 'hyperpolarizability', 'frequency', 'activity', 'stokes'):
        np.testing.assert_allclose(a[k], first[k], atol=1.e-9, rtol=1.e-10)
    beta = td_response.hyperpolarizability(td, state)
    np.testing.assert_allclose(a['hyperpolarizability'], beta, atol=1.e-9)
    np.testing.assert_allclose(beta, beta.transpose(1, 2, 0), atol=1.e-10)
    np.testing.assert_allclose(beta, beta.transpose(2, 1, 0), atol=1.e-10)


def test_negative_partner_and_isotope_on_charged_state():
    mol = gto.M(atom='He 0 0 0; H .1 -.2 1.', basis='sto-3g', charge=1, verbose=0)
    td = solve(mol, singlet=True, tda=False, eps=None)
    u = mol.atom_coords()[1]
    u /= np.linalg.norm(u)
    h = np.einsum('ij,k,l->ijkl', [[1., -1.], [-1., 1.]], u, u)
    a = td_response.raman(td, hessian=h, mass=[4., 1.])
    b = td_response.raman(td, hessian=h, mass=[4., 2.], origin=ORIGIN)
    np.testing.assert_allclose(a['separation'], 2*td.e[0], atol=1.e-10)
    np.testing.assert_allclose(a['dipole_derivative'].sum(axis=0), np.eye(3), atol=1.e-10)
    np.testing.assert_allclose(a['derivative'].sum(axis=0), 0., atol=1.e-10)
    np.testing.assert_allclose(a['derivative'], b['derivative'], atol=1.e-10)
    np.testing.assert_allclose(a['dipole']-ORIGIN, b['dipole'], atol=1.e-10)
    for mass, row in [(1., a), (2., b)]:
        da = np.einsum('i,j,k,ijk', u, u, u, row['derivative'][1])
        squared = da**2*(1./4+1./mass)*nist.BOHR**4
        np.testing.assert_allclose(row['activity'], [12*squared], rtol=1.e-9)
        np.testing.assert_allclose(row['depolarization'], [1./3], atol=1.e-9)


@pytest.mark.parametrize('case,point', [('hf-s2-vac', False), ('hf-t1-opt', False), ('hf-s1-eq', True)])
def test_biased_signed_root_and_original_state(case, point):
    build, state = reference(case, point=point)
    td = build(tda=False)
    mf = td._scf
    original = [x.copy() for x in (mf.mo_coeff, mf.mo_energy, td.e, *td.xy[state-1])]
    values = mf.e_tot, mf.chkfile, mf.scf_summary.copy()
    if not case.endswith('vac'):
        q = mf.with_solvent._intermediates['q'].copy()
    a = td_response.raman_derivative(td, state)
    b = td_response.raman_derivative(td, state, step=.0004, origin=ORIGIN)
    assert b['field_solves'] == 12 and b['minimum_overlap'] > .999 and b['field_separation'] > .001
    assert b['scf_residual'] < 2.1e-12 and b['field_cptd_residual'] < 1.e-8
    assert 0. < b['derivative_correction'] < .1 and 0. < b['beta_correction'] < .2
    beta = td_response.hyperpolarizability(td, state, step=.0004, origin=ORIGIN)
    np.testing.assert_allclose(beta, b['hyperpolarizability'], atol=2.e-8)
    for key in ('derivative', 'hyperpolarizability'):
        np.testing.assert_allclose(a[key], b[key], atol=3.e-6, rtol=0.)
    for old, new in zip(original, (mf.mo_coeff, mf.mo_energy, td.e, *td.xy[state-1])):
        np.testing.assert_array_equal(old, new)
    assert (mf.e_tot, mf.chkfile, mf.scf_summary) == values and 'get_hcore' not in vars(mf)
    if not case.endswith('vac'):
        np.testing.assert_array_equal(mf.with_solvent._intermediates['q'], q)


def test_refinement_and_guardrails(monkeypatch):
    build, state = reference('hf-s2-vac')
    td = build(tda=False)
    with pytest.raises(NotImplementedError, match='full TD'):
        td_response.raman_derivative(build(), state)
    exact = td_response.raman(td, state)
    angle = 2.e-7
    trial = tuple(np.cos(angle)*x+np.sin(angle)*y for x, y in zip(td.xy[state-1], td.xy[0]))
    td.xy[state-1] = tuple(v.copy() for v in trial)
    result = td_response.raman(td, state, root_tol=1.e-6)
    assert result['root_number'] == state
    assert 1.e-9 < result['input_root_residual'] < 1.e-6 and result['root_residual'] < 1.e-12
    for key in ('derivative', 'hyperpolarizability', 'hessian', 'activity'):
        np.testing.assert_allclose(result[key], exact[key], atol=1.e-10, rtol=1.e-11)
    for x, y in zip(td.xy[state-1], trial):
        np.testing.assert_array_equal(x, y)
    with pytest.raises(RuntimeError, match='residual'):
        td_response.raman_derivative(td, state, root_tol=1.e-10)
    with pytest.raises(ValueError, match='isolated'):
        td_response.hyperpolarizability(td, state, min_gap=1.)
    with pytest.raises(MemoryError, match='max_memory'):
        td_response.hyperpolarizability(td, state, max_memory=.001)
    with pytest.raises(ValueError, match='step'):
        td_response.raman_derivative(td, state, step=0.)
    # A large norm can hide a state change in the indefinite metric.
    # Feed a strong *negative* image with an otherwise perfect positive match.
    td = build(tda=False)
    monkeypatch.setattr(_tda_field, '_singles', lambda *args:
                        lambda z: 2*(z+z[::-1]))
    with pytest.raises(ValueError, match='overlap'):
        td_response.hyperpolarizability(td, state, step=.0001)


def test_fixed_rank(monkeypatch):
    build, state = reference('hf-s1-vac')
    td = build(tda=False)
    biased = _tda_field._biased

    def shifted(*args):
        other, rank, overlap, residual = biased(*args)
        return other, rank+1, overlap, residual

    monkeypatch.setattr(_tda_field, '_biased', shifted)
    with pytest.raises(ValueError, match='crossing'):
        td_response.hyperpolarizability(td, state, step=.0004)
