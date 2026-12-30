"""Independent static third derivatives and excited-state Raman activities."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.data import nist
from pyscf.dft import libxc

from benchmarks import cis_raman_orca as archive
from benchmarks.tda_cpcm import METHODS
from benchmarks.tda_raman import benchmark, orca, primitives
from benchmarks.tda_response import ORIGIN, reference
from benchmarks.triplet_cpcm import solve
from electrolites import multipole, tda_hessian, tda_response


def test_orca_probes():
    rows = archive.archive()
    assert rows.keys() == dict(archive.inputs()).keys() and len(rows) == 113
    for item in archive.report(rows):
        assert item['overlap'] > .9996 and item['gap'] > .018
        assert item['translation'] < 1.e-4 and item['change'] < 4.e-4
    cases = list(orca())
    assert [r['case'] for r in cases] == list(archive.CASES)
    for row in cases:
        assert row['translation'] < 1.e-9 and row['rotation'] < 1.e-8
        assert row['beta_symmetry'] < 1.e-8
        assert row['beta_errors'][-1] < .03
        if row['case'] in archive.LIH:
            assert row['gradient'] < 2.e-8 and row['errors'][-1] < .0002
            assert abs(row['axial'][-1]) < .00002
            target = (840.593, 1594.451) if row['case'] == 'lih-s1' else (838.865, 67.699)
            np.testing.assert_allclose([row['frequency'], row['activity']], target, atol=.001)
        else:
            assert row['errors'][-1] < .012 < row['errors'][2] < .06 < row['errors'][1]


def test_reoptimized_two_primitive_energy():
    pytest.importorskip('mpmath')
    cases = list(primitives())
    assert len(cases) == 22
    for row in cases:
        assert max(row[k] for k in ('dipole', 'alpha', 'derivative')) < 2.e-9, row
        assert row['beta'] < 1.e-8, row
        if row['spin'] == 'triplet':
            assert abs(row['axial']['beta']) < 1.e-30
    assert max(abs(r['axial']['beta']) for r in cases) > 120.


@pytest.mark.parametrize('case,point', [
    ('hf-s2-vac', False), ('hf-t1-eq', False), ('hf-s1-opt', True),
    ('lda-s1-vac', False), ('pbe0-s1-opt', False), ('cam-t1-eq', True)])
def test_nuclear_and_electric_differences(case, point):
    method = case.split('-')[0]
    if method not in ('hf', 'lda') and not libxc.test_deriv_order(METHODS[method], 4):
        pytest.skip('requires fourth XC derivatives')
    row = benchmark(case, fd='axis', point=point)
    assert row['count'] == 12 and row['minimum_overlap'] > .999
    assert row['field_solves'] == (0 if method == 'hf' else 12)
    assert row['translation'] < 2.e-8
    if case == 'hf-s2-vac':
        assert row['rotation'] < 1.e-9
    assert max(row[k+'_error'] for k in ('dipole_derivative', 'dipole_dipole', 'gradient')) < 1.e-8
    assert row['polar'][-1] < 1.e-6 and row['force'][-1] < 2.e-5
    assert row['moment'][-1] < 1.e-4
    if not case.endswith('vac'):
        assert (row['cpcm']['solute_potential'] == 'point') is point


def test_no_displacements_or_field_bias(monkeypatch):
    build, state = reference('hf-s1-vac')
    td = build()
    mf, mol = td._scf, td.mol
    h = tda_hessian.kernel(td, state)

    def forbidden(*args, **kwargs):
        pytest.fail('unexpected reoptimization')

    monkeypatch.setattr(type(mf), 'kernel', forbidden)
    monkeypatch.setattr(type(td), 'kernel', forbidden)
    monkeypatch.setattr(mol, 'set_geom_', forbidden)
    a = tda_response.raman(td, state, hessian=h, laser_nm=785.)
    b = tda_response.hyperpolarizability(td, state, origin=ORIGIN)
    assert a['method'] == 'analytic' and a['field_solves'] == 0
    assert a['cptda_residual'] < 1.e-9 and a['adjoint_residual'] < 1.e-9
    assert a['beta_asymmetry'] < 1.e-9
    np.testing.assert_allclose(a['hyperpolarizability'], b, atol=1.e-8)
    np.testing.assert_allclose(b, b.transpose(1, 2, 0), atol=1.e-10)
    np.testing.assert_allclose(b, b.transpose(2, 1, 0), atol=1.e-10)
    np.testing.assert_allclose(a['stokes'][a['frequency'] <= 0], 0.)
    assert a['derivative'].shape == (3, 3, 3, 3)


def test_charged_state_origin_projection_and_isotope():
    mol = gto.M(atom='He 0 0 0; H .1 -.2 1.', basis='sto-3g', charge=1, verbose=0)
    td = solve(mol, singlet=True, tda=True, eps=None)
    hz = np.zeros((2, 2, 3, 3))
    u = mol.atom_coords()[1]
    u /= np.linalg.norm(u)
    hz[0, 0] = hz[1, 1] = np.outer(u, u)
    hz[1, 0] = hz[0, 1] = -hz[0, 0]
    first = None
    for origin, mass in ((None, (4., 1.)), (ORIGIN, (4., 2.))):
        r = tda_response.raman(td, hessian=hz, origin=origin, mass=mass, laser_nm=532.)
        assert np.isinf(r['separation']) and r['stokes'][0] > 0.
        np.testing.assert_allclose(r['dipole_derivative'].sum(axis=0), np.eye(3), atol=1.e-10)
        np.testing.assert_allclose(r['derivative'].sum(axis=0), 0., atol=1.e-10)
        # All polarizability is axial. The orthogonal components of d alpha
        # arise from rotating the bond and vanish in the stretching mode.
        da = np.einsum('i,j,k,ijk', u, u, u, r['derivative'][1])
        squared = da**2*sum(1./x for x in mass)*nist.BOHR**4
        np.testing.assert_allclose(r['activity'], [12*squared], rtol=1.e-10)
        np.testing.assert_allclose(r['depolarization'], [1./3], atol=1.e-10)
        if first is not None:
            np.testing.assert_allclose(r['dipole'], first['dipole']-ORIGIN, atol=1.e-10)
            for key in ('derivative', 'hyperpolarizability'):
                np.testing.assert_allclose(r[key], first[key], atol=1.e-10)
        first = r
    td = solve(mol, singlet=False, tda=True, eps=None)
    np.testing.assert_allclose(tda_response.hyperpolarizability(td), 0., atol=1.e-10)


@pytest.mark.parametrize('case,point', [('hf-s2-vac', False), ('hf-t1-opt', False), ('hf-s1-eq', True)])
def test_biased_mixed_derivatives_and_private_state(case, point):
    build, state = reference(case, point=point)
    td = build()
    mf = td._scf
    a = tda_response.raman_derivative(td, state)
    original = [x.copy() for x in (mf.mo_coeff, mf.mo_energy, td.e, td.xy[state-1][0])]
    values = mf.e_tot, mf.chkfile, mf.scf_summary.copy()
    if 'cpcm' in a:
        q = mf.with_solvent._intermediates['q'].copy()
    b = tda_response.raman_derivative(td, state, step=.0004, origin=ORIGIN)
    beta = tda_response.hyperpolarizability(td, state, step=.0004, origin=ORIGIN)
    assert b['field_solves'] == 12 and b['minimum_overlap'] > .999
    assert b['scf_residual'] < 2.1e-12 and b['method'] == 'finite_field'
    assert 0. < b['derivative_correction'] < .1 and 0. < b['beta_correction'] < .2
    np.testing.assert_allclose(beta, b['hyperpolarizability'], atol=2.e-8)
    for key in ('derivative', 'hyperpolarizability'):
        np.testing.assert_allclose(a[key], b[key], atol=3.e-6, rtol=0.)
    for old, new in zip(original, (mf.mo_coeff, mf.mo_energy, td.e, td.xy[state-1][0])):
        np.testing.assert_array_equal(old, new)
    assert (mf.e_tot, mf.chkfile, mf.scf_summary) == values and 'get_hcore' not in vars(mf)
    if 'cpcm' in a:
        np.testing.assert_array_equal(mf.with_solvent._intermediates['q'], q)
        np.testing.assert_allclose(tda_response.polarizability(td, state), b['dipole_dipole'], atol=1.e-9)


def test_validation(monkeypatch):
    build, state = reference('hf-s1-vac')
    td = build()
    for key in ('step', 'min_gap', 'root_tol', 'block_size', 'max_memory'):
        for value in (False, 0., -2., np.nan, np.inf):
            with pytest.raises(ValueError):
                tda_response.raman_derivative(td, state, **{key: value})
    for f in (tda_response.hyperpolarizability, tda_response.raman_derivative):
        with pytest.raises(ValueError, match='isolated'):
            f(td, state, min_gap=1.)
        with pytest.raises(ValueError, match='origin'):
            f(td, state, origin=[0., 0.])
        with pytest.raises(MemoryError, match='max_memory'):
            f(td, state, max_memory=.001)
        with pytest.raises(ValueError, match='one-based'):
            f(td, 0)
    mf = td._scf
    td._scf = multipole.with_field(mf, efield=ORIGIN)
    with pytest.raises(NotImplementedError, match='field-free'):
        tda_response.raman_derivative(td, step=.001)
    td._scf = mf
    from electrolites import _tda_field

    def vanish(s, n, singlet):
        return lambda x: np.zeros_like(x)

    monkeypatch.setattr(_tda_field, '_singles', vanish)
    with pytest.raises(ValueError, match='overlap'):
        tda_response.raman_derivative(td, step=.001)
    bad = np.zeros((3, 3, 3))
    bad[0, 1, 2] = .1
    with pytest.raises(RuntimeError, match='permutations'):
        tda_response._symmetric(bad, 3, 1.e-5)


def test_refine_iterative_root_without_changing_input():
    build, state = reference('hf-s2-vac')
    td = build()
    exact = tda_response.raman(td, state)
    x, y = td.xy[state-1]
    # Mix in a trace of the first, distinct state. The quadratic response
    # must use the selected eigenvector rather than amplify the trial error.
    angle = 2.e-7
    trial = np.cos(angle)*x+np.sin(angle)*td.xy[0][0]
    td.xy[state-1] = (trial.copy(), y)
    result = tda_response.raman(td, state, root_tol=1.e-6)
    assert result['root_number'] == state
    assert 1.e-9 < result['input_root_residual'] < 1.e-6
    assert result['root_residual'] < 1.e-12
    for key in ('derivative', 'hyperpolarizability', 'hessian', 'activity'):
        np.testing.assert_allclose(result[key], exact[key], atol=1.e-10, rtol=1.e-11)
    np.testing.assert_array_equal(td.xy[state-1][0], trial)
    with pytest.raises(RuntimeError, match='residual'):
        tda_response.raman_derivative(td, state, root_tol=1.e-10)


def test_field_rank_checked_against_zero_field(monkeypatch):
    from electrolites import _tda_field
    build, state = reference('hf-s1-vac')
    td = build()
    biased = _tda_field._biased

    def shifted(*args):
        other, rank, overlap, residual = biased(*args)
        return other, rank+1, overlap, residual

    monkeypatch.setattr(_tda_field, '_biased', shifted)
    with pytest.raises(ValueError, match='crossing'):
        tda_response.hyperpolarizability(td, state, step=.001)
