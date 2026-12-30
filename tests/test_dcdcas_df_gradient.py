"""Fitted DCD-CAS(2) stationary response, moving auxiliaries and rank changes."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import df

from benchmarks import dcdcas_gradient as bench
from benchmarks import dcdcas_gradient_orca as orca
from electrolites._dcdcas_df import Fit
from electrolites.dcdcas import dcdcas2
from electrolites.dcdcas_grad import response


@pytest.mark.parametrize('name,root,full,nfrozen,cutoff', [
    ('sa', 1, False, 0, None),
    ('sa', 1, False, 0, .01),
    ('sa', 2, True, 1, None),
    ('ch2', 1, True, 1, None),
    ('beh', 2, False, 0, None),
])
def test_fitted_displacements(name, root, full, nfrozen, cutoff):
    case = dict(bench.CASES[name], auxbasis='weigend', metric_cutoff=cutoff, refine=True)
    options = dict(order=2, nfrozen=nfrozen, difference_dedicated=not full)
    r, g, errors = bench.geometry(case, options, root=root, components=[(1, 2)], step=.004)
    assert abs(errors[0, -1]) < 1.e-7
    assert_allclose(g.sum(axis=0), 0., atol=1.e-10)
    assert_allclose(np.cross(r.mol.atom_coords(), g).sum(axis=0), 0., atol=2.e-10)
    assert_allclose(r.gradient([1, 0]), g[[1, 0]], atol=2.e-12, rtol=0)
    d = r.diagnostics
    assert d['df_integral_residual'] < 1.e-10
    assert d['df_contraction_residual'] < 1.e-10
    assert d['auxiliary_size'] - d['auxiliary_rank'] == int(cutoff is not None)
    if cutoff or name == 'beh':
        _, err = bench.dipole(case, options, root=root)
        assert abs(err[-1]) < 2.e-7


@pytest.mark.parametrize('cutoff', [None, .01])
def test_separate_integral_centres(cutoff):
    case = dict(bench.CASES['sa'], auxbasis='weigend', metric_cutoff=cutoff, refine=True)
    parts, errors, frozen = bench.fitted_terms(case, dict(order=2))
    for key in ('primary', 'auxiliary', 'metric'):
        assert abs(parts[key]) > .1 and abs(errors[key][-1]) < 1.e-9
    # The two large auxiliary pieces nearly cancel. Neglecting either
    # one or freezing both is visible on the scale of the net force.
    assert 1.e-6 < abs(parts['auxiliary'] + parts['metric']) < 1.e-4
    if cutoff:
        assert abs(frozen) > 4.e-7
    else:
        assert abs(frozen) < 1.e-9


def test_full_space_fitted_reference():
    mc = bench.reference(**bench.CASES['h4'], auxbasis='weigend')
    r = response(mc, density_fit=mc.with_df, order=2)
    # No external orbitals and no inactive electrons. Only the fitted
    # full-CI derivative remains, also available from native DF-CASSCF.
    assert_allclose(r.e_tot, mc.e_tot, atol=1.e-10, rtol=0)
    assert_allclose(r.gradient(), mc.nuc_grad_method().kernel(), atol=1.e-10, rtol=0)


@pytest.mark.parametrize('root,dedicated,cutoff', [(1, True, None), (2, False, .1)])
def test_fitted_h4_determinants(root, dedicated, cutoff):
    difference, g, errors = bench.fitted_h4(root=root, dedicated=dedicated, cutoff=cutoff)
    assert abs(difference) < 1.e-11
    assert abs(g) > .4 and abs(errors[-1]) < 1.e-8
    assert 3.9 < errors[0]/errors[1] < 4.1


def test_ri_orca_bond_derivatives():
    rows = [item for root in (0, 1) for item in orca.compare(root=root, ri=True)]
    assert len(rows) == 12
    assert max(abs(row[2]) for row in rows) < 1.e-8
    assert max(abs(row[-1]) for row in rows) < 8.e-8
    # This excited derivative is altered by both the initial dressing
    # and the second bias term. Compare the correct table at each order.
    assert abs(rows[6][3] - rows[7][3]) > 1.e-4
    assert abs(rows[7][3] - rows[8][3]) > 1.e-5


def test_fitted_unequal_average():
    case = dict(bench.CASES['sa'], weights=[.7, .3], auxbasis='weigend', refine=True)
    options = dict(order=3, difference_dedicated=False)
    r, _, error = bench.geometry(case, options, root=1, components=[(1, 2)], step=.004)
    assert 0. < r.diagnostics['bias_ratio_bound'] < 1.
    assert abs(error[0, -1]) < 1.e-8
    assert abs(bench.dipole(case, options, root=1)[1][-1]) < 1.e-7


def test_fitted_single_state_spin_block():
    case = dict(bench.CASES['triplet'], auxbasis='weigend', refine=True)
    r, _, error = bench.geometry(case, dict(order=2, nfrozen=1), components=[(1, 2)], step=.004)
    assert abs(error[0, -1]) < 1.e-9
    assert r.diagnostics['bias'] == r.diagnostics['dressed_z_norm'] == 0.


def test_truncation_across_degenerate_pair(monkeypatch):
    # Linear LiH has degenerate transverse modes. A rank splitting
    # one pair makes the derivative of the spectral inverse undefined.
    mc = bench.reference(**bench.CASES['sa'], auxbasis='weigend')
    fit = mc.with_df
    values = np.linalg.eigvalsh(fit.auxmol.intor('int2c2e'))
    rank = len(values) - int(np.argmin(np.diff(values))) - 1
    monkeypatch.setattr(fit, 'get_naoaux', lambda: rank)
    with pytest.raises(ValueError, match='gap at the auxiliary rank'):
        Fit(np, fit, mc.mo_coeff, {})


def test_common_fit_required(monkeypatch):
    case = bench.CASES['sa']
    exact = bench.reference(**case)
    mc = bench.reference(**case, auxbasis='weigend')
    fit = mc.with_df
    with pytest.raises(ValueError, match='density_fit'):
        response(exact, density_fit=fit)
    with pytest.raises(ValueError, match='density_fit'):
        response(mc, density_fit=df.DF(mc.mol, 'weigend'))
    with pytest.raises(NotImplementedError, match='density_fit'):
        response(mc)
    with pytest.raises(ValueError, match='density fitting'):
        response(exact).df_terms()
    with monkeypatch.context() as patch:
        patch.setattr(fit.auxmol, 'atom_coords', lambda: mc.mol.atom_coords() + .02)
        with pytest.raises(NotImplementedError, match='co-moving'):
            response(mc, density_fit=fit)
    with monkeypatch.context() as patch:
        patch.setattr(mc._scf, 'only_dfj', True, raising=False)
        with pytest.raises(NotImplementedError, match='exchange'):
            response(mc, density_fit=fit)
    # Heterogeneous or stale stored factors must not silently provide a
    # different orbital-response Hamiltonian from the geometric metric.
    ao2mo = fit.ao2mo
    monkeypatch.setattr(fit, 'ao2mo', lambda *args, **kw: 1.01*ao2mo(*args, **kw))
    with pytest.raises(ValueError, match='stored DF integrals'):
        response(mc, density_fit=fit, root=1)


def test_full_core_freezing_with_no_external_orbitals():
    # The active and inactive split leaves no virtuals and no correlated
    # core. Every exterior class vanishes, including the MP2 shift.
    case = dict(atom='Be 0 0 0', basis='sto-3g', ncas=4, nelecas=2)
    mc = bench.reference(**case, auxbasis='weigend')
    b = dcdcas2(mc, density_fit=mc.with_df, nfrozen=1).blocks[0.]
    assert_allclose(b.e_tot, b.e_cas, atol=1.e-12, rtol=0)
    r = response(mc, root=9, density_fit=mc.with_df, nfrozen=1)
    assert_allclose(r.gradient(), 0., atol=2.e-10)
