"""Fitted SCF, spin response and independent RI doubles tensors."""
from copy import copy
import json

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks import td_df
from benchmarks.td_df_control import AUX, JFIT, JKFIT, NH2, WATER, check
from electrolites import cis_d, dh_td


@pytest.mark.parametrize('only_j', [True, False])
@pytest.mark.parametrize('model,spin,singlet,tda', [
    (None, 0, True, True), (None, 0, False, True), (None, 1, None, True),
    ('B2PLYP', 0, True, False), ('B2PLYP', 0, False, True), ('B2PLYP', 1, None, False),
    ('WB2PLYP', 0, False, False), ('WB2PLYP', 1, None, True), ('WB2PLYP', 1, None, False),
])
def test_explicit_parent_and_determinants(model, spin, singlet, tda, only_j):
    errors = check(model, spin, singlet, tda, only_j)
    assert max(errors['fock'], errors['canonical']) < 1e-7
    assert max(errors['action'], errors['roots'], errors['residual']) < 1e-9
    assert max(errors['x+y'], errors.get('x', 0.)) < 1e-10


@pytest.mark.parametrize('model,spin', [(None, 0), (None, 1), ('B2PLYP', 0), ('WB2PLYP', 1)])
def test_frozen_equals_window(model, spin):
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='sto-3g', verbose=0)
    api, args = (dh_td, (model,)) if model else (cis_d, ())
    mf = api.reference(mol, *args, jkfit=JKFIT)
    if model:
        mf.grids.level, mf.small_rho_cutoff = 1, 0.
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
    td = (mf.TDDFT() if model else mf.TDA()).set(nstates=2, conv_tol=1e-9)
    frozen = api.solve_frozen(td, 1, solver='dense')
    occ = tuple(list(range(n-1, 0, -1)) for n in mol.nelec)
    window = api.solve_window(td, occupied=occ if spin else occ[0], solver='iterative')
    a, b = [api.analyze(z, *args, auxbasis=AUX) for z in (frozen, window)]
    assert a['ncore'] == 1 and b['ncore'] is None
    assert td.xy is None and td.frozen is None
    for key in ('components', 'excitation'):
        np.testing.assert_allclose(a[key], b[key], rtol=0, atol=1e-9)
    if spin and not model:
        np.testing.assert_allclose(a['s2'], b['s2'], rtol=0, atol=1e-9)
    # The older conventional and LC RIJONX fixtures cannot test RI-JK.
    from benchmarks import cis_d as rhf, dh_td as rks, ucis_d as uhf, udh_td as uks
    with pytest.raises(ValueError, match='inconsistent|conventional'):
        if model and spin:
            uks.compare('nh2', 'rijonx', a)
        elif model:
            rks.compare('water', a)
        elif spin:
            uhf.compare('nh2', a)
        else:
            rhf.compare('water', a)
    if spin and not model:
        with pytest.raises(ValueError, match='solve_window'):
            uhf.dense(mf, 2)


def test_separate_fits_without_changing_input():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    basis = {'H': JKFIT, 'O': JKFIT}
    # A native PySCF DF reference does not require the convenience builder.
    mf = scf.RHF(mol).density_fit(auxbasis=basis).run(conv_tol=1e-11, conv_tol_grad=1e-8)
    td = mf.TDA().run(nstates=2, conv_tol=1e-9)
    coeff, e, dm, fit = mf.mo_coeff.copy(), td.e.copy(), mf.make_rdm1().copy(), mf.with_df
    vectors = [x.copy() for x, _ in td.xy]
    aux = {'H': AUX, 'O': AUX}
    result = cis_d.analyze(td, auxbasis=aux)
    different = cis_d.analyze(td, auxbasis=JKFIT)
    assert result['parent_fit'] == 'ri-jk' and result['jkfit'] == basis
    assert result['auxbasis'] == aux and result['naux'] != different['naux']
    assert abs(result['components']-different['components']).max() > 1e-6
    np.testing.assert_array_equal(result['cis'], different['cis'])
    scaled = cis_d.rescale(result, (.333, 1.2, .43, 1.24))
    assert scaled['jkfit'] == basis
    result['auxbasis']['O'] = 'changed'
    assert aux['O'] == AUX
    result['jkfit']['O'] = 'changed'
    assert mf.with_df is fit and fit.auxbasis['O'] == JKFIT
    np.testing.assert_array_equal(mf.mo_coeff, coeff)
    np.testing.assert_array_equal(mf.make_rdm1(), dm)
    np.testing.assert_array_equal(td.e, e)
    for (x, _), original in zip(td.xy, vectors):
        np.testing.assert_array_equal(x, original)


def test_fit_guards():
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    for api, args in [(cis_d, ()), (dh_td, ('B2PLYP',))]:
        with pytest.raises(ValueError, match='jfit.*jkfit'):
            api.reference(mol, *args, jfit=JFIT, jkfit=JKFIT)
    mf = cis_d.reference(mol).run(conv_tol=1e-11)
    original = mf.TDA().run(nstates=1)
    result = cis_d.analyze(original, auxbasis=AUX)
    assert result['parent_fit'] == 'conventional'
    assert result['parent_residual'] is result['jkfit'] is result['jfit'] is None
    fake = copy(mf)
    fake.with_df = object()
    with pytest.raises(NotImplementedError, match='density_fit'):
        cis_d.analyze(copy(original).set(_scf=fake))
    invalid = cis_d.reference(mol, jkfit=JKFIT).run(conv_tol=1e-11)
    invalid.only_dfj = 'no'
    malformed = copy(original)
    malformed._scf = invalid
    with pytest.raises(NotImplementedError, match='density_fit'):
        cis_d.analyze(malformed)
    # A converged response on a fit retrofitted to conventional orbitals
    # still solves the wrong problem. Use a deliberately inadequate basis.
    stale = mf.density_fit(auxbasis='sto-3g')
    assert stale.converged
    fitted_td = cis_d.solve_window(stale.TDA().set(nstates=1))
    with pytest.raises(ValueError, match='canonical DF Fock'):
        cis_d.analyze(fitted_td, auxbasis=AUX)
    assert mf.converged and not getattr(mf, 'with_df', None)
    # Conversely, correct new SCF orbitals cannot certify old response roots.
    fitted = mf.density_fit(auxbasis=JFIT, only_dfj=True).run(conv_tol=1e-11)
    old_td = copy(original)
    old_td._scf = fitted
    with pytest.raises(ValueError, match='response eigenvector residual'):
        cis_d.analyze(old_td, auxbasis=AUX)


@pytest.mark.parametrize('fit', [{'jfit': JFIT}, {'jkfit': JKFIT}])
def test_lc_no_mixed_doubles(fit):
    mol = gto.M(atom=WATER, basis='sto-3g', verbose=0)
    mf = dh_td.reference(mol, 'WB2PLYP', **fit)
    mf.grids.level = 1
    mf.run(conv_tol=1e-11, conv_tol_grad=1e-8)
    td = dh_td.solve_window(mf.TDDFT().set(nstates=2))
    with pytest.raises(NotImplementedError, match='RI-J'):
        dh_td.analyze(td, 'WB2PLYP', doubles='orca7-nori')
    with mol.with_range_coulomb(.2), pytest.raises(ValueError, match='full Coulomb'):
        dh_td.analyze(td, 'WB2PLYP')
    result = dh_td.analyze(td, 'WB2PLYP', auxbasis=AUX)
    assert result['omega'] == .3 and mf.mol.omega == 0.
    scaled = dh_td.reweight(result, 'SCS/SOS-WB2PLYP')
    assert scaled['parent_fit'] == result['parent_fit']
    assert scaled['doubles'] == 'coulomb'
    with pytest.raises(ValueError, match='different KS parent'):
        dh_td.reweight(result, 'B2PLYP')
    td.xy = [(x, -y) for x, y in td.xy]
    with pytest.raises(ValueError, match='response eigenvector residual'):
        dh_td.analyze(td, 'WB2PLYP', projection='x')


@pytest.mark.parametrize('spin', [0, 1])
def test_fits_preserve_model_catalog(spin):
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='sto-3g', verbose=0)
    for name in dh_td.MODELS:
        parent = dh_td.reference(mol, name)
        for only_j in (True, False):
            options = dict(jfit=JFIT) if only_j else dict(jkfit=JKFIT)
            fitted = dh_td.reference(mol, name, **options)
            assert fitted.xc == parent.xc and isinstance(fitted, type(parent))
            assert fitted.only_dfj == only_j
            assert fitted.with_df.auxbasis == (JFIT if only_j else JKFIT)


def test_orca_archive():
    data = json.loads(td_df.DATA.read_text())
    assert data['version'] == 'ORCA 7.0.0' and data['units'] == 'Eh'
    rows, aborted = data['cases'], data['aborted']
    assert (len(rows), len(aborted)) == (96, 24)
    for key, args in td_df.cases():
        name, kind, fit, dcorr = args
        header = td_df.deck(*args).splitlines()[0]
        assert ('NoCOSX' in header) == (fit != 'jk')
        if fit == 'missing':
            assert aborted[key] == 'missing AuxJ' and key not in rows
        elif fit in ('three', 'four') and name == 'nh2' and kind == 'wb2td':
            assert aborted[key] == 'negative A-B eigenvalue -0.019711' and key not in rows
        else:
            assert len(rows[key]) == (6 if name == 'water' else 3)
            assert np.all(np.isfinite(rows[key]))
            if fit in ('three', 'four') and name == 'nh2' and kind == 'wb2tda':
                # Unsupported LC transforms return a negative first state.
                assert rows[key][0] < -.06 and min(rows[key][1:]) > 0.
            else:
                assert min(rows[key]) > 0.
            if fit == 'mixed':
                np.testing.assert_allclose(rows[key], rows[f'{name}-{kind}-j-{dcorr}'],
                                           rtol=0, atol=1e-11)
            if fit == 'three':
                np.testing.assert_allclose(rows[key], rows[f'{name}-{kind}-four-{dcorr}'],
                                           rtol=0, atol=1e-11)
    # ORCA's binary accepts this input despite the manual's restriction.
    with pytest.raises(ValueError, match='no supported ORCA comparison'):
        td_df.compare(dict(fit='jk', kind='wb2td'), rows)


@pytest.mark.parametrize('name,fit,model', [
    ('water', 'j', None), ('nh2', 'j', None),
    ('water', 'jk', None), ('nh2', 'jk', None),
    ('water', 'j', 'B2PLYP'), ('nh2', 'jk', 'B2PLYP'), ('nh2', 'j', 'WB2PLYP'),
])
def test_orca_excitation_and_shift(name, fit, model):
    reference = json.loads(td_df.DATA.read_text())['cases']
    rows = list(td_df.compute(name, fit, model))
    assert len(rows) == (2 if model else 1)
    for row in rows:
        errors = td_df.compare(row, reference)
        limit = 5e-6 if model == 'WB2PLYP' else 6e-7
        assert max(errors['bare'], errors['corrected']) < limit
        assert errors['shift'] < 4e-7
        assert row['canonical'] < 1e-7 and row['residual'] < 1e-8
        assert row['pole_distance'] > .4
