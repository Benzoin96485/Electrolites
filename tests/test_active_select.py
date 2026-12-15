"""Independent PySCF checks on core, active and external spans and CAS energies."""
from copy import copy

import numpy as np
import pytest
from pyscf import gto, mcscf, scf
from pyscf.mcscf import apc as cpu_apc, dmet_cas as cpu_dmet

from benchmarks.active_selection import case as selection_case
from benchmarks.population_analysis import reference
from electrolites.active_select import apc, dmet_cas


@pytest.fixture(scope='module', params=['water', 'rohf', 'uhf', 'cucl2'])
def case(request):
    return selection_case(request.param)


def check_span(mf, x, ncas, ne, c):
    s = mf.get_ovlp()
    assert x['ncas'] == ncas
    assert x['nelecas'] == ne
    assert x['nelec'][0] - x['nelec'][1] == mf.mol.spin
    assert x['ncore']*2+ne == mf.mol.nelectron
    assert x['backend'] == 'cpu'
    np.testing.assert_allclose(x['mo'].T @ s @ x['mo'], np.eye(c.shape[1]), atol=1e-10, rtol=0)
    edges = (0, x['ncore'], x['ncore']+ncas, c.shape[1])
    for a, b in zip(edges, edges[1:]):
        overlap = c[:, a:b].T @ s @ x['mo'][:, a:b]
        np.testing.assert_allclose(np.linalg.svd(overlap, compute_uv=False), 1., atol=1e-10, rtol=0)


@pytest.mark.parametrize('orth,freeze', [('meta_lowdin', False), ('lowdin', True)])
def test_dmet_against_pyscf(case, orth, freeze):
    mf, labels, _ = case
    opts = dict(orth_method=orth, freeze_imp=freeze)
    ncas, ne, c = cpu_dmet.kernel(mf, mf.make_rdm1(), labels, **opts)
    x = dmet_cas(mf, labels, **opts)
    check_span(mf, x, ncas, ne, c)
    assert x['nimp']+x['nbath'] == ncas
    assert abs(x['occupation_error']) < .05
    assert np.all(np.diff(abs(x['bath_occ'] - 1)) >= -1e-12)
    if freeze:
        cols = slice(x['ncore'], x['ncore']+x['nimp'])
        ov = c[:, cols].T @ mf.get_ovlp() @ x['mo'][:, cols]
        np.testing.assert_allclose(np.linalg.svd(ov, compute_uv=False), 1., atol=1e-10)


@pytest.mark.parametrize('fixed,n', [(True, 0), (True, 2), (False, 2)])
def test_apc_against_pyscf(case, fixed, n):
    mf, _, size = case
    orig = mf.mo_occ.copy()
    ref = cpu_apc.APC(mf, max_size=size, fixed=fixed, n=n, verbose=0)
    ncas, ne, c = ref.kernel()
    x = apc(mf, size, fixed=fixed, n=n)
    check_span(mf, x, ncas, sum(ne), c)
    assert set(x['active_idx']) == set(ref.active_idx)
    np.testing.assert_allclose(x['entropies'], ref.entropies, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(orig, mf.mo_occ)
    occ = orig.sum(axis=0) if orig.ndim == 2 else orig
    assert set(np.flatnonzero(occ == 1)) <= set(x['active_idx'])
    assert len(x['promoted']) == n


@pytest.fixture(scope='module')
def water():
    return reference('water')[0]


@pytest.mark.parametrize('selector', ['apc', 'dmet'])
def test_casci_energy(water, selector):
    if selector == 'dmet':
        x = dmet_cas(water, 'O 2p', canonicalize=False)
        no, ne, mo = cpu_dmet.kernel(water, water.make_rdm1(), ['O 2p'])
    else:
        x = apc(water, (4, 5), fixed=True)
        no, ne, mo = cpu_apc.APC(water, max_size=(4, 5), fixed=True, verbose=0).kernel()
    ref = mcscf.CASCI(water, no, ne).kernel(mo)[0]
    got = mcscf.CASCI(water, x['ncas'], x['nelec']).kernel(x['mo'])[0]
    assert abs(ref-got) < 1e-9


def test_all_impurity_and_no_bath(water):
    x = dmet_cas(water, np.arange(water.mol.nao), freeze_imp=True)
    assert x['nbath'] == x['ncore'] == 0
    assert x['boundary'] == (None, None)
    check_span(water, x, water.mol.nao, water.mol.nelectron, water.mo_coeff)


def test_orbital_budget_and_zero_virtual_target(water):
    x = apc(water, 5, n=1)
    assert x['ncas'] == 5
    assert len(x['active_idx']) == 5
    mol = gto.M(atom='O 0 0 0;H 0 0 .98', spin=1, basis='def2-svp', verbose=0)
    mf = scf.ROHF(mol).run()
    for size in [(3, 2), (1, 2)]:
        x = apc(mf, size, fixed=True)
        assert (x['nelecas'], x['ncas']) == size
        assert x['order'].size == mf.mo_occ.size


@pytest.mark.parametrize('imp', [[], [1, 1], ['Xe 3d'], [-1], [True], [.5]])
def test_bad_impurity(water, imp):
    with pytest.raises(ValueError):
        dmet_cas(water, imp)


def test_selection_failures(water):
    with pytest.raises(ValueError, match='occupation'):
        other = copy(water)
        other.mo_occ = water.mo_occ*.5
        apc(other)
    with pytest.raises(ValueError, match='incompatible'):
        apc(water, (3, 4), fixed=True)
    with pytest.raises(ValueError, match='virtual'):
        apc(water, n=water.mol.nao)
    with pytest.raises(ValueError, match='too small'):
        apc(water, 1)
    with pytest.raises(ValueError, match='trace'):
        dmet_cas(water, 'O 2p', dm=water.make_rdm1()*.8)
    with pytest.raises(ValueError, match='threshold'):
        dmet_cas(water, 'O 2p', threshold=0.)


def test_partially_missing_labels_and_unconverged_scf(water):
    with pytest.raises(ValueError, match='each impurity'):
        dmet_cas(water, ['O 2p', 'Xe 3d'])
    with pytest.raises(ValueError, match='converge'):
        apc(scf.RHF(water.mol))
