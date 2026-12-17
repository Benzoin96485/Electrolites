"""Spin-dependent field derivatives and ORCA 7 unrestricted populations."""
import json

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.utd_population import DATA, compare, dense, molecule, solve
from benchmarks.utd_population_fd import check
from electrolites import excited_population as ep, stockholder


def _small():
    return gto.M(atom='N 0 0 -.1; H .03 .801 .547; H 0 -.821 .529',
                 spin=1, basis='sto-3g', verbose=0)


@pytest.mark.parametrize('xc,tda,frozen', [
    ('uhf', True, None), ('uhf', False, 1), ('uhf', True, ([0, 6], [0])),
    ('lda,vwn', True, None), ('pbe', False, None), ('pbe0', True, 1),
    ('cam-b3lyp', False, None), ('tpss', False, None)])
def test_charge_and_spin_fields(xc, tda, frozen):
    results = check(_small(), xc, tda, frozen)
    assert max(x['error'] for x in results) < 2e-7
    assert min(x['min_overlap'] for x in results) > .999


@pytest.mark.parametrize('name', ['nh2-uhf-rpa', 'nh2-fc-tda', 'ch2-pbe-rpa',
                                  'ch2-pbe0-tda', 'nh2-cam-tda', 'nh2-tpss-rpa'])
def test_orca_relaxed(name):
    with np.load(DATA) as data:
        assert len(json.loads(str(data['cases']))) == 24
        row = compare(data, name)
    assert row['root_residual'] < 1e-9 and row['orbital_residual'] < 1e-8
    err = row['errors']
    hf = '-uhf-' in name or '-fc-' in name
    assert err['scf'] < (1e-8 if hf else 1e-7)
    assert err['excitation'] < (1e-8 if hf else 2e-6)
    assert err['density'] < 4e-5 and err['dipole'] < 3e-5
    for method in ('mulliken', 'lowdin', 'hirshfeld'):
        for prop in ('charges', 'spin'):
            assert err[method+'_'+prop] < (3e-5 if '-fc-' in name else 1.2e-5)


@pytest.mark.parametrize('name,electrons,spin', [
    ('ch2-tpss-tda', 6.423374830, 1.446964820),
    ('ch2-tpss-rpa', 6.426755626, 1.434242529)])
def test_tpss_second_root(name, electrons, spin):
    # Central differences of total energies from benchmarks.utd_population_fd
    # at 1e-5 Eh. This pair of states is sensitive to the XC quadrature.
    with np.load(DATA) as data:
        ref = json.loads(str(data['cases']))[name]
    td = solve(name, molecule(ref['input']), level=4)
    p = ep.analyze(td, ref['state'], relaxed=True)['mulliken']
    assert abs(6-p['charges'][0]-electrons) < 2e-7
    assert abs(p['spin'][0]-spin) < 2e-7


@pytest.mark.parametrize('tda', [True, False])
def test_spin_response(tda):
    mf = scf.UHF(_small()).run(conv_tol=1e-12)
    td = (mf.TDA() if tda else mf.TDHF()).run(nstates=3, conv_tol=1e-8)
    methods = ('mulliken', 'lowdin', 'hirshfeld')
    fixed = ep.analyze(td, 2, methods=methods, level=1)
    d = ep.densities(td, 2, relaxed=True)
    dm = d['relaxed']
    assert d['root_residual'] < 1e-7 and d['orbital_residual'] < 1e-8
    np.testing.assert_allclose(dm, dm.transpose(0, 2, 1), atol=1e-12, rtol=0)
    np.testing.assert_allclose(np.einsum('sij,ji->s', dm, mf.get_ovlp()), mf.mol.nelec,
                               atol=1e-10, rtol=0)
    p = ep.analyze(td, 2, methods=methods, level=1, block_size=2048, relaxed=True)
    assert p['backend'] == 'cpu' and p['density'] == 'relaxed'
    h = stockholder.hirshfeld(mf, dm=dm, moments=False, level=1)
    for method in methods:
        a = p[method]
        assert abs(a['orbital_response_spin']).max() > 1e-4
        for key in ('charges', 'spin'):
            z = a['orbital_response_'+key]
            for prefix in ('', 'delta_'):
                np.testing.assert_allclose(a[prefix+key], fixed[method][prefix+key]+z,
                                           rtol=0, atol=1e-11)
            np.testing.assert_allclose(a['delta_'+key], a[key]-a['ground_'+key], atol=1e-12)
            if method == 'hirshfeld':
                np.testing.assert_allclose(a[key], h[key], rtol=0, atol=1e-10)
            else:
                assert abs(z.sum()) < 1e-10
        for key in ('attachment', 'detachment', 'transition', 'transition_spin'):
            np.testing.assert_allclose(a[key], fixed[method][key], rtol=0, atol=1e-11)
    x, y = td.xy[1]
    td.xy[1] = tuple(-v for v in x), (None if tda else tuple(-v for v in y))
    flipped = ep.densities(td, 2, relaxed=True)
    np.testing.assert_allclose(flipped['transition'], -d['transition'], atol=1e-12)
    np.testing.assert_allclose(flipped['relaxed'], dm, atol=1e-12)


def test_reject_invalid_response():
    mf = scf.UHF(_small()).run(conv_tol=1e-12)
    td = dense(mf, True, frozen=1)
    td.e = td.e.copy()
    td.e[:2] = td.e[1::-1]
    with pytest.raises(RuntimeError, match='eigenvector residual'):
        ep.densities(td, relaxed=True)
    td.e[0] = td.e[1]
    with pytest.raises(NotImplementedError, match='degenerate TD'):
        ep.densities(td, relaxed=True)
    td = dense(mf, True, frozen=1)
    mf.mo_energy[0, 0] = mf.mo_energy[0, 1]
    with pytest.raises(NotImplementedError, match='active and frozen'):
        ep.densities(td, relaxed=True)
    mf.with_df = object()
    assert 'relaxed' not in ep.densities(td)
    with pytest.raises(NotImplementedError, match='conventional'):
        ep.densities(td, relaxed=True)
    td.converged[0] = False
    with pytest.raises(ValueError, match='converge'):
        ep.densities(td, relaxed=True)
