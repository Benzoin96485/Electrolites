"""Check saved energies, eigenpairs, domain convergence and storage controls."""
import json

import numpy as np
from numpy.testing import assert_allclose

from benchmarks.local_ee_pair import DATA, ORCA
from benchmarks.local_ee_pair_roots import DATA as ROOTS


def _diff(x, y):
    return np.max(np.abs(np.array(x)-y))


def test_water_archive():
    rows = json.loads(DATA.read_text())['water']
    source = json.loads(ORCA.read_text())
    assert source['meta']['orca'] == '7.0.0'
    assert len(rows) == 10
    for spin in ('S', 'T'):
        sizes, errors = [], []
        for tag in ('1e-05', '1e-06', '1e-07', '', 'all'):
            row = rows['EE'+tag+'_'+spin]
            full = row['full']
            original = source['host']['EE'+tag]
            assert row['error'] < 1e-7
            assert_allclose(row['reference'], original['e_reference'], atol=1e-8, rtol=0.)
            assert full['omitted_and_retained'] < 1e-9
            assert full['size'] == full['full']
            assert len(full['energy']) == 4
            assert_allclose(full['energy'], original[spin], atol=1e-7, rtol=0.)
            if spin == 'S':
                assert full['lam'] < 1e-9
                for key, other in [('f', 'f'), ('singles', 'weights'), ('z1', 'z1')]:
                    assert_allclose(full[key], original[other], atol=1e-7, rtol=0.)
            if tag in ('', 'all'):
                if spin == 'S':
                    for method in ('EE4', 'RI4'):
                        label = method+tag
                        control = source['external'][label]
                        for key, other in [('energy', 'S'), ('f', 'f')]:
                            delta = _diff(full[key], control[other])
                            assert_allclose(row[label][key], delta, atol=1e-10, rtol=1e-5)
                    assert row['RI4'+tag]['energy'] < row['EE4'+tag]['energy']
                continue
            x = row['local']
            assert x['size'] < full['size']
            assert x['residual'] < 1e-9 < .1 < x['omitted_and_retained']
            sizes.append(x['size'])
            errors.append(_diff(x['energy'], full['energy']))
            assert_allclose(errors[-1], row['local_error'], atol=1e-7, rtol=0.)
            if 'path' in row:
                path = row['path']
                assert path[0] == x and path[-1]['size'] == full['size']
                assert np.all(np.diff([r['size'] for r in path]) > 0)
                assert path[-1]['omitted_and_retained'] < 1e-9
                assert _diff(path[-1]['energy'], full['energy']) < 1e-8
                assert _diff(path[2]['energy'], full['energy']) < 1e-3
        # Empirical trend here, no variational ordering of these projections.
        assert np.all(np.diff(sizes) > 0) and np.all(np.diff(errors) < 0)


def test_cluster_archive():
    chains = json.loads(DATA.read_text())['clusters']
    assert set(chains) == {'1', '2', '3', '4'}
    for label, row in chains.items():
        o, v = row['occupied'], row['virtual']
        assert o == 4*int(label) and v == 19*int(label)
        assert row['pair_coefficients'] < row['dense_coefficients']
        m = o*v
        assert row['S']['full'] == m+m*(m+1)//2
        assert row['T']['full'] == m+m*(m-1)//2+o*(o-1)*v*(v-1)//4
        for spin in ('S', 'T'):
            x = row[spin]
            assert m < x['size'] < x['full']
            assert x['action_error'] < 1e-10 and x['residual'] < 1e-8
            assert x['direct']['links'] == 0 < x['projected']['links']
            assert x['direct']['peak'] < x['projected']['peak']


def test_explicit_matrix_archive():
    saved = json.loads(ROOTS.read_text())
    for spin, size in [('S', 560), ('T', 696)]:
        row = saved[spin]
        assert row['size'] == size
        assert max(row['residual']) < 1e-11
        assert np.all(np.diff(row['matrix']) > 0.)
        for n in (2, 3, 6):
            for method in ('bt', 'pair'):
                assert_allclose(row[str(n)][method], row['matrix'][:n], atol=1e-7, rtol=0.)
    # Historical evidence only. A future PySCF release may change the guesses.
    row = saved['S']
    assert saved['pyscf'] == '2.13.0'
    assert row['max_two_guess_overlap'][1] < 1e-10
    assert row['largest_components'][1] == row['low_diagonal'][2]
    for replay in (row['2']['pyscf'], row['two_guess_bt']['energies']):
        assert_allclose(replay, np.array(row['matrix'])[[0, 2]], atol=1e-7, rtol=0.)
    assert max(row['two_guess_bt']['residual']) < 1e-9
    assert_allclose(row['3']['pyscf'], row['matrix'][:3], atol=1e-7, rtol=0.)
