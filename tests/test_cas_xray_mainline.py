"""K-beta transitions in an ionized RAS, Pollock et al. SI S14-15."""

import json

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks import cas_xray_mainline as bench
from electrolites import cas_xray


def test_kbeta_mainline_fe():
    """Ionized high-spin d5 space without spin-orbit mixing."""
    mol = gto.M(atom='Fe', charge=3, spin=5, basis='def2-svp', verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-12)
    m = cas_xray.states(mf, 0, range(9, 14), 5, {2: None, 3: None},
                        donor=(6, 7, 8), space='ras', ionized=True)
    for spin, counts in ((2, [5, 25, 75]), (3, [0, 1, 3])):
        kinds = m.sectors[spin]['kind']
        assert [(kinds == k).sum() for k in ('valence', 'core', 'donor')] == counts
    r = cas_xray.couple(m, soc_scale=0.)
    assert (r['core_hole'] > .5).sum() == 132
    assert (r['donor_hole'] > .5).sum() == 396
    x = cas_xray.emission(r, 'lowest', final='donor')
    np.testing.assert_array_equal(x['levels'], np.arange(421, 428))
    np.testing.assert_allclose(x['populations'], np.full(7, 1/7))
    assert len(x['energy']) == 7*396
    assert np.all(r['donor_hole'][x['final']] > .99)
    # The 1s hole of the highest-weight septet must be filled by one
    # beta electron of the closed 3p shell. Closure over 3p holes leaves
    # one copy of each squared spatial matrix element, for every M.
    d = (m.active.T @ mol.intor('int1e_r', comp=3) @ m.active)[:, 0, 1:4]
    target = np.sum(abs(d)**2)
    assert target > 1e-5
    np.testing.assert_allclose(1.5*np.sum(x['f_length']/x['energy']), target, rtol=1e-9)


def test_xes_selection():
    # Split and exactly degenerate core levels. Valence and donor states
    # are interleaved, so selecting consecutive labels would be wrong.
    r = dict(energies=np.array([0., 1., 1.5, 2., 5., 5., 5.0001]),
             core_hole=np.array([0., 0., 0., 0., .8, 1., 1.]),
             donor_hole=np.array([0., .7, .4, .8, 0., 0., 0.]),
             dipoles=np.ones((3, 7, 7)), vectors=np.eye(7))
    for shell in ('core', 'donor'):
        r[shell+'_number'] = np.diag(r[shell+'_hole'])
    x = cas_xray.emission(r, populations='lowest', final='donor')
    np.testing.assert_array_equal(x['initial'], [4, 4, 5, 5])
    np.testing.assert_array_equal(x['final'], [1, 3, 1, 3])
    np.testing.assert_allclose(x['f_length'], [4., 3., 4., 3.])
    all_lines = cas_xray.emission(r)
    assert len(all_lines['energy']) == 3*4
    with pytest.raises(ValueError, match='final'):
        cas_xray.emission(r, final='unknown')
    with pytest.raises(ValueError, match='donor-hole'):
        cas_xray.emission(dict(r, donor_hole=np.zeros(7), donor_number=np.zeros((7, 7))),
                          final='donor')
    # The two donor occupations can fall on either side of 1/2 inside
    # one exactly degenerate subspace, even if their diagonals agree.
    bad = dict(r, energies=r['energies'].copy(), donor_number=r['donor_number'].copy())
    bad['energies'][2] = bad['energies'][1]
    bad['donor_number'][1:3, 1:3] = [[.55, .15], [.15, .55]]
    bad['donor_hole'] = bad['donor_number'].diagonal()
    with pytest.raises(ValueError, match='ambiguous donor'):
        cas_xray.emission(bad, final='donor')
    for p, t in [('thermal', np.inf), ('lowest', 100.), ([1., 1., 0.], 10.),
                 ([1., 0., 1.j], None), ([0., 0., 0.], None)]:
        with pytest.raises(ValueError, match='populations'):
            cas_xray.emission(r, p, temperature=t)
    del r['donor_hole']
    with pytest.raises(ValueError, match='donor orbitals'):
        cas_xray.emission(r, final='donor')


def test_orca_fe_mainline():
    """Independent SOC eigenstates and strengths at ORCA's ROHF orbitals."""
    data = json.loads(bench.DATA.read_text())
    errors = bench.compare(data)
    assert data['full_lines'] == 132*421
    assert errors['lines'] == 7*396
    assert errors['root_Eh'] < 4.e-9
    assert errors['level_cm'] < .025
    assert errors['strength_peak'] > .09
    assert errors['strength_error'] < 1.5e-8
    assert abs(errors['weighted_sum']-sum(data['strengths'])/7) < 1.e-8
    assert 3.39 < errors['centroid_change_ev'] < 3.40
    assert errors['centroid_change_error_ev'] < 3.e-6
