"""Scalar ROHF rotations, independent determinant checks and ORCA diagnostics."""
import numpy as np
import pytest
from pyscf import scf

from benchmarks.rohf_cis import CASES, audit, peak, reference
from benchmarks.rohf_cis_orca import probes
from electrolites import rohf_cis as rc


@pytest.mark.parametrize('name', CASES)
def test_control(name):
    r = audit(name)
    if name.startswith('tiny/'):
        assert r['projection']['a'] < 1.e-11
        assert r['projection']['b'] < 1.e-8
        assert max(r['projection'][key] for key in ('spin', 'metric')) < 1.e-12
        assert max(r['curvature'][key] for key in ('real', 'imaginary')) < 1.e-8
        if name != 'tiny/li':
            assert r['curvature']['imaginary_interchanged'] > 1.e-3
    for mode in ('tda', 'rpa'):
        row = r[mode]
        if name == 'base/oh':
            assert row['excluded'] == 'fractional occupations'
            assert abs(row['scf_delta']) > 5.e-4
            assert r['dimension'] == 74 and CASES[name][mode]['dimension'] == 76
            continue
        assert abs(row['scf_delta']) < 1.e-8
        if name == 'high/h2p' or (mode == 'rpa' and name in ('high/h4', 'base/o2')):
            assert row['excluded'] == CASES[name][mode]['failure']
            continue
        assert row['null'] == int(name == 'high/oh' and mode == 'rpa')
        assert row['roots']+row['null'] == len(CASES[name][mode]['energy_ev'])
        assert row['interchanged']['energy'] < 1.e-6
        # H4 is also run at a looser Davidson residual after an ORCA failure.
        for key in ('f_length', 'f_velocity'):
            assert row['interchanged'][key] < (3.e-5 if name == 'windows/h4' else 1.e-5)
        if name == 'tiny/li':
            assert row['projected']['energy'] < 1.e-6
        if 'vectors' in CASES[name][mode]:
            # Recover the cross term independently from all printed states.
            assert row['projected']['energy'] > 2.e-5
            for key in ('a',) if mode == 'tda' else ('a', 'b'):
                assert row[key]['shared'] > 8.e-4
                assert row[key]['elsewhere'] < 5.e-7
                assert row[key]['interchanged'] < 5.e-7


@pytest.fixture(scope='module')
def radical():
    return reference('tiny/nh2')


@pytest.mark.parametrize('tda', [True, False])
def test_noncanonical_invariance(radical, tda):
    mf = radical.copy()
    occ = mf.mo_occ
    rotation = np.eye(len(occ))
    rng = np.random.default_rng(18)
    for group in (0, 1, 2):
        indices = np.flatnonzero(occ == group)
        block = rng.normal(size=(len(indices),)*2)
        rotation[np.ix_(indices, indices)] = np.linalg.qr(block)[0]
    order = rng.permutation(len(occ))
    mf.mo_coeff = (mf.mo_coeff @ rotation)[:, order]
    mf.mo_occ = occ[order]
    mf.mo_energy = None
    ref = rc.analyze(radical, tda=tda)
    got = rc.analyze(mf, tda=tda, block_size=1)
    assert got['metric_error'] < 1.e-11
    assert got['multiplicity'] == 2 and got['backend'] == 'cpu'
    assert max(got['root_residual']) < 1.e-11
    assert (peak(got['y']) == 0) == tda
    for key in ('energy', 'f_length', 'f_velocity'):
        assert peak(ref[key]-got[key]) < 1.e-10


def test_orbital_window(radical):
    m = rc.matrices(radical)
    # D = 0..3, S = 4, V = 5..6. Include the SOMO in both ranges.
    win = (2, -1, 4, 5)
    small = rc.matrices(radical, orbwin=win, block_size=3)
    i, a = m['pairs'].T
    use = (i >= 2) & (a >= 4) & (a <= 5)
    for key in ('a', 'b'):
        assert peak(m[key][np.ix_(use, use)]-small[key]) < 1.e-12
    np.testing.assert_array_equal(small['pairs'], [[2, 4], [2, 5], [3, 4], [3, 5], [4, 5]])
    np.testing.assert_array_equal(small['occupation_difference'], [1, 2, 1, 2, 1])
    rr = rc.analyze(radical, 2, tda=False, orbwin=win)
    h = np.block([[small['a'], small['b']], [-small['b'], -small['a']]])
    exact = np.linalg.eigvals(h)
    assert peak(exact.imag) < 1.e-10
    assert peak(np.sort(exact.real)[5:7]-rr['energy']) < 1.e-11
    assert rr['x'].shape == rr['y'].shape == (2, 5)


@pytest.mark.parametrize('mol,closed', [('nh2', 4), ('ch2', 3)])
def test_window_probes(mol, closed):
    decks = dict(probes(CASES))
    assert len(decks) == 30
    mf = reference('base/'+mol)
    for tag, dim in [('sv', (5-closed)*19), ('dv', closed*19),
                     ('dsv', (closed-1)*(5-closed)+4*19)]:
        inp = decks[f'windows/{mol}-{tag}-tda']
        win = [int(k) for k in inp.split('OrbWin[0] = ')[1].splitlines()[0].split(',')]
        assert len(rc.matrices(mf, orbwin=win)['pairs']) == dim


def test_one_electron():
    mf = reference('high/h2p')
    m = rc.matrices(mf)
    c = mf.mo_coeff
    h = c.T @ mf.get_hcore() @ c
    assert peak(m['a']-(h[1:, 1:]-np.eye(len(c)-1)*h[0, 0])) < 1.e-11
    assert peak(m['b']) < 1.e-12
    ref = rc.analyze(mf)
    got = rc.analyze(mf, tda=False)
    assert peak(got['energy']-(mf.mo_energy[1:]-mf.mo_energy[0])) < 1.e-10
    assert peak(ref['energy']-got['energy']) < 1.e-11
    assert peak(got['y']) < 1.e-11


def test_response_zero_and_instability():
    oh = rc.analyze(reference('high/oh'), tda=False)
    assert len(oh['energy']) == 73 and oh['skipped_modes'] == 1
    assert abs(oh['stability']['plus']) < 1.e-8
    assert min(oh['energy']) > .1
    with pytest.raises(ValueError, match='unstable'):
        rc.analyze(reference('base/o2'), tda=False)
    h4 = rc.analyze(reference('high/h4'), 6, tda=False)
    assert min(h4['stability'].values()) > .25


def test_absorption(radical):
    options = dict(tda=False, multipoles=True, semiclassical=True, angular_points=26)
    r = rc.analyze(radical, 3, **options)
    s = rc.analyze(radical, 3, origin=[1.5, -.1, .37], **options)
    for key in ('f_length', 'f_velocity', 'f_second_velocity', 'f_semiclassical'):
        assert peak(r[key]-s[key]) < 1.e-11
    assert peak(r['f_second_velocity']-r['f_semiclassical']) < 1.e-9
    grid = np.linspace(min(r['energy_ev'])-5., max(r['energy_ev'])+5., 2001)
    area = rc.spectrum(r, grid, model='semiclassical').sum()*(grid[1]-grid[0])
    assert abs(area-r['f_semiclassical'].sum()) < 1.e-11


def test_cartesian_rotation(radical):
    mol = radical.mol
    rot, _ = np.linalg.qr(np.random.default_rng(12).normal(size=(3, 3)))
    rotated = mol.set_geom_(mol.atom_coords() @ rot, unit='Bohr', inplace=False)
    mf = scf.ROHF(rotated).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    ref, got = (rc.analyze(obj, 6, tda=False) for obj in (radical, mf))
    assert peak(ref['energy']-got['energy']) < 1.e-9
    for key in ('dipole', 'velocity'):
        # Remove the arbitrary state phase with a Cartesian outer product.
        a, b = ref[key] @ rot, got[key]
        assert peak(a[:, None]*a[:, :, None]-b[:, None]*b[:, :, None]) < 1.e-8


def test_nonstationary_and_invalid_reference(radical):
    mf = radical.copy()
    mf.converged = False
    with pytest.raises(ValueError, match='converge'):
        rc.analyze(mf)
    mf.converged = True
    mf.mo_coeff = radical.mo_coeff.copy()
    mf.mo_coeff[:, [2, 5]] = mf.mo_coeff[:, [5, 2]]
    with pytest.raises(ValueError, match='nonstationary'):
        rc.analyze(mf, orbwin=(0, 0, -1, -1))
    mf.mo_coeff[:, 0] *= 2
    with pytest.raises(ValueError, match='nonorthonormal'):
        rc.analyze(mf)
    mf.mo_coeff = radical.mo_coeff.astype(complex)
    with pytest.raises(NotImplementedError, match='real'):
        rc.analyze(mf)
    mf.mo_coeff = radical.mo_coeff
    mf.mo_occ = radical.mo_occ.copy()
    mf.mo_occ[3:5] = 1.5
    with pytest.raises(NotImplementedError, match='occupations'):
        rc.analyze(mf)
    for other in (scf.UHF(radical.mol), radical.to_rks()):
        other.converged = True
        with pytest.raises(NotImplementedError, match='ROHF'):
            rc.analyze(other)


@pytest.mark.parametrize('options', [
    dict(nroots=0), dict(nroots=True), dict(nroots=15), dict(tda='False'),
    dict(stationarity_tol=np.nan), dict(zero_tol=-1.), dict(max_memory=np.inf),
    dict(orbwin=[0, 4]), dict(orbwin=[0, 0, 0, 0]), dict(orbwin=[1, 0, -1, -1]),
    dict(orbwin=[0, -1, -1, 7]), dict(orbwin=[0, -1, 1.0, -1]), dict(block_size=False),
    dict(origin=[1, 2, np.nan]), dict(semiclassical=True, angular_points=1),
])
def test_invalid_options(radical, options):
    with pytest.raises(ValueError):
        rc.analyze(radical, **options)


def test_workspace_limit(radical):
    with pytest.raises(MemoryError, match='workspace'):
        rc.analyze(radical, max_memory=.0001)
