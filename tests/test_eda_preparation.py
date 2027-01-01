"""Isolated-fragment optimization in an EDA, including CP and rigid partners."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.optimize import minimize_scalar

from electrolites.eda_nocv import eda

GEOM = 'H 0 0 0; He .3 .2 3.3; H 0 0 1.09'
FRAGS = [[2, 0], [1]]


def reference(mode='hf', gpu=False):
    mol = gto.M(atom=GEOM, basis='6-31g', verbose=0, parse_arg=False)
    if mode == 'ks':
        mf = dft.RKS(mol, xc='pbe0')
        mf.grids.level = 2
        mf.grids.prune = None
    else:
        mf = scf.RHF(mol)
    if mode in ('ks', 'df'):
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    if gpu:
        mf = mf.to_gpu()
    if mode == 'pcm':
        mf = mf.PCM()
        mf.with_solvent.lebedev_order = 11
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-8
    mf.kernel()
    assert mf.converged
    return mf


@pytest.fixture(scope='module')
def small():
    return reference()


def isolated(r):
    h2 = gto.M(atom=f'H 0 0 0; H 0 0 {r}', unit='Bohr', basis='6-31g',
               verbose=0, parse_arg=False)
    return scf.RHF(h2).kernel()


def bond(x):
    return np.linalg.norm(x[0]-x[1])


def test_stationarity_and_counterpoise(small):
    xyz, energy = small.mol.atom_coords(), small.e_tot
    result = minimize_scalar(isolated, bracket=(1.25, 1.43, 1.65), tol=1.e-8)
    assert result.success
    rows = [eda(small, FRAGS, relaxed='optimize', counterpoise=cp,
                preparation_options={'gradient_tol': 1.e-7}) for cp in [False, True]]
    assert abs(rows[0]['interaction']-rows[1]['interaction']) > 1.e-6
    np.testing.assert_allclose(rows[0]['preparation'], rows[1]['preparation'], atol=1.e-11)
    for row in rows:
        frag = row['fragments'][0]
        opt, he = row['optimizations']
        assert he['steps'] == he['evaluations'] == 0
        assert np.array_equal(he['coords'], xyz[[1]])
        assert opt['atoms'] == (0, 2)
        assert 1 < opt['steps'] < opt['evaluations']
        assert abs(opt['gradient']).max() <= 1.e-7
        assert bond(opt['coords']) == pytest.approx(result.x, abs=2.e-6)
        assert abs(opt['energy']-result.fun) < 1.e-10
        assert row['preparation'] > 0.
        assert abs(row['preparation']-frag['energy_own']+result.fun) < 1.e-10
        assert row['preparation_fragments'][1] == 0.
        assert row['total'] == row['interaction']+row['preparation']
        assert np.array_equal(frag['mf_own'].mol.atom_coords(), xyz[[0, 2]])
        assert np.array_equal(small.mol.atom_coords(), xyz)
        assert small.e_tot == energy


@pytest.mark.parametrize('mode', ['hf', 'ks', 'df', 'pcm'])
def test_relaxation_replay(mode):
    mf = reference(mode)
    x = mf.mol.atom_coords()
    row = eda(mf, FRAGS, counterpoise=False, relaxed=['optimize', None])
    opt, other = row['optimizations']
    assert other is None
    assert abs(opt['gradient']).max() <= 3.e-6
    assert abs(opt['initial_gradient']).max() > .01
    explicit = eda(mf, FRAGS, counterpoise=False, relaxed=[opt['coords'], None])
    assert 'optimizations' not in explicit
    assert abs(explicit['preparation']-row['preparation']) < 1.e-9
    assert abs(explicit['interaction']-row['interaction']) < 1.e-9
    assert np.array_equal(mf.mol.atom_coords(), x)
    if mode in ('ks', 'df'):
        assert mf.with_df.mol is mf.mol
        own = row['fragments'][0]['mf_own']
        assert own.with_df.mol is own.mol
    if mode == 'pcm':
        assert mf.with_solvent.mol is mf.mol


def test_guess_and_mixed(small):
    ref = eda(small, FRAGS)
    dm = ref['fragments'][0]['mf_own'].make_rdm1()
    e = ref['fragments'][1]['energy_own']
    row = eda(small, FRAGS, relaxed=['optimize', e-.01], fragment_dm0=[dm, None],
              preparation_options={'gradient_tol': 1.})
    opt, other = row['optimizations']
    assert opt['steps'] == 0 and opt['evaluations'] == 1 and other is None
    np.testing.assert_allclose(row['preparation_fragments'], [0., .01], atol=1.e-11)
    assert abs(row['interaction']-ref['interaction']) < 1.e-10


@pytest.mark.parametrize('bad,match', [
    (dict(relaxed='relax'), 'keyword'), (dict(relaxed=[None]), 'per fragment'),
    (dict(relaxed=-1.0), 'per fragment'), (dict(relaxed=np.array(1.)), 'per fragment'),
    (dict(relaxed=[np.inf, None]), 'finite'), (dict(relaxed=[np.full((2, 3), np.nan), None]), 'finite'),
    (dict(preparation_options={}), 'requires'),
    (dict(relaxed='optimize', preparation_options={'max_steps': 1.5}), 'positive'),
    (dict(relaxed='optimize', preparation_options={'gradient_tol': np.nan}), 'positive'),
    (dict(relaxed='optimize', preparation_options={'gradient_tol': False}), 'positive'),
    (dict(relaxed='optimize', preparation_options={'tolerance': 0}), 'unknown'),
    (dict(fragment_dm0=[None]), 'per fragment'),
    (dict(fragment_dm0=[np.ones((2, 2)), None]), 'symmetric'),
    (dict(fragment_dm0=[np.tril(np.ones((4, 4))), None]), 'symmetric'),
    (dict(fragment_dm0=[np.full((4, 4), np.nan), None]), 'symmetric'),
    (dict(fragment_mf=[1, None], fragment_dm0=[1, None]), 'either'),
])
def test_bad_input(small, bad, match):
    with pytest.raises(ValueError, match=match):
        eda(small, FRAGS, **bad)


def test_refuse_invalid_optimization(small):
    with pytest.raises(RuntimeError, match='optimization of fragment 0'):
        eda(small, FRAGS, relaxed='optimize', preparation_options={'max_steps': 1})
    with pytest.raises(NotImplementedError, match='maximum-overlap'):
        eda(small, FRAGS, relaxed='optimize', fragment_mf=[small, None])


def test_optimization_archive():
    from benchmarks import eda_preparation as bench
    rows = bench.read()
    records, slope = bench.check(rows)
    assert len(rows) == 141 and len(records) == 30
    assert all(r['indexed'] < 1.01e-12 for r in records)
    assert abs(slope-rows[bench.CONTROL+'-tight']['gradient'][2][0]) < 1.e-9
    assert abs(slope-rows[bench.CONTROL+'-VeryTightOpt']['gradient'][2][0]) > 2.e-5
    rows[bench.CONTROL+'-final']['energy'] += .1
    with pytest.raises(ValueError, match='inconsistent geometry'):
        bench.check(rows)


@pytest.mark.parametrize('key', ['spin-hf', 'hi-hf', 'li_nh3-hf'])
def test_preparation_native(key):
    from benchmarks import eda_preparation as bench
    *parts, row = bench.compare(key, bench.read())
    assert abs(row['error']) < 5.e-9
    for r in parts:
        assert abs(r['error']) < 5.e-9
        assert r['gradient'] < 3.e-6
        assert r['distance'] < 5.e-5
