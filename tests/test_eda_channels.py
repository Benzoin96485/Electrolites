"""Population and invariance tests for EDA stages and NOCV subspaces."""
from dataclasses import replace
import json

import numpy as np
import pytest
from pyscf import gto, scf
from scipy.linalg import sqrtm

from electrolites import eda_channels as flow
from electrolites import eda_nocv as eda


TRIMER = 'Li 0 0 0; H .03 .1 2; H 1.86 -.1 -.85; H 0 .2 2.76; H 2.51 0 -1.22'
PARTS = [[0], [1, 3], [2, 4]]


def adduct(atoms=TRIMER, cp=True, order=(0, 1, 2), device=False):
    mol = gto.M(atom=atoms, charge=1, basis='6-31g', verbose=0, parse_arg=False)
    mf = scf.RHF(mol)
    if device:
        mf = mf.to_gpu()
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-9
    mf.kernel()
    return eda.eda(mf, [PARTS[i] for i in order], charges=[int(i == 0) for i in order],
                   counterpoise=cp)


@pytest.fixture(scope='module', params=[False, True])
def trimer(request):
    return adduct(cp=request.param)


def count(res, kind, d):
    s = res['mol'].intor('int1e_ovlp')
    x = sqrtm(s)
    diag = np.diag(d @ s) if kind == 'mulliken' else np.diag(x @ d @ x)
    atoms = res['mol'].aoslice_by_atom()
    return np.array([sum(diag[slice(*atoms[a, 2:])].sum() for a in f['atoms'])
                     for f in res['fragments']])


@pytest.mark.parametrize('kind', ['lowdin', 'mulliken'])
def test_stages(trimer, kind):
    r = flow.analyze(trimer, kind)
    assert r.fragments == ((0,), (1, 3), (2, 4))
    col = r.channels['total']
    np.testing.assert_array_equal(col.formal, [2., 2., 2.])
    for field in ('promolecule', 'orthogonal', 'adduct'):
        dm = trimer['dm_'+field].sum(axis=0)
        np.testing.assert_allclose(getattr(col, field), count(trimer, kind, dm), atol=1.e-12)
    for stage in ('pauli', 'orbital'):
        target = count(trimer, kind, eda.deformation_density(trimer, kind=stage))
        np.testing.assert_allclose(getattr(col, stage), target, atol=1.e-12)
    assert abs(r.charges.sum()-1.) < 1.e-12
    assert abs(r.deformation.sum()) < 1.e-12
    np.testing.assert_allclose(col.assignment+col.deformation, r.gain, atol=1.e-12)
    if kind == 'mulliken' and not trimer['counterpoise']:
        np.testing.assert_allclose(col.assignment, 0., atol=1.e-12)
    else:
        assert abs(col.assignment).max() > 1.e-7
    assert col.correlation is None
    assert abs(col.unresolved).max() < 4.e-6
    assert abs(sum(g.energy for g in col.groups)+trimer['pair_residual']
               - trimer['orbital_ts']) < 1.e-14
    for g in col.groups:
        assert abs(g.change.sum()) < 1.e-12
        assert abs(g.accumulation.sum()-g.occupations.sum()) < 1.e-12
        assert abs(g.depletion.sum()-g.occupations.sum()) < 1.e-12
        assert abs(g.energy-g.kinetic-g.potential) < 1.e-14
        dm = flow.subspace_density(trimer, g)
        np.testing.assert_allclose(dm, sum(eda.deformation_density(trimer, pair=i)
                                          for i in g.indices), atol=1.e-13)
        np.testing.assert_allclose(g.change, count(trimer, kind, dm), atol=2.e-13)


def test_covariance(trimer):
    mol = trimer['mol']
    x = mol.atom_coords(unit='Angstrom')
    u = np.array([[.6, -.8, 0.], [0., 0., -1.], [.8, .6, 0.]])
    atoms = [(mol.atom_symbol(i), y) for i, y in enumerate(x@u + [.4, 2., .1])]
    order = [2, 0, 1]
    other = adduct(atoms, cp=trimer['counterpoise'], order=order)
    for method in ('lowdin', 'mulliken'):
        a, b = (flow.analyze(t, method) for t in (trimer, other))
        np.testing.assert_allclose(a.charges[order], b.charges, atol=2.e-8)
        for x, y in zip(a.channels['total'].groups, b.channels['total'].groups, strict=True):
            np.testing.assert_allclose(x.change[order], y.change, atol=2.e-8)


def test_linear_subspace_invariance():
    from benchmarks.eda_multifragment import calculation, mean_field
    res = calculation(mean_field('linear', 'HF'), 'linear', False, True)
    r = flow.analyze(res)
    group = next(g for g in r.channels['total'].groups if len(g.indices) == 2)
    assert group.occupations[0]-group.occupations[1] < 1.e-10
    dd = flow.subspace_density(res, group)
    i = list(group.indices)
    block = res['nocv']['total']
    raw = eda.deformation_density(res, pair=i[0])
    for which, u in [('minus', [[.6, -.8], [.8, .6]]), ('plus', [[0, 1], [-1, 0]])]:
        block[which][:, i] = block[which][:, i] @ u
    assert abs(raw-eda.deformation_density(res, pair=i[0])).max() > 1.e-6
    rr = flow.analyze(res)
    other = next(g for g in rr.channels['total'].groups if g.indices == group.indices)
    np.testing.assert_allclose(group.change, other.change, atol=1.e-10)
    np.testing.assert_allclose(dd, flow.subspace_density(res, other), atol=1.e-10)
    assert abs(r.gain[1]-r.gain[2]) < 1.e-10


def test_ranges_and_invalid(trimer):
    assert list(flow._ranges(np.array([.95, .9, .85, .2]), .075)) == [(0, 2), (2, 3), (3, 4)]
    assert list(flow._ranges(np.array([.5, .5]), 0.)) == [(0, 2)]
    for bad in (-1, np.inf, True, np.nan, '1'):
        with pytest.raises(ValueError, match='nonnegative'):
            flow.analyze(trimer, degeneracy_tol=bad)
    with pytest.raises(ValueError, match='populations'):
        flow.analyze(trimer, 'atomic')
    group, = flow.analyze(trimer, degeneracy_tol=3.).channels['total'].groups
    with pytest.raises(ValueError, match='mismatch'):
        flow.subspace_density(trimer, replace(group, occupations=group.occupations+.1))
    with pytest.raises(ValueError, match='subspace'):
        flow.subspace_density(trimer, 0)


def test_signed_fragments():
    mol = gto.M(atom='H 0 0 0; H .2 0 .71; He 2 0 0', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run()
    cases = [flow.analyze(eda.eda(mf, [[0], [1], [2]], spins=s)) for s in
             ([1, -1, 0], [-1, 1, 0])]
    a, b = cases[0].channels.values()
    np.testing.assert_array_equal(a.formal, [1, 0, 1])
    np.testing.assert_array_equal(b.formal, [0, 1, 1])
    other = cases[1].channels
    for x, y in [(a, other['beta']), (b, other['alpha'])]:
        np.testing.assert_allclose(x.deformation, y.deformation, atol=1.e-11)
        np.testing.assert_allclose(x.orbital, y.orbital, atol=1.e-11)
    np.testing.assert_allclose(cases[0].deformation, cases[1].deformation, atol=1.e-11)


def test_empty_pairs():
    mol = gto.M(atom='He 0 0 0; He 0 0 10', basis='sto-3g', verbose=0)
    res = eda.eda(scf.RHF(mol).run(), [[0], [1]])
    r = flow.analyze(res)
    assert r.channels['total'].groups == ()
    np.testing.assert_allclose(r.deformation, 0., atol=1.e-12)


@pytest.mark.parametrize('counterpoise', [True, False])
def test_mp2(counterpoise):
    from test_eda_dh import AUX, SYSTEMS, reference
    _, frags, spins = SYSTEMS['h6']
    mf = reference('h6')
    res = eda.eda(mf, frags, spins=spins, double_hybrid='B2PLYP', mp2_density='relaxed',
                  ri_auxbasis=AUX, counterpoise=counterpoise)
    for method in ('mulliken', 'lowdin'):
        r = flow.analyze(res, method)
        corr = count(res, method, eda.deformation_density(res, kind='mp2'))
        np.testing.assert_allclose(r.channels['total'].correlation, corr, atol=1.e-12)
        dm = eda.deformation_density(res, kind='double_hybrid')
        np.testing.assert_allclose(r.deformation, count(res, method, dm), atol=1.e-12)
        np.testing.assert_allclose(r.gain, r.deformation+r.channels['total'].assignment
                                   + r.channels['total'].mp2_fragments, atol=1.e-12)


def test_native():
    from benchmarks.eda_multifragment import ARCHIVE, check
    data = json.loads(ARCHIVE.read_text())
    rows = check(data)
    assert len(data['cases']) == 72 and len(rows) == 12
    for n in ('gd', 'mn'):
        for cp in ('0', '1'):
            h = rows[f'{n}-HF-{cp}']
            assert abs(h['midpoint']['gap']) < 1.e-9
            assert .00055 < abs(h['simpson']['gap']) < .00125
            assert abs(h['boole']['gap']/h['simpson']['gap']-7/15) < 3.e-6
            for k in ('simpson', 'boole'):
                assert abs(h[k]['residual']) < 8.e-9
                assert abs(h[k]['other']) > 1.e-4
                assert h[k]['pair_residual'] < .01
                assert h[k]['alpha_change'] == 0.
                assert h[k]['pair_change'] >= .2
    assert max(abs(r['residual']) for r in data['nh2'].values()) < 2.e-9
    k = 'aqua-PBE0-0'
    assert len(data['refined']) == 24
    base = data['cases'][k]['terms']['interaction']
    assert data['refined'][k+'-scf']['terms']['interaction'] == base
    assert abs(data['refined'][k+'-grid']['terms']['interaction']-base-18.7292e-6) < 1.e-10
    control = data['refined'].pop(k+'-grid')
    with pytest.raises(ValueError, match='controls'):
        check(data)
    data['refined'][k+'-grid'] = control
    data['cases']['linear-HF-0']['terms']['interaction'] += .001
    with pytest.raises(ValueError, match='energy'):
        check(data)
