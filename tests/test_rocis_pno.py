"""Independent densities, state spaces and core-PNO ROCIS controls."""
import json

import numpy as np
import pytest
from pyscf import ao2mo

from benchmarks.rocis_pno import DATA, compare, options, reference, solve
from electrolites import rocis, rocis_rixs, rocis_soc


DATASET = json.loads(DATA.read_text())
NH = 'series/nh2-hf-11'
PH = 'series/ph2-hf-11'
CH = 'series/ch2-hf-11'
N2 = 'survey/n2-0'
KS = 'series/hco-b3-11'
PNO = rocis.CorePNO
WINDOW = (0, 0, 0, -1)


def _mf(name=NH):
    return solve(reference(DATASET[name]['input']))


@pytest.mark.parametrize('name', sorted(k for k in DATASET if k.startswith('series/')))
def test_orca(name):
    row = DATASET[name]
    r = compare(_mf(name), row)
    assert r['energy'] < 1.e-5 and r.get('higher', 0.) < 1.e-5
    assert r['intensity'] < 4.e-5
    if 'cutoff' in row:
        assert r['retained'] == row['after']
        assert r['relative'] < 6.e-4


@pytest.mark.parametrize('name', ['edge1/nh2-hf-11', 'edge1/ph2-b3-7', 'edge1/hco-pbe0-11',
                                  'edge1/ch2-pbe0-11'])
def test_soc(name):
    r = compare(_mf(name), DATASET[name])
    assert r['soc_energy'] < 6.e-6 and r['soc_total'] < 3.e-5
    assert r['soc_intensity'] < 4.e-4


@pytest.mark.parametrize('name', [NH, PH, KS, 'edgeset/fe-L-11'])
def test_direct_pairs(name):
    mf = _mf(name)
    opts = options(DATASET[name])
    p = rocis.matrices(mf, block_size=2, **opts)['pno']
    c, occ = mf.mo_coeff, mf.mo_occ
    ci, cv = c[:, p['core']], c[:, p['virtual']]
    no, nv = ci.shape[1], cv.shape[1]
    g = ao2mo.general(mf.mol, (ci, cv, ci, cv), compact=False).reshape(no, nv, no, nv)
    dm = mf.make_rdm1()
    fc = mf.get_hcore()+mf.get_veff(mf.mol, dm).mean(axis=0)
    j, k = mf.get_jk(mf.mol, dm)
    fv = cv.T @ (mf.get_hcore()+j.sum(axis=0)-k.mean(axis=0)) @ cv
    eps = np.diag(fv)
    core = np.diag(ci.T @ fc @ ci)
    np.testing.assert_allclose(p['core_energies'], core, atol=1.e-10)
    d = np.zeros((nv, nv))
    for i in range(no):
        t = g[i, :, i, :]/(eps[:, None]+eps-2*core[i])
        d += (t @ t.T+t.T @ t)*2/no
    w, u = np.linalg.eigh(d)
    np.testing.assert_allclose(p['occupations'], w[::-1], atol=2.e-15, rtol=2.e-8)
    q = p['rotation']
    u = u[:, w > p['cutoff']]
    assert np.all(occ[list(p['core'])] == 2)
    np.testing.assert_allclose(q @ q.T, u @ u.T, atol=2.e-7)
    np.testing.assert_allclose(q.T @ fv @ q, np.diag(p['energies']), atol=1.e-9)
    assert p['discarded_weight'] == pytest.approx(w[w <= p['cutoff']].sum(), abs=2.e-15)


@pytest.mark.parametrize('name', [NH, PH, KS])
def test_projected_orbitals(name):
    mf = _mf(name)
    before = mf.mo_coeff.copy()
    opts = options(DATASET[name])
    a = rocis.analyze(mf, 6, higher=4, **opts)
    p = a['pno']
    orig = opts.pop('pno')
    v = p['virtual']
    target = mf.copy()
    target.mo_coeff = np.column_stack((before[:, :v[0]], before[:, v] @ p['rotation']))
    target.mo_occ = mf.mo_occ[:target.mo_coeff.shape[1]]
    target.mo_energy = np.r_[mf.mo_energy[:v[0]], p['energies']]
    b = rocis.analyze(target, 6, higher=4, **opts)
    paper = PNO(atoms=orig.atoms, cutoff=orig.cutoff*500., scale=1000.)
    other = rocis.analyze(mf, 6, higher=4, pno=paper, block_size=1, **opts)
    np.testing.assert_allclose(other['pno']['occupations'], p['occupations']*500., atol=1.e-15)
    for r in (b, other):
        for key in ('energy', 'f_length'):
            np.testing.assert_allclose(a[key], r[key], rtol=0., atol=2.e-9)
        np.testing.assert_allclose(a['higher']['energy'], r['higher']['energy'], atol=2.e-9, rtol=0.)
    np.testing.assert_array_equal(mf.mo_coeff, before)


@pytest.mark.parametrize('name', [NH, KS])
def test_full_space(name):
    opts = options(DATASET[name])
    sel = opts.pop('pno')
    mf = _mf(name)
    a = rocis.matrices(mf, **opts)
    assert 'pno' not in a
    p = PNO(atoms=sel.atoms, cutoff=0., virtual_fock='reference')
    b = rocis.matrices(mf, pno=p, **opts)
    np.testing.assert_allclose(a['hamiltonian'], b['hamiltonian'], atol=1.e-12)
    np.testing.assert_array_equal(b['pno']['slots'], b['pno']['virtual'])
    if name == KS:
        c = rocis.matrices(mf, pno=PNO(atoms=sel.atoms, cutoff=0.), **opts)
        assert max(abs(np.linalg.eigvalsh(a['hamiltonian'])-
                       np.linalg.eigvalsh(c['hamiltonian']))) > 1.e-5


def test_localized():
    mf = _mf(N2)
    with pytest.raises(ValueError, match='ambiguous'):
        rocis.matrices(mf, orbwin=WINDOW, pno=PNO(atoms=(0,)))
    trial = mf.copy()
    trial.mo_coeff = mf.mo_coeff.copy()
    trial.mo_coeff[:, :2] = mf.mo_coeff[:, :2] @ np.array([[.6, .8], [.8, -.6]])
    selections = []
    for model, atoms in ((mf, (0,)), (trial, (0,)), (mf, (1,)), (mf, (0, 1))):
        r = rocis.matrices(model, orbwin=(0, 1, 0, -1), pno=PNO(atoms=atoms, localize=True))
        p = r['pno']
        assert p['core'] == (0, 1)
        q = p['core_rotation']
        np.testing.assert_allclose(q.T @ q, np.eye(len(atoms)), atol=1.e-12)
        selections.append((p['occupations'], model.mo_coeff[:, p['core']] @ q))
    for w, _ in selections[1:3]:
        np.testing.assert_allclose(w, selections[0][0], atol=1.e-12)
    np.testing.assert_allclose(selections[0][1], selections[1][1], atol=1.e-12)
    np.testing.assert_allclose(np.hstack([selections[0][1], selections[2][1]]),
                               selections[3][1], atol=1.e-12)
    assert selections[3][0].sum() == pytest.approx(selections[0][0].sum())


def test_lower_and_two_windows():
    mf = _mf(CH)
    r = rocis_soc.analyze(mf, 5, lower=3, lower_space='core', orbwin=WINDOW,
                          pno=PNO(core=(0,)), soc_scale=0.)
    np.testing.assert_array_equal(r['sectors'][-1]['active'], r['sectors'][0]['active'])
    mf = _mf()
    r = rocis_rixs.analyze(mf, (0, 0, 2, 3, 0, 13), pno=PNO(atoms=(0,), cutoff=1.e-7))
    p = r['pno']
    np.testing.assert_array_equal(p['virtual'], np.arange(5, 14))
    assert 0 < p['retained'] < 9
    np.testing.assert_array_equal(r['sectors'][0]['active'], np.r_[0, 2, 3, 4, p['slots']])
    assert len(r['intermediate']) and len(r['inelastic'])


def test_threshold_and_variational_bound():
    mf = _mf()
    prev = None
    for cut in (0., 1.e-13, 1.e-9, 1.e-7):
        r = rocis.matrices(mf, orbwin=WINDOW, pno=PNO(core=(0,), cutoff=cut))
        w = np.linalg.eigvalsh(r['hamiltonian'])
        if prev is not None:
            assert len(w) <= len(prev) and np.min(w-prev[:len(w)]) > -1.e-9
        prev = w
    assert len(prev) < 15


@pytest.mark.parametrize('count', [2, 8, 38])
def test_virtual_union(count):
    mf = _mf('basis1/nh2-hf-11')
    virtual = np.flatnonzero(mf.mo_occ == 0)
    base = rocis.analyze(mf, 8, orbwin=WINDOW)
    r = rocis.analyze(mf, 8, orbwin=WINDOW, pno=PNO(core=(0,)))
    a = r['pno']
    p = PNO(core=(0,), include_virtual=virtual[:count])
    b = rocis.analyze(mf, 8, orbwin=WINDOW, pno=p)
    info = b['pno']
    q = info['rotation']
    y = np.column_stack((a['rotation'], np.eye(len(virtual))[:, :count]))
    np.testing.assert_allclose(q @ q.T @ y, y, atol=2.e-9)
    assert info['retained'] == np.linalg.matrix_rank(y, tol=1.e-9)
    assert info['pno_rank'] == a['retained']
    assert 0. <= info['discarded_weight'] <= a['discarded_weight']
    if count >= 8:
        assert max(abs(base['energy_ev']-r['energy_ev'])) > 8.
        assert max(abs(base['energy_ev']-b['energy_ev'])) < .07
    if count == len(virtual):
        np.testing.assert_allclose(base['energy'], b['energy'], rtol=0., atol=1.e-11)


def test_virtual_guards_and_manual_only():
    mf = _mf()
    with pytest.raises(ValueError, match='include_virtual'):
        PNO(core=(0,), include_virtual=(6, 6))
    for i in (0, 4, 12):
        with pytest.raises(ValueError, match='include_virtual'):
            rocis.matrices(mf, orbwin=(0, 0, 0, 9), pno=PNO(core=(0,), include_virtual=(i,)))
    p = PNO(core=(0,), include_virtual=(6, 9), cutoff=1.)
    info = rocis.matrices(mf, orbwin=WINDOW, pno=p)['pno']
    assert info['pno_rank'] == 0 and info['retained'] == 2
    q = info['rotation']
    np.testing.assert_allclose(q @ q.T, np.diag(np.isin(info['virtual'], (6, 9))), atol=1.e-12)


@pytest.mark.parametrize('kwargs', [{}, dict(atoms=(), core=(0,)), dict(atoms=(0, 0)),
                                    dict(core=(1.,)), dict(core=()), dict(atoms=[True]),
                                    dict(core=0), dict(core=[-1]), dict(atoms=(0,), cutoff=-1),
                                    dict(atoms=(0,), cutoff=np.nan), dict(atoms=(0,), scale=0),
                                    dict(atoms=(0,), scale=np.inf), dict(core=(1,), localize=True),
                                    dict(core=[0], virtual_fock='ks')])
def test_choice_guards(kwargs):
    with pytest.raises(ValueError):
        PNO(**kwargs)


@pytest.mark.parametrize('sel,exc', [(True, ValueError), (PNO(core=(4,)), ValueError),
                                    (PNO(core=(5,)), ValueError), (PNO(core=(54,)), ValueError),
                                    (PNO(atoms=(4,)), ValueError), (PNO(atoms=(1,)), NotImplementedError),
                                    (PNO(core=(0,), cutoff=1.), ValueError)])
def test_invalid_selection(sel, exc):
    with pytest.raises(exc):
        rocis.matrices(_mf(), pno=sel, orbwin=WINDOW)


def test_workspace_and_empty_window():
    with pytest.raises(MemoryError, match='PNO'):
        rocis.matrices(_mf(), pno=PNO(core=(0,)), max_memory=.01)
    with pytest.raises(ValueError, match='virtual'):
        rocis.matrices(_mf(), pno=PNO(core=(0,)), orbwin=(0, 0, 0, 4))
