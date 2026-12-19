"""SOC spin tensors, core-hole projectors, thermal lines and executable controls."""
import json

import numpy as np
import pytest
from pyscf.data import nist

from benchmarks.rocis import _solve_scf, peak, reference
from benchmarks.rocis_soc import DATA, audit, projection
from electrolites import rocis, rocis_soc, somf

CASES = json.loads(DATA.read_text())


def _mf(name):
    deck = CASES[name]['input']
    return _solve_scf(deck.split('* xyz ')[1], deck.split()[2])


@pytest.mark.parametrize('name,n,higher,lower,kw', [
    ('nh2', 2, 1, 0, {}), ('h3', 3, 1, 0, {}), ('ch2', 2, 1, 2, {}),
    ('ch2', 2, 1, 2, dict(lower_space='complete')),
    ('ch2', 2, 1, 2, dict(lower_space='core', orbwin=(0, 0, 0, -1))),
    ('h4', 2, 1, 2, dict(initial=1)),
])
def test_operators(name, n, higher, lower, kw):
    check = projection(reference('pilot/'+name+'-hs'), n, higher, lower, **kw)
    assert check['soc'] < 1.e-12
    assert max(check['dipole'], check['levels']) < 1.e-11


@pytest.mark.parametrize('name', ['ch2', 'nh2'])
def test_zero_limit(name):
    mf = reference('pilot/'+name+'-hs')
    opts = dict(nroots=4, higher=3, lower=3 if name == 'ch2' else 0)
    ref = rocis.analyze(mf, **opts)
    soc = rocis_soc.analyze(mf, soc_scale=0., **opts)
    m = mf.mol.spin+1
    assert not soc['soc'].any() and soc['somf_device'] is None
    assert peak(soc['populations']-1/m) < 1.e-12
    assert peak(soc['energies']-np.sort(soc['spin_free'])) < 1.e-12
    assert abs(soc['ground_energy']-ref['ground_energy']) < 1.e-12
    grid = np.linspace(0., 30., 1000)
    assert peak(rocis.spectrum(ref, grid)-rocis_soc.spectrum(soc, grid)) < 1.e-11
    assert peak(soc['weights'].sum(axis=0)-1.) < 1.e-12
    mult = np.bincount([i for i, _, _ in soc['labels']])
    assert peak(soc['weights'].sum(axis=1)-mult) < 1.e-12


def test_thermal_and_symmetry():
    mf = reference('pilot/ch2-hs')
    opts = dict(nroots=4, higher=3, lower=3, soc_scale=20., lower_space='complete')
    r = rocis_soc.analyze(mf, temperature=3., **opts)
    levels = r['energies']
    expected = np.exp((levels[0]-levels[:3])*nist.HARTREE2J/(3*nist.BOLTZMANN))
    assert peak(r['populations']-expected/expected.sum()) < 1.e-12
    assert peak(r['f_length']-r['populations'][r['initial']]*r['f_unweighted']) < 1.e-13
    assert peak(r['dipoles']-r['dipoles'].conj().transpose(0, 2, 1)) < 1.e-12
    assert peak(r['hamiltonian'] @ r['vectors']-r['vectors']*levels) < 1.e-10
    assert peak(r['soc']-r['soc'].conj().T) < 1.e-12
    s = np.array([s for _, s, _ in r['labels']])
    assert not np.any(r['soc'][abs(s[:, None]-s) > 1])
    assert peak(r['soc'][abs(s[:, None]-s) == 1]) > 1.e-5
    grouped = rocis_soc.group_lines(r)
    assert abs(grouped['f_length'].sum()-r['f_length'].sum()) < 1.e-12
    assert len(np.unique(grouped['initial'])) == 3
    with pytest.raises(ValueError):
        rocis_soc.group_lines(r, tol_ev=0)
    zero = rocis_soc.analyze(mf, temperature=0., **opts)
    assert peak(zero['populations']-[1., 0., 0.]) < 1.e-12


@pytest.mark.parametrize('atom', ['na', 'mg', 'al', 'zn'])
@pytest.mark.parametrize('method', ['1e', 'exact'])
def test_single_hole(atom, method):
    mf = _mf(f'single/{atom}-{method}-hs')
    end, = np.flatnonzero(mf.mo_occ == 1)
    r = rocis_soc.l_edge(mf, (2, 4), acceptor_stop=end, method=method, temperature=0.)
    # p^5 with a closed s shell. The 2p operator is zeta L.S and the
    # missing electron reverses the sign of each one-electron shift.
    c = mf.mo_coeff[:, 2:5]
    xyz = c.T @ somf.somf_integrals(mf.mol, mf.make_rdm1(), method) @ c
    zeta = np.linalg.norm(xyz)/np.sqrt(6)
    assert peak(r['core_spinor_energy']-zeta*np.array([-1]*2+[.5]*4)) < 1.e-9
    assert peak(r['energies'][2:]-r['spin_free'][2]+r['core_spinor_energy'][::-1]) < 1.e-9
    assert peak(r['l3_hole']-[0, 0, 1, 1, 1, 1, 0, 0]) < 1.e-9
    assert peak(r['l2_hole']-[0, 0, 0, 0, 0, 0, 1, 1]) < 1.e-9
    assert peak(r['populations']-.5) < 1.e-12
    lines = r['f_length']/r['energy']
    l3 = r['final'] < 6
    assert abs(lines[l3].sum()/lines[~l3].sum()-2) < 1.e-7
    grouped = rocis_soc.group_lines(r, tol_ev=1.e-6)
    assert peak(grouped['l3_hole']-[1., 0.]) < 1.e-9
    assert peak(grouped['l2_hole']-[0., 1.]) < 1.e-9
    assert np.array_equal(grouped['final'], [2, 6])
    assert np.array_equal(grouped['final_last'], [5, 7])
    assert peak(grouped['f_length']-[r['f_length'][idx].sum() for idx in (l3, ~l3)]) < 1.e-12
    for mode in ('hs', 'gs'):
        name = f'single/{atom}-{method}-{mode}'
        v = audit(name, CASES[name])
        assert v['energy'] < 2.e-7 and v['strength'] < 3.e-7


@pytest.mark.parametrize('atom', ['fe', 'mn'])
def test_open_d_shell(atom):
    mf = _mf(f'metals/{atom}-d16-hs')
    # 2p -> 3d only, with one electron removed from a doubly occupied
    # donor. At M=3/2 the complete set has no two-electron core holes.
    win = (2, 4, 0, 13)
    mat = rocis.matrices(mf, spin_change=-1, lower_space='core', orbwin=win)
    assert mat['dimension'] == 150
    assert mat['determinant_count'] == 165
    for d in mat['determinants']:
        assert (d & 7).bit_count()+((d >> 8) & 7).bit_count() == 5
    opts = dict(acceptor_stop=13, lower=10)
    r = rocis_soc.l_edge(mf, (2, 4), **opts)
    assert len(r['energies']) == 136
    assert peak(r['core_hole']-r['l2_hole']-r['l3_hole']) < 1.e-10
    assert abs(r['core_hole'].sum()-130) < 1.e-9
    rotated = mf.copy()
    rng = np.random.default_rng(77)
    rot = np.eye(mf.mol.nao)
    for start, n in [(2, 3), (9, 5)]:
        rot[start:start+n, start:start+n] = np.linalg.qr(rng.normal(size=(n, n)))[0]
    rotated.mo_coeff = mf.mo_coeff @ rot
    b = rocis_soc.l_edge(rotated, (2, 4), origin=[.2, 2., -.7], block_size=1, **opts)
    assert peak(b['energies']-r['energies']) < 1.e-9
    starts = np.r_[0, 1+np.flatnonzero(np.diff(r['energies']) > 1.e-8)]
    for key in ('l2_hole', 'l3_hole', 'core_hole'):
        assert peak(np.add.reduceat(r[key]-b[key], starts)) < 1.e-8
    grid = np.linspace(r['energy_ev'].min()-2., r['energy_ev'].max()+2., 301)
    assert peak(rocis_soc.spectrum(r, grid)-rocis_soc.spectrum(b, grid)) < 1.e-8


@pytest.mark.parametrize('name', [k for k in CASES if k.startswith('pilot/') and
                                  k.split('/')[1].split('-')[0] in ('ch2', 'h2op', 'nh2', 'na')])
def test_pilot(name):
    v = audit(name, CASES[name])
    assert v['dimensions'] == CASES[name]['dimensions']
    assert v['energy'] < 1.e-6 and v['shift'] < 1.e-7
    assert max(v['residual'], v['metric']) < 1.e-10
    if name.endswith('-hs'):
        assert v['strength'] < 2.e-6


@pytest.mark.parametrize('name', [k for k in CASES if k.startswith('metals/') and
                                  ('-d' in k or '/p-' in k or '/alf-' in k)])
def test_core_controls(name):
    v = audit(name, CASES[name])
    assert v['energy'] < 1.e-6 and v['shift'] < 1.e-7
    if name.endswith('-hs'):
        assert v['strength'] < 1.e-6


def test_thermal_strengths_discrepancy():
    h = 'valence/h3-higher-hs'
    g = 'valence/h3-higher-gs'
    assert peak(np.subtract(CASES[h]['levels'], CASES[g]['levels'])) < 1.e-7
    assert audit(h, CASES[h])['strength'] < 2.e-6
    assert audit(g, CASES[g])['strength'] > .02


def test_core_intensity_discrepancy():
    h = 'core/zn-exact-hs'
    g = 'core/zn-exact-gs'
    assert peak(np.subtract(CASES[h]['levels'], CASES[g]['levels'])) < 1.e-7
    assert abs(sum(CASES[h]['f_length'])-sum(CASES[g]['f_length'])) < 1.e-8
    assert audit(g, CASES[g])['strength'] < 1.e-7
    assert audit(h, CASES[h])['strength'] > 1.e-5


def test_atomic_multiplet():
    name = 'follow/fe-full22-gs'
    v = audit(name, CASES[name])
    assert v['spin_free'] < 1.e-7
    assert v['widest_group'] == [120, 127]
    assert v['projected_width'] < 1.e-9
    assert v['orca_width'] > 2.e-5


@pytest.mark.parametrize('kw', [
    dict(soc_scale=-1), dict(soc_scale=np.nan), dict(temperature=-1), dict(temperature=True),
    dict(temperature=np.inf), dict(method='bad'), dict(somf_device='tpu'), dict(initial=0),
    dict(initial=1), dict(initial=True), dict(initial=100), dict(max_memory=.001),
    dict(resolve_core=True), dict(resolve_core=1), dict(nroots=False), dict(lower=1),
    dict(higher=-1), dict(origin=[0., 0., np.inf]),
])
def test_invalid(kw):
    with pytest.raises((ValueError, MemoryError)):
        rocis_soc.analyze(reference('pilot/nh2-hs'), **kw)


def test_boundaries():
    mf = _mf('single/na-exact-hs')
    for core in ((2, 3), (2, 3, 4), (3, 5), (-1, 4), (2., 4)):
        with pytest.raises(ValueError):
            rocis_soc.l_edge(mf, core)
    with pytest.raises(ValueError, match='acceptors'):
        rocis_soc.l_edge(mf, (2, 4), acceptor_stop=4)
    with pytest.raises(ValueError, match='degenerate'):
        rocis_soc.l_edge(mf, (2, 4), nroots=2, acceptor_stop=5)
    with pytest.raises(ValueError, match='isolated'):
        rocis_soc.analyze(reference('pilot/h4-hs'), nroots=2, lower=2)
    with pytest.raises(ValueError, match='core lower'):
        rocis_soc.analyze(reference('pilot/ch2-hs'), lower=1, lower_space='core')
    with pytest.raises(MemoryError):
        rocis_soc.analyze(mf, higher=3, max_memory=.1)
