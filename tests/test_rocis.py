"""High-spin ROCIS projections, optical invariants and ORCA cross-checks."""
import numpy as np
import pytest
from pyscf import fci, mcscf

from benchmarks.rocis import CASES, audit, peak, projection, reference
from electrolites import rocis, rohf_cis


@pytest.mark.parametrize('name', [k for k in CASES if k.startswith('mainset/')])
def test_def2_svp(name):
    row = CASES[name]
    r = audit(name)
    assert r['dimension'] == row['dimensions'][0]
    assert r['higher']['dimension'] == row['dimensions'][-1]
    assert r['scf_error'] < 1.e-8 and r['offset_error'] < 1.e-6
    assert r['ground_error'] < 1.e-7
    assert r['energy'] < 1.e-6 and r['higher']['error'] < 1.e-6
    assert r['residual'] < 1.e-10
    if name.endswith('-hs'):
        assert r['f_length'] < 3.e-6
    elif 'lower' in r:
        assert r['lower']['dimension'] == row['dimensions'][1]


@pytest.mark.parametrize('name', [k for k in CASES if k.startswith('classes1/') and
                                  'failure' not in CASES[k] or k.startswith('windows/') and
                                  len(CASES[k]['dimensions']) == 1 and CASES[k]['dimensions'][0] > 1])
def test_window_and_classes(name):
    r = audit(name)
    assert r['dimension'] == CASES[name]['dimensions'][0]
    assert max(r['energy'], r['ground_error']) < 1.e-6
    if not name.endswith('-gs'):
        assert r['f_length'] < 1.e-6


@pytest.mark.parametrize('name', [k for k in CASES if k.startswith('scalarset/')
                                  or k.endswith('-scalar')])
def test_scalar_subspace(name):
    mf = reference(name)
    classes = ('is', 'sa', 'ia')
    mat = rocis.matrices(mf, classes=classes)
    prior = rohf_cis.matrices(mf)
    lookup = {label[1:]: j for j, label in enumerate(mat['labels']) if j}
    order = [lookup[tuple(p)] for p in prior['pairs']]
    assert peak(mat['hamiltonian'][np.ix_(order, order)]-prior['a']) < 2.e-10
    assert peak(mat['hamiltonian'][0]) < 1.e-8
    r = audit(name)
    assert r['energy'] < 1.e-6
    assert r['orca_driver_difference'] > 1.e-6
    if 'f_velocity' in r:
        assert r['f_length'] < 3.e-6 and r['f_velocity'] < 3.e-6


@pytest.mark.parametrize('mol,change', [(m, change) for m in ('nh2', 'ch2', 'n', 'h3', 'h4')
                                        for change in (0, -1, 1)
                                        if not (change == 1 and m == 'n')
                                        and not (change == -1 and m in ('nh2', 'h3'))])
def test_full_space_projection(mol, change):
    r = projection(reference('pilot/'+mol+'-hs'), change)
    assert r['hamiltonian'] < 1.e-10 and r['spin'] < 1.e-12 and r['metric'] < 1.e-12
    if not change:
        assert r['transition_density'] < 1.e-11


@pytest.mark.parametrize('mol', ['nh', 'ch2', 'n', 'lih', 'be', 'b', 'beh'])
def test_open_shell_only(mol):
    name = 'limitsset/'+mol+'-open-gs'
    mf = reference(name)
    no = int(sum(mf.mo_occ == 2))
    s = mf.mol.spin
    win = (no, no+s-1, no, no+s-1)
    m = rocis.matrices(mf, spin_change=-1, orbwin=win)
    gaps = np.linalg.eigvalsh(m['hamiltonian'])
    # All doubly occupied orbitals are frozen. At M = S-1 the complete
    # CAS(s,s) also contains one component of the reference spin multiplet.
    cas = mcscf.CASCI(mf, s, (s-1, 1))
    h1, core = cas.get_h1eff(mf.mo_coeff)
    _, h = fci.direct_spin1.pspace(h1, cas.get_h2eff(mf.mo_coeff), s, (s-1, 1), np=s*s)
    values = np.linalg.eigvalsh(h)+core-mf.e_tot
    assert peak(np.sort(np.r_[0., gaps])-values) < 1.e-10
    assert audit(name)['lower']['error'] < 2.e-7


@pytest.mark.parametrize('mol', ['nh2', 'ch2'])
def test_rotation_and_density(mol):
    mf = reference('pilot/'+mol+'-hs')
    size = len(mf.mo_occ)
    rng = np.random.default_rng(94)
    rot = np.eye(size)
    for group in range(3):
        idx = np.flatnonzero(mf.mo_occ == group)
        rot[np.ix_(idx, idx)] = np.linalg.qr(rng.normal(size=(len(idx),)*2))[0]
    other = mf.copy()
    order = rng.permutation(size)
    other.mo_coeff = (mf.mo_coeff @ rot)[:, order]
    other.mo_occ = mf.mo_occ[order]
    other.mo_energy = None
    opts = dict(nroots=5, higher=4, multipoles=True, semiclassical=True, angular_points=26)
    original = rocis.analyze(mf, **opts)
    moved = rocis.analyze(other, origin=[1.2, -.8, .6], block_size=1, **opts)
    for key in ('energy', 'f_length', 'f_velocity', 'f_second_velocity', 'f_semiclassical'):
        assert peak(moved[key]-original[key]) < 1.e-10
    assert peak(moved['higher']['energy']-original['higher']['energy']) < 1.e-10
    assert peak(moved['transition_density'].trace(axis1=1, axis2=2)) < 1.e-12
    assert moved['metric_error'] < 1.e-12
    assert moved['ground_shift'] < -.005
    assert .9 < moved['reference_weight'] < 1.
    assert peak(moved['f_second_velocity']-moved['f_semiclassical']) < 1.e-7
    assert peak(moved['f_length']-rocis.analyze(mf, 5, classes=('is', 'sa', 'ia'))['f_length']) > 1.e-4


def test_multiplets():
    mf = reference('pilot/h4-hs')
    result = rocis.analyze(mf, lower=4, higher=1)
    assert result['multiplicity'] == 3
    assert result['lower']['multiplicity'] == 1 and result['higher']['multiplicity'] == 5
    # An excited high-spin determinant can have a lower singlet.
    assert result['lower']['energy'][0] < 0
    for change, label in ((-1, 'lower'), (1, 'higher')):
        side = result[label]
        h = rocis.matrices(mf, spin_change=change)['hamiltonian']
        x = side['coeff'].T
        assert peak(h @ x-x*(side['energy']+result['ground_shift'])) < 1.e-10
        assert 'f_length' not in side


def test_discrepancies():
    original = CASES['limitsset/h3-vel-hs']
    general = CASES['limitsset/h3-vel-gs']
    assert original['roots'] == general['roots']
    assert abs(original['f_length'][1]-general['f_length'][1]) > .02
    assert abs(original['f_velocity'][1]-general['f_velocity'][1]) < 1.e-8
    for root in (3, 4, 5, 6):
        row = CASES[f'sweep1/ch2-{root}-gs']
        assert row['last_residual'][1] > 1.e-5
    assert audit('limitsset/h3-vel-hs')['f_velocity'] < 1.e-6


@pytest.mark.parametrize('opts', [dict(nroots=0), dict(nroots=True), dict(nroots=23),
                                  dict(higher=9), dict(lower=1), dict(higher=-1), dict(lower=1.5),
                                  dict(block_size=False), dict(orbwin=(4, 4, 4, 4)),
                                  dict(orbwin=(0, -1, 0, 7)), dict(stationarity_tol=np.inf),
                                  dict(classes=['other']), dict(classes='ia'), dict(classes=[]),
                                  dict(classes=['ista']), dict(classes=['is'], higher=1),
                                  dict(semiclassical=True, angular_points=3), dict(multipoles=0),
                                  dict(origin=[0., np.nan, 0.])])
def test_invalid(opts):
    with pytest.raises(ValueError):
        rocis.analyze(reference('pilot/nh2-hs'), **opts)


def test_space_guards():
    mf = reference('pilot/ch2-hs')
    with pytest.raises(ValueError, match='spin_change'):
        rocis.matrices(mf, spin_change=2)
    with pytest.raises(ValueError, match='all SOMOs'):
        rocis.matrices(mf, spin_change=-1, orbwin=(0, 0, 0, -1))
    with pytest.raises(MemoryError):
        rocis.analyze(mf, max_memory=.01)
    with pytest.raises(ValueError, match='degenerate'):
        rocis.analyze(reference('limitsset/be-full-gs'))
    other = mf.copy()
    other.converged = False
    with pytest.raises(ValueError, match='converge'):
        rocis.analyze(other)


@pytest.mark.parametrize('s', [2, 3, 4])
def test_complete_lower_space(s):
    from pyscf import gto, scf
    # Only one double occupation and one empty orbital. Enumerate the
    # full fixed-M determinant space with independent particle filters.
    xyz = 'H 0 0 0; H 0 0 .77; H 1.4 0 .01; H -.54 1.42 .2; H -.334 -1.574 -.235; H .3 .1 -1.6'
    mol = gto.M(atom=';'.join(xyz.split(';')[:s+2]), basis='sto-3g', spin=s, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10, max_cycle=150)
    n = s+2
    dets = {int(a)+(int(b) << n) for a in fci.cistring.make_strings(range(n), s)
            for b in fci.cistring.make_strings(range(n), 2)
            if (a | b) & 1 and not ((a & b) >> (n-1))}
    m = rocis.matrices(mf, spin_change=-1, lower_space='complete')
    assert set(m['determinants']) == dets
    assert len(dets) == m['determinant_count']
    assert m['dimension'] == len(dets)-rocis.matrices(mf)['determinant_count']
    r = np.eye(n)
    r[1:s+1, 1:s+1] = np.linalg.qr(np.random.default_rng(7).normal(size=(s, s)))[0]
    rotated = mf.copy()
    rotated.mo_coeff = mf.mo_coeff @ r
    second = rocis.matrices(rotated, spin_change=-1, lower_space='complete')
    assert peak(np.linalg.eigvalsh(m['hamiltonian'])-np.linalg.eigvalsh(second['hamiltonian'])) < 1.e-10


def test_rotated_triplet():
    mf = reference('pilot/ch2-hs')
    rotated = mf.copy()
    r = np.eye(len(mf.mo_occ))
    r[3:5, 3:5] = np.array([[1., -1.], [1., 1.]])/np.sqrt(2)
    rotated.mo_coeff = mf.mo_coeff @ r
    for kind in ('complete', 'singles'):
        a, b = (rocis.analyze(m, 4, lower=5, lower_space=kind) for m in (mf, rotated))
        assert peak(a['energy']-b['energy']) < 1.e-10
        assert a['lower']['lower_space'] == kind
        diff = peak(a['lower']['energy']-b['lower']['energy'])
        if kind == 'complete':
            assert diff < 1.e-10 and a['lower']['dimension'] == 37
        else:
            assert diff > 1.e-4 and a['lower']['dimension'] == 25


def test_three_state_dipoles():
    mf = reference('minimalset/h3c-ia-hs')
    r = rocis.analyze(mf, classes=('ia', 'isa'), orbwin=(0, 0, 1, 2))
    assert r['dimension'] == 3
    c = mf.mo_coeff[:, :3]
    dip = c.T @ mf.mol.intor('int1e_r', comp=3) @ c
    g, x = r['ground_coeff'], r['coeff']
    # All excited CSFs have one electron in each orbital. Their shared
    # diagonal term reduces by orthogonality to r_00 - r_22.
    off = np.sqrt(2)*(g[0]*x[:, 1]+g[1]*x[:, 0])[:, None]*dip[:, 0, 2]
    diag = g[0]*x[:, :1]*(dip[:, 0, 0]-dip[:, 2, 2])
    assert peak(r['dipole']-off-diag) < 1.e-12
    assert peak(r['f_length']-CASES['minimalset/h3c-ia-hs']['f_length']) < 2.e-6
    assert peak(r['f_length']-CASES['minimalset/h3c-ia-gs']['f_length']) > .0014


def test_inconsistent_fit():
    mf = reference('pilot/nh2-hs').density_fit(only_dfj=True)
    with pytest.raises(NotImplementedError, match='consistent'):
        rocis.matrices(mf)
    with pytest.raises(ValueError, match='lower_space'):
        rocis.analyze(reference('pilot/ch2-hs'), lower=2, lower_space='other')
