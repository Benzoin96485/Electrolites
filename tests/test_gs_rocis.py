"""ROCIS on reference CSFs: determinants, limits, rotations, intensities, ORCA roots."""
import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, mcscf, scf, tdscf

from benchmarks.gs_rocis import RUNS, compare
from electrolites import csf_rohf, gs_rocis, rocis

CH2 = 'C 0 0 .1; H 0 .99 -.35; H 0 -.99 -.35'
CH = 'C 0 0 0; H 0 .3 1.1'
STR = fci.cistring


@pytest.fixture(scope='module')
def refs():
    out = {}
    for name, atom, spin, csf in (
            ('ch2', CH2, 2, '+-'), ('ch2t', CH2, 2, '++'), ('ch', CH, 3, '++-'),
            ('chm', CH, 3, '+-+'),
            ('bh2', 'B 0 0 0; H 0 0 1.5; H 0 1.6 .2', 3, '++-'),
            ('be2', 'Be 0 0 0; Be 0 0 2.6', 4, '++--')):
        mol = gto.M(atom=atom, spin=spin, basis='sto-3g', verbose=0)
        mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
        start = csf_rohf.fragment_orbitals(mf, [(0, 2), (1, 2)]) if name == 'be2' else None
        out[name] = mf, csf_rohf.scf(mf, csf, mo_coeff=start, conv_tol_grad=1.e-8)
    return out


def vectors(mf, c, m):
    """CSFs as PySCF CI vectors of all orbitals."""
    n, two_s = c.shape[1], m['multiplicity']-1
    ne = (mf.mol.nelectron+two_s)//2, (mf.mol.nelectron-two_s)//2
    u = np.zeros((m['dimension'], *(STR.num_strings(n, k) for k in ne)))
    for det, row in zip(m['determinants'], m['transform']):
        u[:, STR.str2addr(n, ne[0], det % (1 << n)), STR.str2addr(n, ne[1], det >> n)] = row
    return u, ne


@pytest.mark.parametrize('name,change,space', [
    (n, k, s) for n in ('ch2', 'ch', 'chm', 'be2') for k in (0, 1) for s in gs_rocis.SPACES]
    + [('ch2t', -1, 'published'), ('ch2t', -1, 'complete')])
def test_full_ci(refs, name, change, space):
    """Each element, spin and overlap against FCI contractions without frozen orbitals."""
    mf, r = refs[name]
    c = r['mo_coeff']
    m = gs_rocis.matrices(mf, r, spin_change=change, space=space)
    u, ne = vectors(mf, c, m)
    n = c.shape[1]
    h = fci.direct_spin1.absorb_h1e(c.T @ mf.get_hcore() @ c, ao2mo.kernel(mf.mol, c), n, ne, .5)
    hu = np.array([fci.direct_spin1.contract_2e(h, v, n, ne) for v in u])
    x = u.reshape(len(u), -1)
    full = x @ hu.reshape(len(u), -1).T-(r['e_tot']-mf.energy_nuc())*np.eye(len(u))
    assert abs(full-m['hamiltonian']).max() < 1.e-10
    assert abs(x @ x.T-np.eye(len(u))).max() < 1.e-12
    s = (m['multiplicity']-1)/2
    for v in u:
        assert abs(fci.spin_op.contract_ss(v, n, ne)-s*(s+1)*v).max() < 1.e-12
    assert m['reference_energy'] == pytest.approx(r['e_tot'], abs=1.e-10)
    if not change:
        k = [j for j, label in enumerate(m['couplings']) if label.strip('20') == r['csf']
             and m['labels'][j][0] == 'ref']
        assert abs(m['hamiltonian'][k[0], k[0]]) < 1.e-10


@pytest.mark.parametrize('name', ['ch2', 'ch', 'chm'])
def test_transition_density(refs, name):
    mf, r = refs[name]
    c, n = r['mo_coeff'], r['mo_coeff'].shape[1]
    a = gs_rocis.analyze(mf, r)
    u, ne = vectors(mf, c, gs_rocis.matrices(mf, r))
    ground = np.tensordot(a['ground_coeff'], u, 1)
    dm = np.array([fci.direct_spin1.trans_rdm1(ground, np.tensordot(v, u, 1), n, ne).T
                   for v in a['coeff']])
    assert abs(dm-a['transition_density']).max() < 1.e-10
    dip = np.einsum('xpq,kpq->kx', c.T @ mf.mol.intor('int1e_r') @ c, dm)
    assert abs(2/3*a['energy']*(dip**2).sum(axis=1)-a['f_length']).max() < 1.e-10


def test_first_order_space(refs):
    """Single replacements of the reference lie inside the published space and the
    omitted couplings have no one-body transition density with the reference."""
    mf, r = refs['chm']
    small, large = (gs_rocis.matrices(mf, r, space=s) for s in ('published', 'couplings'))
    n = r['mo_coeff'].shape[1]
    u, ne = vectors(mf, r['mo_coeff'], large)
    v = vectors(mf, r['mo_coeff'], small)[0]
    ref = v[small['labels'].index(('ref',))]
    inside = np.array([any(abs(np.vdot(x, y)) > .99 for y in v) for x in u])
    assert inside.sum() == small['dimension'] < large['dimension']
    for x in u[~inside]:
        dm = fci.direct_spin1.trans_rdm1(ref, x, n, ne)
        assert abs(dm).max() < 1.e-12


def test_high_spin_limit(refs):
    mf, r = refs['ch2t']
    old = rocis.analyze(mf, lower=6, higher=4)
    new = gs_rocis.analyze(mf, r, lower=6, higher=4)
    for key in ('energy', 'f_length', 'f_velocity', 'ground_shift', 'reference_weight'):
        assert np.max(abs(new[key]-old[key])) < 1.e-8
    for key in ('higher', 'lower'):
        assert new[key]['dimension'] == old[key]['dimension']
        assert abs(new[key]['energy']-old[key]['energy']).max() < 1.e-8
    window = (0, 0, 3, 5)
    old, new = rocis.analyze(mf, orbwin=window), gs_rocis.analyze(mf, r, orbwin=window)
    assert abs(new['energy']-old['energy']).max() < 1.e-8
    full = [f(mf, *a, spin_change=-1, **{k: 'complete'})['hamiltonian']
            for f, a, k in ((rocis.matrices, (), 'lower_space'),
                            (gs_rocis.matrices, (r,), 'space'))]
    assert abs(np.subtract(*map(np.linalg.eigvalsh, full))).max() < 1.e-8


def test_closed_shell_limit():
    mf = scf.RHF(gto.M(atom='O 0 0 0; H 0 .76 .59; H 0 -.76 .59', basis='sto-3g', verbose=0))
    mf.run(conv_tol=1.e-13)
    a = gs_rocis.analyze(mf, ('', mf.mo_coeff), higher=10)
    for singlet, e in ((True, a['energy']), (False, a['higher']['energy'])):
        td = tdscf.TDA(mf).set(singlet=singlet, nstates=10, conv_tol=1.e-10)
        assert abs(np.sort(e)-np.sort(td.kernel()[0])).max() < 1.e-7
    assert a['ground_shift'] == pytest.approx(0., abs=1.e-10)


def test_separated_triplets():
    """Two distant carbon atoms: the couplings of two high-spin atoms are degenerate."""
    mol = gto.M(atom='C 0 0 0; C 0 0 30', spin=4, basis='sto-3g', verbose=0)
    mf = scf.ROHF(mol)
    atom = scf.ROHF(gto.M(atom='C 0 0 0', spin=2, basis='sto-3g', verbose=0)).run(conv_tol=1.e-12)
    # Keep the occupied orbitals of each atom: 1s, 2s closed, two 2p open, one 2p empty.
    c = np.zeros((10, 10))
    order = np.argsort(-atom.mo_occ, kind='stable')
    for k, (a, b) in enumerate([(0, 2), (2, 2), (4, 1)]):
        c[:5, 2*a:2*a+b] = atom.mo_coeff[:, order[a:a+b]]
        c[5:, 2*a+b:2*a+2*b] = atom.mo_coeff[:, order[a:a+b]]
    e = {s: gs_rocis.matrices(mf, (s, c), orbwin=(0, 0, 4, 7), classes=('is',))
         for s in ('++--', '++++')}
    assert e['++--']['reference_energy'] == pytest.approx(2*atom.e_tot, abs=1.e-8)
    assert e['++++']['reference_energy'] == pytest.approx(2*atom.e_tot, abs=1.e-8)
    low = [np.linalg.eigvalsh(x['hamiltonian'])[1:3] for x in e.values()]
    assert abs(low[0]-low[1]).max() < 1.e-7


@pytest.mark.parametrize('name', ['ch', 'bh2', 'be2'])
def test_rotation(refs, name):
    """'complete' does not change under rotations inside a shell, the published space does."""
    mf, r = refs[name]
    c = r['mo_coeff'].copy()
    rng = np.random.default_rng(5)
    for s in r['shells']:
        c[:, s] = c[:, s] @ np.linalg.qr(rng.normal(size=(s.stop-s.start,)*2))[0]
    change = {}
    for space in gs_rocis.SPACES:
        a, b = (np.linalg.eigvalsh(gs_rocis.matrices(mf, x, space=space)['hamiltonian'])
                for x in (r, (r['csf'], c)))
        change[space] = abs(a-b).max()
    assert change['complete'] < 1.e-10
    assert change['published'] > 1.e-5


def test_open_shell_casci(refs):
    """With all donors and acceptors open, 'complete' is CAS(s,s) of this spin."""
    mf, r = refs['be2']
    c, s = r['mo_coeff'], len(r['csf'])
    nc = mf.mol.nelectron//2-s//2
    cas = mcscf.CASCI(mf, s, (s//2, s//2))
    h1, core = cas.get_h1eff(c)
    solver = fci.addons.fix_spin_(fci.direct_spin1.FCI(), ss=0., shift=5.)
    e = solver.kernel(h1, cas.get_h2eff(c), s, (s//2, s//2), nroots=6, ecore=core, tol=1.e-12)[0]
    m = gs_rocis.matrices(mf, r, space='complete', orbwin=(nc, nc+s-1, nc, nc+s-1))
    assert m['dimension'] == 20                 # singlets of four electrons in four orbitals
    assert abs(np.linalg.eigvalsh(m['hamiltonian'])[:6]+r['e_tot']-e).max() < 1.e-8


def test_window_and_density_fitting(refs):
    mf, r = refs['ch']
    window = (1, 1, 2, 5)
    m = gs_rocis.matrices(mf, r)
    keep = [k for k, (name, *p) in enumerate(m['labels'])
            if name == 'ref' or (name in ('is', 'ia', 'ista') and p[0] == 1)]
    part = gs_rocis.matrices(mf, r, orbwin=window)
    assert abs(part['hamiltonian']-m['hamiltonian'][np.ix_(keep, keep)]).max() < 1.e-10
    fit = mf.copy().density_fit(auxbasis='def2-universal-jkfit')
    a, b = (gs_rocis.analyze(x, csf_rohf.scf(x, '++-', mo_coeff=r['mo_coeff']), 5)
            for x in (mf, fit))
    assert 1.e-9 < abs(a['energy']-b['energy']).max() < 1.e-3


@pytest.mark.parametrize('name', ['full-ch2_pm_core', 'full-ch2_pm_nosa', 'full-ch_ppm_core',
                                  'full-ch2_pm_hinosa', 'full-ch2_pm_sa', 'full-ch_ppm_sa',
                                  'full-noh_ppmm_sa', 'full-noh_ppmm_core'])
def test_orca(name):
    row = compare(name)
    assert row[0]['same_dimension'] and abs(row['scf']) < 1.e-8
    if name.endswith('_sa'):
        # ORCA has one exchange term twice. The matrix above equals full CI.
        assert row[0]['gaps'] > 1.e-2 and row[0]['gaps_doubled_exchange'] < 2.e-8
    else:
        assert row[0]['gaps'] < 2.e-8
    if 1 in row:
        assert row[1]['same_dimension'] and row[1]['gaps_with_offset'] < 2.e-8


def test_dimensions():
    """Published spaces of the stored runs, without matrices."""
    from benchmarks.gs_rocis import DATA
    from electrolites._gs_rocis_space import space
    for x in RUNS.values():
        ref = DATA['references'][x['reference']]
        signs = [1 if s == '+' else -1 for s in ref['csf']]
        electrons = gto.M(atom=ref['atom'], charge=ref['charge'], spin=ref['spin']).nelectron
        classes = [k for k in gs_rocis.CLASSES if 'Do_'+k not in x['off']]
        spec = space(signs, (electrons-len(signs))//2, len(ref['mo_coeff']), x['window'],
                     classes, 0, 1.e6, 'published')
        assert spec['ncsf'] == x['dimensions'][0]


def test_invalid(refs):
    mf, r = refs['ch2']
    for kw in (dict(space='other'), dict(classes='is'), dict(classes=('ss',)), dict(lower=1),
               dict(nroots=0), dict(space='complete', orbwin=(0, 0, 3, 6)),
               dict(orbwin=(3, 2, 3, 6))):
        with pytest.raises(ValueError):
            gs_rocis.analyze(mf, r, **kw)
    for bad in (None, ('+-',), dict(mo_coeff=r['mo_coeff'], grad=0.), dict(r, grad=1.),
                ('++-', r['mo_coeff']), ('20', r['mo_coeff'])):
        with pytest.raises(ValueError):
            gs_rocis.matrices(mf, bad)
    with pytest.raises(NotImplementedError):
        gs_rocis.matrices(scf.ROKS(mf.mol), r)
    with pytest.raises(MemoryError):
        gs_rocis.matrices(mf, r, max_memory=1.e-3)
