"""Spin-orbit ROCIS on reference CSFs: determinants, limits, symmetry, g values, ORCA."""
from dataclasses import replace
import json

import numpy as np
import pytest
from pyscf import fci, gto, scf
from pyscf.data import nist

from benchmarks.gs_rocis_soc import DATA, compare
from electrolites import csf_rohf, gs_rocis, gs_rocis_soc, qdpt, rocis_soc, somf
from electrolites.isc.soc import SpinState, soc_matrix

STR = fci.cistring
STORED = json.loads(DATA.read_text())
CH2 = 'C 0 0 .1; H 0 .99 -.35; H 0 -.99 -.35'
ROT = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
ROT *= np.linalg.det(ROT)


def peak(x):
    return float(abs(np.asarray(x)).max())


def solve(atom, spin, csf, charge=0, basis='sto-3g', rotation=None, start=None,
          converge=True):
    mol = gto.M(atom=atom, spin=spin, charge=charge, basis=basis, verbose=0)
    if rotation is not None:
        mol = mol.set_geom_(mol.atom_coords() @ rotation.T, unit='Bohr', inplace=False)
    mf = scf.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
    if not converge:
        return mf, dict(csf=csf, mo_coeff=mf.mo_coeff, grad=0.)
    c = None if start is None else csf_rohf.fragment_orbitals(mf, start)
    return mf, csf_rohf.scf(mf, csf, mo_coeff=c, conv_tol_grad=1.e-8)


@pytest.fixture(scope='module')
def refs():
    return {'ch2': solve(CH2, 2, '+-'), 'ch2t': solve(CH2, 2, '++'),
            'ch': solve('C 0 0 0; H 0 .3 1.1', 3, '++-'), 'chm': solve('C 0 0 0; H 0 .3 1.1', 3, '+-+'),
            'h2o': solve('O 0 0 0; H 0 .76 .59; H .1 -.76 .59', 0, '', converge=False),
            'ch2q': solve(CH2, 4, '+++-', converge=False),
            'be2': solve('Be 0 0 0; Be 0 .2 2.6', 4, '++--', start=[(0, 2), (1, 2)])}


def states(mf, ref, result, **kw):
    """PySCF CI vectors of the spin-free roots in all orbitals of the window."""
    out = []
    for change, block in result['sectors'].items():
        m = gs_rocis.matrices(mf, ref, spin_change=change, **kw)
        n, two_s = len(m['active']), m['multiplicity']-1
        electrons = m['determinants'][0].bit_count()
        ne = (electrons+two_s)//2, (electrons-two_s)//2
        ci = np.zeros((len(block['coeff']), *(STR.num_strings(n, k) for k in ne)))
        for det, row in zip(m['determinants'], m['transform'] @ block['coeff'].T):
            ci[:, STR.str2addr(n, ne[0], det % (1 << n)), STR.str2addr(n, ne[1], det >> n)] = row
        out += [SpinState(two_s/2, v, ne, n) for v in ci]
    return out


@pytest.mark.parametrize('name,lower,space', [
    ('h2o', 0, 'published'), ('ch2', 0, 'published'), ('ch2', 0, 'complete'), ('ch', 0, 'published'), ('ch', 0, 'complete'),
    ('chm', 0, 'couplings'), ('be2', 0, 'published'), ('ch2t', 5, 'published'),
    ('ch2q', 6, 'published'), ('ch2q', 6, 'complete')])
def test_determinants(refs, name, lower, space):
    """SOC, dipole and angular momentum of every M pair from explicit spin lowering."""
    mf, ref = refs[name]
    r = gs_rocis_soc.analyze(mf, ref, 7, higher=6, lower=lower, space=space, magnetic=True,
                             complete_multiplets=True)
    c, n = ref['mo_coeff'], ref['mo_coeff'].shape[1]
    nc = (mf.mol.nelectron-len(ref['csf']))//2
    occ = np.array([2.]*nc+[1.]*len(ref['csf'])+[0.]*(n-nc-len(ref['csf'])))
    z = c.T @ somf.somf_integrals(mf.mol, (c*occ) @ c.T, 'exact') @ c
    st = states(mf, ref, r, space=space)
    h = np.block([[soc_matrix(a, b, z)/nist.HARTREE2WAVENUMBER for b in st] for a in st])
    assert peak(h) > 1.e-6
    assert peak(h-r['soc']) < 1.e-12
    point = r['magnetic'].origin
    with mf.mol.with_common_orig(point):
        pos = c.T @ mf.mol.intor_symmetric('int1e_r', comp=3) @ c
        ang = -1j*(c.T @ mf.mol.intor('int1e_cg_irxp', comp=3, hermi=2) @ c)
    dip, orb = np.zeros((2, *r['dipoles'].shape), dtype=complex)
    for i, (a, s, m) in enumerate(r['labels']):
        for j, (b, t, k) in enumerate(r['labels']):
            if (s, m) == (t, k):
                _, x, ne = st[a].components[int(s-m)]
                _, y, _ = st[b].components[int(s-m)]
                dm = fci.direct_spin1.trans_rdm1(x, y, n, ne).T
                orb[:, i, j] = np.einsum('kpq,pq->k', ang, dm)
                dip[:, i, j] = -np.einsum('kpq,pq->k', pos, dm-np.diag(occ)*(i == j))
    u = r['vectors']
    assert peak(u.conj().T @ dip @ u-r['dipoles']) < 1.e-11
    assert peak(orb-r['magnetic'].orbital) < 1.e-11
    # The CAS route uses the same states but its own transition densities.
    for x, e in zip(st, r['root_energy']):
        x.energy = e
    q = qdpt.state_interaction(st, z)
    assert peak(q.soc-r['soc']) < 1.e-12
    assert peak(q.levels_cm-r['levels_cm']) < 1.e-6
    assert peak(q.spin-r['magnetic'].spin) < 1.e-14
    if len(ref['csf']) % 2:
        g, axes = r['magnetic'].kramers_g()
        q = replace(q, mol=mf.mol, active=c, core=c[:, :0])
        assert peak(np.sort(g)**2-np.sort(q.kramers_g()[0])**2) < 1.e-9
        # Skip a pair close to the next one, where the field also acts in second order.
        for axis, value in zip(axes.T, g) if g[0] > 1. else ():
            scan = r['magnetic'].field_scan([1.], [.5*axis])
            gap = (scan.levels_eh[0, 1]-scan.levels_eh[0, 0])*nist.HARTREE2J/nist.BOHR_MAGNETON
            assert gap/.5 == pytest.approx(value, abs=1.e-5)


@pytest.mark.parametrize('lower', [0, 5])
def test_high_spin_limit(refs, lower):
    mf, ref = refs['ch2t']
    kw = dict(higher=4, lower=lower, soc_scale=30., temperature=5.)
    old, new = rocis_soc.analyze(mf, 6, **kw), gs_rocis_soc.analyze(mf, ref, 6, **kw)
    for key in ('energies', 'populations', 'ground_energy', 'spin_free', 'reference_weight',
                'ground_shift'):
        assert peak(new[key]-old[key]) < 1.e-8
    a, b = (rocis_soc.group_lines(x, tol_ev=1.e-5) for x in (new, old))
    assert peak(a['f_length']-b['f_length']) < 1.e-7


SIH2 = 'Si 0 0 0; H 0 1.1 1.05; H 0 -1.1 1.05'


def test_l_edge():
    mf, ref = solve(SIH2, 2, '++')
    old = rocis_soc.l_edge(mf, (2, 4), higher=5)
    new = gs_rocis_soc.l_edge(mf, ref, (2, 4), higher=5)
    for key in ('energies', 'l2_hole', 'l3_hole', 'core_hole', 'core_spinor_energy'):
        assert peak(new[key]-old[key]) < 1.e-7
    mf, ref = solve(SIH2, 2, '+-')
    full = [gs_rocis_soc.l_edge(mf, ref, (2, 4), higher=12, soc_scale=x) for x in (1., 0.)]
    dark, free = full[1], gs_rocis.analyze(mf, ref, orbwin=(2, 4, 7, 10))
    assert dark['f_length'].sum() == pytest.approx(free['f_length'].sum(), abs=1.e-10)
    # Mixing redistributes the strength of the singlets over the two edges.
    assert full[0]['f_length'].sum() == pytest.approx(dark['f_length'].sum(), rel=3.e-3)
    assert peak(full[0]['core_hole'][1:]-1.) < 1.e-4
    lines = gs_rocis_soc.group_lines(full[0])
    for key in ('l2_hole', 'l3_hole'):
        assert lines['f_length'] @ lines[key] > .2*lines['f_length'].sum()


def _time_reversal(labels):
    """Unitary part of T on |root, S, M>: (-1)^(S-M) |S, -M>."""
    u = np.zeros((len(labels),)*2)
    index = {x: k for k, x in enumerate(labels)}
    for k, (i, s, m) in enumerate(labels):
        u[index[i, s, -m], k] = (-1)**round(s-m)
    return u


@pytest.mark.parametrize('name,lower', [('ch2', 0), ('ch', 0), ('ch2q', 4)])
def test_symmetry(refs, name, lower):
    mf, ref = refs[name]
    kw = dict(higher=6, lower=lower, soc_scale=20., complete_multiplets=True, magnetic=True)
    r = gs_rocis_soc.analyze(mf, ref, 6, **kw)
    h, t = r['hamiltonian'], _time_reversal(r['labels'])
    assert peak(h-h.conj().T) < 1.e-13
    assert peak(t @ h.conj() @ t.T-h) < 1.e-12
    for op in (r['magnetic'].spin, r['magnetic'].orbital):
        assert peak(t @ op.conj() @ t.T+op) < 1.e-12
    if name == 'ch':
        assert peak(np.diff(r['energies'])[::2]) < 1.e-11
        assert min(np.diff(r['energies'])[1::2]) > 1.e-7
    # The trace of SOC vanishes and mixing conserves the summed squared dipoles.
    assert abs(r['energies'].sum()-r['spin_free'].sum()) < 1.e-11
    dark = gs_rocis_soc.analyze(mf, ref, 6, **dict(kw, soc_scale=0.))
    norms = [(abs(x['dipoles'])**2).sum() for x in (r, dark)]
    assert norms[0] == pytest.approx(norms[1], rel=1.e-10)
    # Signs of the orbitals change the phases of the spin blocks separately.
    signs = np.random.default_rng(1).choice([-1., 1.], ref['mo_coeff'].shape[1])
    b = gs_rocis_soc.analyze(mf, (ref['csf'], ref['mo_coeff']*signs), 6, **kw)
    assert peak(b['energies']-r['energies']) < 1.e-11


@pytest.mark.parametrize('atom,spin,csf', [
    (CH2, 2, '+-'), ('B 0 0 0; H 0 0 1.5; H 0 1.6 .2', 3, '++-')])
def test_rotation(atom, spin, csf):
    a, b = (gs_rocis_soc.analyze(*solve(atom, spin, csf, rotation=x), 6, higher=6, soc_scale=20.,
                                 magnetic=True) for x in (None, ROT))
    assert peak(a['energies']-b['energies']) < 1.e-8
    f = [gs_rocis_soc.group_lines(x, tol_ev=1.e-4)['f_length'] for x in (a, b)]
    assert peak(f[0]-f[1]) < 1.e-6
    if spin % 2:
        (ga, xa), (gb, xb) = (x['magnetic'].kramers_g() for x in (a, b))
        assert peak(ga-gb) < 1.e-5
        ta, tb = ((x*g**2) @ x.T for g, x in ((ga, xa), (gb, xb)))
        assert peak(ROT @ ta @ ROT.T-tb) < 1.e-4


def test_zero_coupling(refs):
    for name in ('ch2', 'ch'):
        mf, ref = refs[name]
        free = gs_rocis.analyze(mf, ref, 6, higher=6)
        r = gs_rocis_soc.analyze(mf, ref, 6, higher=6, soc_scale=0., magnetic=True)
        levels = np.r_[0., free['energy']], free['higher']['energy']
        s = (r['sectors'][0]['multiplicity'], r['sectors'][1]['multiplicity'])
        assert peak(np.sort(np.r_[np.repeat(levels[0], s[0]), np.repeat(levels[1], s[1])])
                    - r['energies']) < 1.e-11
        assert r['f_length'].sum() == pytest.approx(free['f_length'].sum(), abs=1.e-10)
        assert r['ground_energy'] == pytest.approx(free['ground_energy'], abs=1.e-10)
        if name == 'ch':
            assert peak(r['magnetic'].kramers_g()[0]-nist.G_ELECTRON) < 1.e-10
        # First order of the SOC energies vanishes for real spin-free states.
        e = [gs_rocis_soc.analyze(mf, ref, 6, higher=6, soc_scale=x)['energies'] for x in (1., 2.)]
        shift = [x[0]-r['energies'][0] for x in e]
        assert shift[0] < 0 and shift[1]/shift[0] == pytest.approx(4., rel=1.e-2)


def test_shifts_and_initial(refs):
    mf, ref = refs['ch2']
    a = gs_rocis_soc.analyze(mf, ref, 4, higher=3)
    b = gs_rocis_soc.analyze(mf, ref, 4, higher=3, shifts=(.1, 0.))
    triplet = np.array([s for _, s, _ in a['labels']]) == 1
    assert peak(abs(b['soc'])-abs(a['soc'])) < 1.e-12
    assert peak(b['spin_free']-a['spin_free']-.1*triplet) < 1.e-12
    # The complete space contains the triplet of the reference configuration.
    c = gs_rocis_soc.analyze(mf, ref, 4, higher=3, space='complete')
    assert c['root_energy'].min() < 0 and c['populations'].size == 3


def test_invalid(refs):
    mf, ref = refs['ch2']
    for kw in (dict(lower=1), dict(method='other'), dict(shifts=.1), dict(shifts=(np.nan, 0.)),
               dict(shifts=(.1, 0.)), dict(magnetic=1), dict(initial=0), dict(soc_scale=-1.),
               dict(resolve_core=True), dict(temperature=np.inf)):
        with pytest.raises(ValueError):
            gs_rocis_soc.analyze(mf, ref, 3, **kw)
    with pytest.raises(ValueError):
        gs_rocis_soc.analyze(*refs['ch'], 3, lower=1)               # S = 1/2 has no S-1
    with pytest.raises(ValueError):
        gs_rocis_soc.l_edge(mf, ref, (0, 1))
    with pytest.raises(MemoryError):
        gs_rocis_soc.analyze(mf, ref, 3, higher=2, max_memory=1.e-3)


@pytest.mark.parametrize('name', ['ch2_core', 'ch_nosa_1e', 'gehm_hi', 'hsen_lo', 'hsen_hi',
                                  'hsen_lo_is_ia', 'vf_is', 'ge2_hi_1e'])
def test_orca(name):
    """ORCA moves the S+1 and S-1 roots by E(CSF)-E(high spin). The couplings agree."""
    row = compare(name, STORED)
    assert row['ours'] > .5*row['shift'] > 1.e-2
    assert max(row['spin_free'], row['shifted'], row['orca']) < 2.e-8 < .1*row['soc_effect']


@pytest.mark.parametrize('name,bound', [('ge2t_lo_ista_ia_1e', 1.e-6), ('geh_s', 5.e-7)])
def test_orca_differences(name, bound):
    """The spin-free roots agree, the couplings differ. Ours equal the determinants above."""
    row = compare(name, STORED)
    assert row['spin_free'] < 1.e-8 and row['orca'] > bound
    other = dict(ge2t_lo_ista_ia_1e='ge2t_lo_ista_is_1e', geh_s='geh_s_1e')[name]
    assert compare(other, STORED)['orca'] < 1.e-8
