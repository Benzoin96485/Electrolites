"""Point-group detection, irrep-blocked SCF, CI root selection and labels.

References: PySCF's own symmetric SCF and CASSCF, full diagonalization of
the active Hamiltonian, constructed geometries and ORCA 7.0.0 fixtures.
"""
import numpy as np
import pytest
from pyscf import dft, fci, gto, mcscf, scf
from scipy.spatial.transform import Rotation

from benchmarks import symmetry_orca as orca
from electrolites import qdpt, symmetry

WATER = 'O 0 0 0; H 0 -.757 .587; H 0 .757 .587'
CLS = dict(RHF=scf.hf.RHF, UHF=scf.uhf.UHF, ROHF=scf.rohf.ROHF,
           RKS=dft.rks.RKS, UKS=dft.uks.UKS, ROKS=dft.roks.ROKS)


def ring(n, r, z=0., phase=0.):
    a = 2 * np.pi * np.arange(n) / n + phase
    return np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)]


def pm(*v):
    return np.array([v, [-x for x in v]], dtype=float)


G = (1 + 5**.5) / 2
ICO = np.vstack([np.roll([0, s, t * G], k) for k in range(3) for s in (1, -1) for t in (1, -1)])
ZERO = np.zeros((1, 3))
ZOO = {
    'C1': (1, 'C1', 'OHFN', [ZERO, [[1, 0, 0]], [[0, 1.2, .1]], [[.3, .2, 1.5]]]),
    'Ci': (2, 'Ci', 'CHF', [pm(.5, .3, .2), pm(1.3, -.4, .8), pm(1., 1.4, -.3)]),
    'Cs': (2, 'Cs', 'OHF', [ZERO, [[1, 0, 0]], [[0, 1.4, 0]]]),
    'C2': (2, 'C2', 'OH', [pm(.7, 0, 0), [[.9, .8, .5], [-.9, -.8, .5]]]),
    'C2h': (4, 'C2h', 'CF', [pm(.6, .1, 0), pm(1.2, 1.2, 0)]),
    'C3': (3, 'C1', 'NHF', [[[0, 0, .3]], ring(3, .94), ring(3, 1.8, .8, .3)]),
    'C3v': (6, 'Cs', 'NH', [[[0, 0, .3]], ring(3, .94)]),
    'D3': (6, 'C2', 'CN', [ZERO, np.vstack([ring(3, 1.5, .8, .2), ring(3, 1.5, -.8, -.2)])]),
    'D3h': (12, 'C2v', 'BF', [ZERO, ring(3, 1.3)]),
    'D3d': (12, 'C2h', 'CH', [pm(0, 0, .76), np.vstack([ring(3, 1.02, 1.16),
                                                      ring(3, 1.02, -1.16, np.pi)])]),
    'S6': (6, 'Ci', 'CFH', [pm(0, 0, .76), np.vstack([ring(3, 1.2, 1.16), -ring(3, 1.2, 1.16)]),
                            np.vstack([ring(3, 2., 1.6, .4), -ring(3, 2., 1.6, .4)])]),
    'D4d': (16, 'D2', 'S', [np.vstack([ring(4, 2.3, .5), ring(4, 2.3, -.5, np.pi / 4)])]),
    'D6h': (24, 'D2h', 'CH', [ring(6, 1.39), ring(6, 2.48)]),
    'Td': (24, 'D2', 'CH', [ZERO, .63 * np.array([[1, 1, 1], [-1, -1, 1], [1, -1, -1],
                                                 [-1, 1, -1]])]),
    'Oh': (48, 'D2h', 'SF', [ZERO, 1.56 * np.vstack([np.eye(3), -np.eye(3)])]),
    'Ih': (120, 'D2h', 'B', [.9 * ICO]),
    'Dooh': (np.inf, 'D2h', 'N', [pm(0, 0, .55)]),
    'Coov': (np.inf, 'C2v', 'CO', [ZERO, [[0, 0, 1.13]]]),
}


def molecule(symbols, shells, rotation=np.eye(3), shift=0., noise=None):
    """Coordinates in bohr so that thresholds have a direct meaning."""
    atoms = [s for s, x in zip(symbols, shells, strict=True) for _ in range(len(x))]
    x = np.vstack(shells) / .529177210903 @ rotation.T + shift
    if noise is not None:
        x = x + noise[:len(x)]
    return gto.M(atom=list(zip(atoms, x, strict=True)), unit='Bohr', basis='sto-3g',
                 spin=None, verbose=0)


@pytest.mark.parametrize('name', ZOO)
def test_point_group_with_noise_and_rotation(name):
    order, sub, symbols, shells = ZOO[name]
    rng = np.random.default_rng(len(name) + int(min(order, 999)))
    noise = rng.normal(size=(20, 3))
    noise *= 1e-3 / np.linalg.norm(noise, axis=1)[:, None]
    exact = molecule(symbols, shells)
    r = symmetry.symmetrize(molecule(symbols, shells, Rotation.random(
        random_state=order if order < 999 else 1).as_matrix(), 2., noise), 2e-3)
    assert (r.point_group, r.order, r.subgroup) == (name, order, sub)
    assert r.max_displacement <= 2e-3
    # Projection onto the symmetric geometry cannot increase the noise much,
    # and the result has this group at a threshold of 1e-9.
    d = [np.linalg.norm(x[:, None] - x, axis=2) for x in
         (exact.atom_coords(), r.mol.atom_coords())]
    assert abs(d[0] - d[1]).max() < 2.1e-3
    again = symmetry.symmetrize(r.mol, 1e-9)
    assert (again.point_group, again.order) == (name, order)
    s = r.mol.intor('int1e_ovlp')
    c = np.hstack(r.mol.symm_orb)
    ids = np.repeat(r.mol.irrep_id, [x.shape[1] for x in r.mol.symm_orb])
    assert c.shape == s.shape
    assert abs((c.T @ s @ c)[ids[:, None] != ids]).max(initial=0) < 1e-10


def test_threshold_and_equivalence():
    _, _, symbols, shells = ZOO['Td']
    noise = np.zeros((5, 3))
    noise[1] = 3e-3, 0, 0
    mol = molecule(symbols, shells, noise=noise)
    low, high = (symmetry.symmetrize(mol, t) for t in (1e-4, 1e-2))
    assert (low.point_group, high.point_group) == ('Cs', 'Td')
    assert high.max_displacement < 3e-3
    assert [len(c) for c in high.equivalent_atoms] == [1, 4]
    # The basis set of one hydrogen breaks the symmetry of the electrons.
    mol = gto.M(atom='O 0 0 0; H1 0 -.757 .587; H2 0 .757 .587', verbose=0,
                basis={'O': 'sto-3g', 'H1': 'sto-3g', 'H2': '6-31g'})
    assert symmetry.symmetrize(mol).point_group == 'Cs'
    with pytest.raises(ValueError, match='not a subgroup'):
        symmetry.symmetrize(mol, subgroup='C2v')
    with pytest.raises(ValueError, match='threshold'):
        symmetry.symmetrize(mol, 0.)


@pytest.mark.parametrize('kind,spin,charge,xc,occ,df', [
    ('RHF', 0, 0, None, None, True), ('RHF', 0, 0, None, {'A2': 2}, False),
    ('UHF', 1, 1, None, {'B2': (1, 0)}, False), ('ROHF', 1, 1, None, {'A1': (3, 2)}, False),
    ('ROHF', 2, 0, None, None, False), ('RKS', 0, 0, 'pbe0', None, False),
    ('UKS', 1, 1, 'b3lyp', {'B1': (1, 1)}, False), ('ROKS', 1, 1, 'pbe', None, True)])
def test_scf_against_pyscf(kind, spin, charge, xc, occ, df):
    mol = symmetry.symmetrize(gto.M(atom=WATER, basis='cc-pvdz', spin=spin, charge=charge,
                                    verbose=0), frame='standard').mol
    ref = getattr(dft if xc else scf, kind)(mol)
    mf = CLS[kind](mol)
    for m in (ref, mf):
        m.conv_tol = 1e-11
        if xc:
            m.xc, m.grids.level = xc, 1
    if df:
        ref, mf = ref.density_fit(), mf.density_fit()
    ref.irrep_nelec = occ or {}
    ref.kernel()
    mf = symmetry.adapt(mf, occ)
    mf.kernel()
    assert mf.converged and ref.converged
    assert abs(mf.e_tot - ref.e_tot) < 1e-9
    assert mf.get_irrep_nelec() == ref.get_irrep_nelec()
    assert mf.get_wfnsym() == ref.get_wfnsym()
    assert abs(mf.get_grad(mf.mo_coeff, mf.mo_occ)).max() < 1e-5
    assert mf.check_symmetry() < 1e-9
    # Stationary for the plain class as well, where no block is discarded.
    plain = mf.undo_symmetry()
    fock = plain.get_fock(dm=plain.make_rdm1())
    assert abs(plain.get_grad(mf.mo_coeff, mf.mo_occ, fock)).max() < 1e-5
    back = symmetry.to_cpu(mf)
    assert type(back).__name__ == type(ref).__name__
    assert abs(back.energy_tot() - mf.e_tot) < 1e-9


def test_scf_input_errors():
    mol = symmetry.symmetrize(gto.M(atom=WATER, basis='sto-3g', verbose=0)).mol
    with pytest.raises(ValueError, match='symmetrize'):
        symmetry.adapt(scf.RHF(gto.M(atom=WATER, verbose=0)))
    with pytest.raises(ValueError, match='even'):
        symmetry.adapt(scf.hf.RHF(mol), {'A1': 3}).kernel()
    with pytest.raises(ValueError, match='alpha'):
        symmetry.adapt(scf.rohf.ROHF(mol), {'A1': (2, 3)}).kernel()
    mf = scf.hf.RHF(mol)
    h = mf.get_hcore() + 1e-3 * mol.intor('int1e_r')[1]       # field along y
    mf.get_hcore = lambda *args: h
    with pytest.raises(ValueError, match='breaks C2v'):
        symmetry.adapt(mf).kernel()


@pytest.fixture(scope='module')
def formaldehyde():
    r = symmetry.symmetrize(gto.M(atom=orca.H2CO, basis='6-31g', verbose=0))
    return r.mol, scf.RHF(r.mol).run(conv_tol=1e-12)


def test_ci_roots_against_full_diagonalization(formaldehyde):
    mol, mf = formaldehyde
    mc = mcscf.CASCI(mf, 5, 6)
    h1, ecore = mc.get_h1eff()
    h2 = mc.get_h2eff()
    ids = symmetry.orbital_irreps(mol, mf.mo_coeff[:, mc.ncore:mc.ncore + 5])
    blocks, exact = [], []
    for mult in (1, 3, 5):
        ne = (3 + (mult - 1) // 2, 3 - (mult - 1) // 2)
        n = fci.cistring.num_strings(5, ne[0]) * fci.cistring.num_strings(5, ne[1])
        w, v = np.linalg.eigh(fci.direct_spin1.pspace(h1, h2, 5, ne, np=n)[1])
        found = {}
        for e, c in zip(w, v.T):
            if abs(fci.spin_op.spin_square0(c, 5, ne)[1] - mult) > 1e-5:
                continue
            p = symmetry.ci_weights(c, 5, ne, ids)
            assert p.max() > 1 - 1e-8
            found.setdefault(int(p.argmax()), []).append(e + ecore)
        for ir in range(4):
            # The CSF count is exact, so every root of the sector is found.
            assert len(found.get(ir, [])) == symmetry._n_configurations(5, 6, ids, ir, mult - 1)
            k = min(3, len(found.get(ir, [])))
            if k:
                blocks.append((mult, symmetry.irrep_names(mol, [ir])[0], k))
                exact += found[ir][:k]
    mc = symmetry.set_roots(mc, blocks)
    for fs in mc.fcisolver.fcisolvers:
        fs.conv_tol = 1e-12
    mc.verbose = 0
    mc.kernel()
    np.testing.assert_allclose(mc.e_states, exact, rtol=0, atol=1e-9)
    want = [(m, i) for m, i, k in blocks for _ in range(k)]
    assert [(round(t['multiplicity']), t['irrep']) for t in symmetry.ci_labels(mc)] == want


def test_root_input_errors(formaldehyde):
    def mc():
        return mcscf.CASCI(formaldehyde[1], 3, 4)
    for blocks, text in (([(2, 'A1', 1)], 'multiplicity'), ([(1, 'Ag', 1)], 'irrep'),
                         ([(1, 'A1', 99)], 'exist'), ([], 'at least'),
                         ([(1, 'A1', 1), (1, 0, 1)], 'more than one')):
        with pytest.raises(ValueError, match=text):
            symmetry.set_roots(mc(), blocks)
    with pytest.raises(ValueError, match='weights'):
        symmetry.set_roots(mc(), [(1, 'A1', 2)], weights=[1., 1.])


def test_orientation_and_qdpt_labels(formaldehyde):
    base = formaldehyde[0]
    ref = None
    for k, orient in ((0, True), (3, True), (3, False)):
        x = base.atom_coords() @ Rotation.random(random_state=k).as_matrix().T + k
        mol = gto.M(atom=[(base.atom_symbol(i), v) for i, v in enumerate(x)], unit='Bohr',
                    basis='6-31g', verbose=0)
        mol = symmetry.symmetrize(mol, frame='standard', orient=orient).mol
        mf = symmetry.adapt(scf.hf.RHF(mol))
        mf.conv_tol = 1e-12
        mf.kernel()
        mc = symmetry.set_roots(mcscf.CASCI(symmetry.to_cpu(mf), 3, 4),
                                [(1, 'A1', 2), (1, 'A2', 1), (3, 'A2', 1)])
        mc.verbose = 0
        mc.kernel()
        new = np.r_[mf.e_tot, mc.e_states], symmetry.orbital_labels(mol, mf.mo_coeff)[:12]
        ref = ref or new
        np.testing.assert_allclose(new[0], ref[0], rtol=0, atol=1e-9)
        assert new[1] == ref[1]
    res = qdpt.casci(symmetry.to_cpu(mf), 3, 4, {0: 1, 1: 1}, method='1e')
    roots, levels = symmetry.qdpt_labels(res)
    assert roots == ['1-A1', '3-A2']
    # <S0|H_SO|T> transforms as A1 x A2 = A2, the irrep of L_z: only T_z mixes.
    mixing = sorted(d['1-A1'] for d in levels)
    assert mixing[1] < 1e-20 < 1e-9 < mixing[2]
    np.testing.assert_allclose([sum(d.values()) for d in levels], 1., atol=1e-12)


@pytest.mark.parametrize('name', ['h2co', 'h2o', 'c2h6', 'cas_h2co'])
def test_orca_fixtures(name):
    import json
    ref = json.loads(orca.DATA.read_text())[name]
    if name in orca.SCF:
        r, mf = orca.run_scf(name, False)
        assert r.point_group == ref['point_group']
        assert abs(mf.e_tot - ref['energy']) < 2e-9
        assert orca.distance_error(r.mol.atom_coords(), ref['coords']) < 5e-8
        got = sorted((t[1], t[3]) for t in mf.orbital_table() if t[2] > 0)
        want = sorted((c, e) for _, e, c in ref['orbitals'])
        assert [g[0] for g in got] == [w[0] for w in want]
        np.testing.assert_allclose([g[1] for g in got], [w[1] for w in want], rtol=0, atol=2e-6)
    else:
        mc = orca.run_cas(name, False)
        assert abs(mc.e_tot - ref['energy']) < 5e-9
        np.testing.assert_allclose(mc.e_states, ref['roots'], rtol=0, atol=1e-6)
