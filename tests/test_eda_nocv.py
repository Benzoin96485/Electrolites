"""EDA-NOCV (J03) against independent evaluations with plain PySCF."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

pytest.importorskip('pyscf')
from pyscf import dft, gto, scf  # noqa: E402

from electrolites import eda_nocv  # noqa: E402

WATER = [('O', (-1.551007, -.114520, 0.)), ('H', (-1.934259, .762503, 0.)),
         ('H', (-.599677, .040712, 0.)), ('O', (1.350625, .111469, 0.)),
         ('H', (1.680398, -.373741, -.758561)), ('H', (1.680398, -.373741, .758561))]
ETHANE = [('C', (.019664, -.034069, .009101)), ('H', (.039672, -.069395, 1.109620)),
          ('H', (1.063205, -.065727, -.341092)), ('H', (-.474230, -.953693, -.341621)),
          ('C', (-.703210, 1.217999, -.497874)), ('H', (-.723753, 1.252869, -1.598316)),
          ('H', (-1.746567, 1.250049, -.147169)), ('H', (-.208833, 2.137544, -.147653))]
W2 = [[0, 1, 2], [3, 4, 5]]
E2 = [[0, 1, 2, 3], [4, 5, 6, 7]]
TERMS = ('electrostatic', 'pauli', 'orbital', 'dispersion', 'numerical')


def mean_field(atom, xc='hf', basis='6-31g', unrestricted=False, df=False, level=1, **kw):
    mol = gto.M(atom=atom, basis=basis, verbose=0, **kw)
    if xc == 'hf':
        mf = (scf.UHF if unrestricted or mol.spin else scf.RHF)(mol)
    else:
        mf = (dft.UKS if unrestricted or mol.spin else dft.RKS)(mol, xc=xc)
        mf.grids.level = level
    if df:
        mf = mf.density_fit()
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-7
    return mf.run()


def ghost_energy(mf, atoms, charge=0, spin=0):
    """Counterpoise fragment energy with PySCF's own ghost atoms."""
    mol, atom, basis = mf.mol, [], {}
    for i in range(mol.natm):
        sym = mol.atom_symbol(i)
        label = sym if i in atoms else f'GHOST-{sym}'
        basis[label] = mol._basis[sym]
        atom.append((label, mol.atom_coord(i)))
    m = gto.M(atom=atom, basis=basis, unit='Bohr', charge=charge, spin=spin, verbose=0)
    new = scf.UHF(m)
    if hasattr(mf, 'xc'):
        new = dft.UKS(m, xc=mf.xc)
        new.grids.coords, new.grids.weights = mf.grids.coords, mf.grids.weights
    new.conv_tol = 1e-12
    return new.run().e_tot


def check_sums(res):
    assert abs(sum(res[t] for t in TERMS) - res['interaction']) < 1e-10
    assert abs(res['pair_residual']) < 1e-8
    assert abs(res['orbital'] - res['orbital_ts'] - res['quadrature_residual']) < 1e-12


@pytest.fixture(scope='module')
def water_hf():
    mf = mean_field(WATER)
    return mf, eda_nocv.eda(mf, W2)


@pytest.fixture(scope='module')
def ethane_pbe():
    mf = mean_field(ETHANE, 'pbe')
    return mf, eda_nocv.eda(mf, E2, spins=[1, -1])


def test_interaction_against_pyscf_ghosts(water_hf, ethane_pbe):
    mf, res = water_hf
    ref = mf.e_tot - sum(ghost_energy(mf, f) for f in W2)
    assert abs(res['interaction'] - ref) < 1e-8
    own = sum(mean_field([WATER[i] for i in f]).e_tot for f in W2)
    assert abs(res['interaction_uncorrected'] - (mf.e_tot - own)) < 1e-8
    assert res['bsse'] > 0
    assert abs(res['interaction_uncorrected'] + res['bsse'] - res['interaction']) < 1e-11
    mf, res = ethane_pbe
    ref = mf.e_tot - sum(ghost_energy(mf, f, spin=1) for f in E2)
    assert abs(res['interaction'] - ref) < 1e-8
    for r in (water_hf[1], res):
        check_sums(r)
        assert abs(r['numerical']) < 1e-8


def test_electrostatic_by_direct_integration(water_hf):
    """Nuclei, potentials on a grid of the other density, no J matrix."""
    mf, res = water_hf
    mol = mf.mol
    grids = dft.gen_grid.Grids(mol)
    grids.level = 5
    grids.build()
    ao = dft.numint.eval_ao(mol, grids.coords)
    # potential of fragment 0 at the grid points and at the nuclei of fragment 1
    dms = [f['mf'].make_rdm1() for f in res['fragments']]
    z, x = mol.atom_charges(), mol.atom_coords()

    def potential(dm, atoms, points):
        out = np.zeros(len(points))
        for i in atoms:
            out += z[i]/np.linalg.norm(points - x[i], axis=1)
        for p in range(0, len(points), 400):
            v = mol.intor('int1e_grids', grids=points[p:p+400])
            out[p:p+400] -= np.einsum('gij,ij->g', v, dm)
        return out
    rho = np.einsum('gi,ij,gj->g', ao, dms[1], ao)
    keep = rho*grids.weights > 1e-13
    value = -(rho*grids.weights)[keep] @ potential(dms[0], W2[0], grids.coords[keep])
    value += z[W2[1]] @ potential(dms[0], W2[0], x[W2[1]])
    assert abs(value - res['electrostatic']) < 2e-6
    assert abs(res['electrostatic_pairs'][0, 1] - res['electrostatic']) < 1e-14


@pytest.mark.parametrize('name', ['water', 'ethane'])
def test_pauli_from_orthogonalized_determinant(name, water_hf, ethane_pbe):
    mf, res = water_hf if name == 'water' else ethane_pbe
    s = mf.get_ovlp()
    ks = mf.to_uhf() if name == 'water' else mf.to_uks()
    blocks = [[], []]
    for f in res['fragments']:
        c, o = f['mf'].mo_coeff, f['mf'].mo_occ
        if o.ndim == 1:
            c, o = [c, c], [o > 0, o > 0]
        order = (0, 1) if f['spin'] >= 0 else (1, 0)
        for k, j in enumerate(order):
            blocks[k].append(c[j][:, o[j] > 0])
    # any orthogonalization gives the same determinant: Gram-Schmidt here
    dm = []
    for b in blocks:
        c = np.hstack(b)
        low = np.linalg.cholesky(c.T @ s @ c)
        c = np.linalg.solve(low, c.T).T
        dm.append(c @ c.T)
    dm = np.array(dm)
    e0 = ks.energy_tot(dm)
    esum = sum(f['energy'] for f in res['fragments'])
    assert abs(e0 - esum - res['electrostatic'] - res['pauli']) < 1e-8
    assert abs(mf.e_tot - e0 - res['orbital']) < 1e-8
    if name == 'ethane':
        # XC part of the superposed densities by the restricted-style integrator
        def exc(d):
            return ks._numint.nr_uks(mf.mol, ks.grids, 'pbe', d)[1]
        pro = [np.array([sum(c @ c.T for c in b) for b in blocks])]
        single = [np.array([blocks[k][i] @ blocks[k][i].T for k in (0, 1)]) for i in (0, 1)]
        assert abs(exc(pro[0]) - sum(map(exc, single)) - res['delta_xc0']) < 1e-9


def test_nocv_rules(water_hf, ethane_pbe):
    for mf, res in (water_hf, ethane_pbe):
        s = mf.get_ovlp()
        w, u = np.linalg.eigh(s)
        half = (u*np.sqrt(w)) @ u.T
        fac = 2 if 'total' in res['nocv'] else 1
        for k, n in enumerate(res['nocv'].values()):
            v = n['eigenvalues']
            assert abs(v).max() <= fac
            ddm = fac*(res['dm_adduct'] - res['dm_orthogonal'])[k]
            assert abs(np.sum(ddm*s)) < 1e-10                      # no charge transfer in total
            eig = np.linalg.eigvalsh(half @ ddm @ half)            # independent spectrum
            assert abs(np.sort(eig)[::-1][:len(v)] - v).max() < 1e-9
            assert abs(np.sort(eig)[:len(v)] + v).max() < 1e-9
            c = np.hstack([n['minus'], n['plus']])
            assert abs(c.T @ s @ c - np.eye(2*len(v))).max() < 1e-7
            back = sum(eda_nocv.deformation_density(res, p, name)
                       for p in range(len(v)) for name in [list(res['nocv'])[k]])
            assert abs(back - ddm).max() < 1e-8
    # rank: at most one pair per occupied orbital
    assert len(water_hf[1]['nocv']['total']['energies']) <= 10


def test_quadrature():
    """HF energies are quadratic in the density: every rule is exact."""
    mf = mean_field('Li 0 0 0; F 0 0 1.6', 'hf')
    for rule in ('midpoint', 'simpson', 'boole', 1):
        r = eda_nocv.eda(mf, [[0], [1]], charges=[1, -1], quadrature=rule)
        assert abs(r['quadrature_residual']) < 1e-9
    mf = mean_field('N 0 0 0; N 0 0 1.1', 'pbe')
    err = {rule: abs(eda_nocv.eda(mf, [[0], [1]], spins=[3, -3],
                                  quadrature=rule)['quadrature_residual'])
           for rule in ('midpoint', 'simpson', 'boole', 8)}
    assert err['midpoint'] > err['simpson'] > err['boole'] > err[8]
    assert err[8] < 1e-9


@pytest.mark.parametrize('xc, df', [('svwn', False), ('tpss', False), ('b3lyp', True),
                                    ('camb3lyp', False)])
def test_functionals(xc, df):
    mf = mean_field('Li 0 0 0; H 0 0 1.6', xc, basis='def2-svp' if df else '6-31g', df=df)
    res = eda_nocv.eda(mf, [[0], [1]], spins=[1, -1])
    check_sums(res)
    assert abs(res['numerical']) < 1e-8
    if not df:
        ref = mf.e_tot - sum(ghost_energy(mf, [i], spin=1) for i in (0, 1))
        assert abs(res['interaction'] - ref) < 1e-8
    # a closed-shell adduct does not depend on which fragment is spin up
    flipped = eda_nocv.eda(mf, [[1], [0]], spins=[1, -1])
    for t in TERMS:
        assert abs(flipped[t] - res[t]) < 1e-8
    a, b = res['nocv'], flipped['nocv']
    assert abs(a['alpha']['energies'] - b['beta']['energies']).max() < 1e-8
    assert res['orbital'] < 0


def test_own_basis_fragments():
    mf = mean_field(WATER, 'pbe', df=True)
    res = eda_nocv.eda(mf, W2, counterpoise=False)
    check_sums(res)
    assert res['bsse'] is None
    assert res['interaction'] == res['interaction_uncorrected']
    own = [mean_field([WATER[i] for i in f], 'pbe', df=True).e_tot for f in W2]
    assert abs(mf.e_tot - sum(own) - res['interaction']) < 1e-8
    # separate grids and auxiliary bases show up here and nowhere else
    assert 1e-9 < abs(res['numerical']) < 1e-3


def test_rotation_and_atom_order():
    ref = eda_nocv.eda(mean_field(WATER, basis='sto-3g'), W2)
    rot = Rotation.from_euler('xyz', (.3, -.7, 1.1)).as_matrix()
    order = [3, 0, 4, 1, 5, 2]
    atom = [(WATER[i][0], rot @ np.array(WATER[i][1]) + 1.) for i in order]
    res = eda_nocv.eda(mean_field(atom, basis='sto-3g'), [[1, 3, 5], [0, 2, 4]])
    for t in TERMS + ('bsse', 'interaction'):
        assert abs(res[t] - ref[t]) < 1e-8
    a, b = ref['nocv']['total'], res['nocv']['total']
    assert abs(a['eigenvalues'] - b['eigenvalues']).max() < 1e-6
    assert abs(a['energies'] - b['energies']).max() < 1e-7


def test_long_distance():
    """Neutral fragments: only the dipole-dipole term is left. Doublets with
    either relative spin give zero."""
    far = [(s, (x + (60 if i > 2 else 0), y, z)) for i, (s, (x, y, z)) in enumerate(WATER)]
    mf = mean_field(far, basis='sto-3g')
    res = eda_nocv.eda(mf, W2)
    mu = [f['mf_own'].dip_moment(unit='AU', verbose=0) for f in res['fragments']]
    x = mf.mol.atom_coords()
    r = x[3] - x[0]
    d = np.linalg.norm(r)
    dd = mu[0] @ mu[1]/d**3 - 3*(mu[0] @ r)*(mu[1] @ r)/d**5
    assert abs(res['electrostatic'] - dd) < 1e-7
    assert abs(res['pauli']) < 1e-9 and abs(res['orbital']) < 1e-7 and abs(res['bsse']) < 1e-9
    for spins in ([1, 1], [1, -1]):
        mol = gto.M(atom='H 0 0 0; H 0 0 40', basis='6-31g', spin=sum(spins), verbose=0)
        mf = scf.UHF(mol)
        mf.conv_tol = 1e-12
        dm0 = np.zeros((2, 4, 4))
        dm0[0, 0, 0] = dm0[0 if spins[1] > 0 else 1, 2, 2] = 1.
        mf.kernel(dm0)
        res = eda_nocv.eda(mf, [[0], [1]], spins=spins)
        assert max(abs(res[t]) for t in TERMS) < 1e-9


def test_three_fragments_and_open_shell_adduct():
    atom = [('O', (0., 0., 0.)), ('H', (0., .757, .587)), ('H', (0., -.757, .587)),
            ('Li', (0., 0., -1.9)), ('He', (0., 0., -4.2))]
    mf = mean_field(atom, 'pbe', basis='sto-3g', spin=1)
    res = eda_nocv.eda(mf, [[0, 1, 2], [3], [4]], spins=[0, 1, 0])
    check_sums(res)
    assert abs(res['electrostatic_pairs'].sum()/2 - res['electrostatic']) < 1e-12
    assert set(res['nocv']) == {'alpha', 'beta'}
    ref = mf.e_tot - sum(ghost_energy(mf, a, spin=sp)
                         for a, sp in (([0, 1, 2], 0), ([3], 1), ([4], 0)))
    assert abs(res['interaction'] - ref) < 1e-8


def test_core_potential():
    mol = gto.M(atom='Na 0 0 0; Cl 0 0 2.4', basis='lanl2dz', ecp='lanl2dz', verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.run()
    res = eda_nocv.eda(mf, [[0], [1]], charges=[1, -1])
    check_sums(res)
    assert abs(res['numerical']) < 1e-8


def test_preparation_and_dispersion(water_hf):
    mf, base = water_hf
    e = mean_field(WATER[:3]).e_tot
    coords = mf.mol.atom_coords()[:3]
    coords[2] += (.05, 0, 0)
    stretched = gto.M(atom=[(s, r) for (s, _), r in zip(WATER, coords)], unit='Bohr',
                      basis='6-31g', verbose=0)
    ref = scf.RHF(stretched).run(conv_tol=1e-12).e_tot
    res = eda_nocv.eda(mf, W2, relaxed=[coords, None])
    assert abs(res['preparation'] - (e - ref)) < 1e-9
    assert abs(res['total'] - res['interaction'] - res['preparation']) < 1e-12
    res = eda_nocv.eda(mf, W2, relaxed=[e - .01, None])
    assert abs(res['preparation'] - .01) < 1e-8
    pytest.importorskip('pyscf.dispersion')
    mf = mf.copy()
    mf.disp = 'd3bj'
    mf.scf_summary = {}
    mf.run()
    res = eda_nocv.eda(mf, W2)
    d = [mf.get_dispersion()]
    for f in W2:
        m = scf.RHF(gto.M(atom=[WATER[i] for i in f], basis='6-31g', verbose=0))
        m.disp = 'd3bj'
        d.append(m.get_dispersion())
    assert abs(res['dispersion'] - (d[0] - d[1] - d[2])) < 1e-12
    assert res['dispersion'] < -1e-4
    check_sums(res)
    for t in ('electrostatic', 'pauli', 'orbital'):
        assert abs(res[t] - base[t]) < 1e-8


def test_selected_fragment_state():
    """The empty p orbital of boron along the B-H axis or across it."""
    mol = gto.M(atom='B 0 0 0; H 0 0 1.23', basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    atom = gto.M(atom='B 0 0 0', basis='6-31g', spin=1, verbose=0)
    out = {}
    for axis in 'xz':
        b = scf.UHF(atom)
        dm = b.get_init_guess()
        p = atom.search_ao_label(f'2p{axis}')
        dm[0][p, p] += 1.
        b.conv_tol = 1e-12
        b.kernel(dm)
        pop = np.diag(b.make_rdm1()[0] - b.make_rdm1()[1])
        assert pop[atom.search_ao_label(f'p{axis}')].sum() > .5
        res = eda_nocv.eda(mf, [[0], [1]], spins=[1, -1], fragment_mf=[b, None])
        check_sums(res)
        out[axis] = res
    assert abs(out['x']['interaction'] - out['z']['interaction']) < 2e-3
    # the wrong orientation shows an eigenvalue of one and a larger orbital term
    top = {k: max(n['eigenvalues'][0] for n in r['nocv'].values()) for k, r in out.items()}
    assert top['x'] > .999 > top['z']
    assert out['x']['orbital'] < out['z']['orbital']


def test_cube(tmp_path, water_hf):
    mf, res = water_hf
    val = eda_nocv.write_cube(res, tmp_path/'p.cube', pair=0, nx=40, ny=40, nz=40, margin=6.)
    assert (tmp_path/'p.cube').exists() and val.min() < 0 < val.max()
    assert abs(val.sum())/abs(val).sum() < .02                     # the lobes cancel
    dm = eda_nocv.deformation_density(res)
    assert abs(np.sum(dm*mf.mol.intor('int1e_ovlp'))) < 1e-10
    dm = eda_nocv.deformation_density(res, kind='pauli')
    assert abs(np.sum(dm*mf.mol.intor('int1e_ovlp'))) < 1e-10
    assert 'Electrostatic' in eda_nocv.table(res)


def test_input_errors(water_hf):
    mf, res = water_hf
    for bad in ([[0, 1, 2]], [[0, 1, 2], [3, 4]], [[0, 1, 2], [2, 3, 4, 5]]):
        with pytest.raises(ValueError):
            eda_nocv.eda(mf, bad)
    with pytest.raises(ValueError, match='charges'):
        eda_nocv.eda(mf, W2, charges=[1, 0])
    with pytest.raises(ValueError, match='spins'):
        eda_nocv.eda(mf, W2, spins=[1, 1])
    with pytest.raises(ValueError, match='do not match'):
        eda_nocv.eda(mf, W2, spins=[1, -1])
    with pytest.raises(ValueError, match='quadrature'):
        eda_nocv.eda(mf, W2, quadrature='trapezoid')
    with pytest.raises(ValueError):
        eda_nocv.deformation_density(res, 0, 'alpha')
    with pytest.raises(NotImplementedError):
        eda_nocv.eda(scf.ROHF(mf.mol).run(), W2)
    with pytest.raises(NotImplementedError):
        eda_nocv.eda(scf.RHF(mf.mol).sfx2c1e().run(), W2)
