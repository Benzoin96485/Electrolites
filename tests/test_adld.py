"""Atomic decomposition of London dispersion: D3, D4, VV10, LED/HFLD, EDA-NOCV."""
import ctypes
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import dft, gto, lib, scf

from electrolites import adld, eda_nocv

pytest.importorskip('pyscf.dispersion')
from pyscf.dispersion import dftd3, dftd4  # noqa: E402

WATER = 'O 0 0 0; H 0 0 .96; H .93 0 -.24; O 0 0 2.9; H .8 .4 3.3; H -.8 .4 3.3'
W2 = [[0, 1, 2], [3, 4, 5]]
METHANE = ('C 0 0 0; H .629 .629 .629; H -.629 -.629 .629; H -.629 .629 -.629; '
           'H .629 -.629 -.629')
DATA = json.loads((Path(__file__).parents[1]/'benchmarks/data/adld_orca7.json').read_text())
VERSIONS = [('d3bj', False), ('d3bj', True), ('d3zero', True), ('d4', False), ('d4', True)]


def molecule(atom, unit='Angstrom', **kw):
    return gto.M(atom=atom, unit=unit, verbose=0, **{'basis': '6-31g', **kw})


def model(mol, version, atm, xc='pbe'):
    cls = dftd4.DFTD4Dispersion if version == 'd4' else dftd3.DFTD3Dispersion
    return cls(mol, xc, version=version, atm=atm)


def custom_d3(mol, *param):
    """Rational damping with s6, s8, s9, a1, a2, alpha."""
    d = model(mol, 'd3bj', False)
    new = d.libdftd3 = lib.load_library('libs-dftd3')
    new.dftd3_new_rational_damping.restype = type(d._param)
    err = new.dftd3_new_error()
    d._param = new.dftd3_new_rational_damping(err, *map(ctypes.c_double, param))
    new.dftd3_delete_error(ctypes.byref(err))
    return adld.library_model(mol, d).shares


# ------------------------------------------------------------------- D3 and D4
@pytest.mark.parametrize('version, atm', VERSIONS)
def test_sums_symmetry_and_motion(version, atm):
    mol = molecule(WATER)
    d = adld.library_model(mol, model(mol, version, atm))
    energy = float(model(mol, version, atm).get_dispersion()['energy'])
    assert abs(d.atoms.sum() - energy) < 1e-14
    assert abs(np.triu(d.pairs).sum() - energy) < 1e-14
    assert abs(d.fragments(W2).sum() - energy) < 1e-14
    assert abs(d.shares - d.shares.T).max() < 1e-16 and not d.shares.diagonal().any()
    assert (abs(d.three_body).max() > 1e-9) == atm
    q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    order = [4, 0, 2, 5, 1, 3]
    x = mol.atom_coords()@q + [3., -5., 7.]
    moved = molecule([(mol.atom_symbol(i), x[i]) for i in order], 'Bohr')
    e = adld.library_model(moved, model(moved, version, atm))
    assert abs(e.shares - d.shares[np.ix_(order, order)]).max() < 1e-13
    ch4 = molecule(METHANE)
    h = adld.library_model(ch4, model(ch4, version, atm)).atoms[1:]
    assert np.ptp(h) < 1e-15


def test_d3_pairs_and_triples_from_coefficients():
    """C6 and C8 from undamped energies, then explicit pair and triple sums."""
    mol = molecule(WATER)
    x = mol.atom_coords()
    n = mol.natm
    r = np.linalg.norm(x[:, None] - x, axis=2) + np.eye(n)
    off = 1 - np.eye(n)
    c6 = -2*custom_d3(mol, 1., 0., 0., 0., 0., 14.)*r**6
    c8 = -2*custom_d3(mol, 0., 1., 0., 0., 0., 14.)*r**8
    s8, a1, a2 = .7875, .4289, 4.4407                      # PBE, D3(BJ)
    f = a1*np.sqrt(c8/(c6 + np.eye(n))) + a2
    ref = -.5*off*(c6/(r**6 + f**6) + s8*c8/(r**8 + f**8))
    d = adld.library_model(mol, model(mol, 'd3bj', False))
    assert abs(d.shares - ref).max() < 1e-12
    # the three-body exponent is (alpha + 2)/3: alpha = -2 gives the constant 1/7
    e3 = custom_d3(mol, 0., 0., 1., 0., 0., -2.)
    atoms = np.zeros(n)
    edges = np.zeros((n, n))
    for a, b, c in itertools.combinations(range(n), 3):
        u, v, w = r[a, b]**2, r[b, c]**2, r[c, a]**2
        angle = 3*(u+v-w)*(v+w-u)*(w+u-v)/(8*u*v*w) + 1
        e = np.sqrt(c6[a, b]*c6[b, c]*c6[c, a])*angle/(u*v*w)**1.5/7
        atoms[[a, b, c]] += e/3
        for i, j in itertools.permutations((a, b, c), 2):
            edges[i, j] += e/6
    assert abs(e3.sum(axis=1) - atoms).max() < 1e-12*max(1, abs(atoms).max())
    assert abs(e3 - edges).max() < 1e-12*max(1, abs(atoms).max())


def test_d4_triple_is_shared_equally():
    mol = molecule(WATER[:WATER.index('; O')])
    d = adld.library_model(mol, model(mol, 'd4', True))
    e3 = d.energy - adld.library_model(mol, model(mol, 'd4', False)).energy
    assert abs(d.three_body.sum(axis=1) - e3/3).max() < 1e-16 and abs(e3) > 1e-12


def test_distant_fragments():
    a, b = [(s, np.array(r)) for s, r in gto.format_atom(METHANE)], []
    b = [(s, r + [0, 0, 45.]) for s, r in a]
    dimer, mono = molecule(a + b, 'Bohr'), molecule(a, 'Bohr')
    whole, part = (adld.library_model(m, model(m, 'd3bj', True)) for m in (dimer, mono))
    parts = [list(range(5)), list(range(5, 10))]
    x = adld.difference(whole, [part, part], parts)
    e = x.fragments(parts)
    assert abs(e[0, 0]) + abs(e[1, 1]) < 1e-13
    c6 = 2*sum(-custom_d3(dimer, 1., 0., 0., 0., 0., 14.)[i, j]*np.linalg.norm(
        dimer.atom_coord(i) - dimer.atom_coord(j))**6 for i in parts[0] for j in parts[1])
    assert abs(e[0, 1]*45**6/-c6 - 1) < .03
    assert abs(x.energy - e[0, 1]) < 1e-13


@pytest.mark.parametrize('system', ['water', 'methane'])
def test_orca_d3_d4(system):
    ref = DATA['dft_d'][system]
    mol = molecule(ref['geometry'])
    for name, atoms in ref['atoms'].items():
        version, _, atm = name.partition('+')
        d = adld.library_model(mol, model(mol, version, bool(atm)))
        assert abs(d.atoms - atoms).max() < 1e-9                 # printed to 1e-9


def test_published_benzene_lithium():
    """Li in C6H6-Li and C6H6-Li+, B3LYP-D3(BJ) and D4, kcal/mol, printed with two decimals
    (Regni et al. 2025, Supporting Information, tables S1, S2 and S12)."""
    ring = """C 1.31455 -.4565 .00055; C 1.05272 .91022 .00303; C -.2619 1.3667 .00264
        C -1.31455 .45648 -.00046; C -1.05271 -.91024 -.0032; C .2619 -1.36671 -.00264
        H 2.33657 -.81161 -.00589; H 1.87126 1.61775 -.00183; H -1.87122 -1.61775 -.0124
        H .46562 -2.42928 -.01146; H -.46562 2.4293 -.00253; H -2.33652 .81168 -.00783"""
    ref = {1.9: (-1.83, -.53, -.49), 2.689: (-2.73, -3.70, -3.41), 2.9: (-3.82, -3.48, -3.21),
           3.7: (-2.21, -1.98, -1.82)}
    for r, values in ref.items():
        for (version, charge), x in zip((('d3bj', 0), ('d4', 0), ('d4', 1)), values):
            mol = gto.M(atom=f'{ring}; Li 0 0 {r}', charge=charge, spin=1 - charge, verbose=0)
            cls = dftd4.DFTD4Dispersion if version == 'd4' else dftd3.DFTD3Dispersion
            d = adld.library_model(mol, cls(mol, 'b3lyp', version=version, atm=version == 'd4'))
            assert abs(d.atoms[12]*627.5095 - x) < .0075


def test_mean_field_settings():
    mol = molecule(WATER)
    mf = dft.RKS(mol, xc='pbe')
    for disp in ('d3bj', 'd3zero', 'd4'):
        mf.disp = disp
        assert abs(adld.dispersion(mf).energy - float(mf.get_dispersion())) < 1e-13
        assert adld.decompose(mf).model.startswith(disp)
    assert abs(adld.dispersion(mf, atm=True).three_body).max() > 1e-10
    mf.disp = None
    with pytest.raises(ValueError, match='D3 or D4'):
        adld.dispersion(mf)
    with pytest.raises(ValueError, match='no dispersion model'):
        adld.decompose(mf)
    with pytest.raises(ValueError, match='nonlocal'):
        adld.nonlocal_vv10(mf)


# ------------------------------------------------------------------------ VV10
def small_nl(mol, xc='wb97m-v', cls=dft.RKS):
    mf = cls(mol, xc=xc)
    mf.grids.atom_grid = mf.nlcgrids.atom_grid = (25, 50)
    mf.grids.prune = mf.nlcgrids.prune = None
    return mf.run(conv_tol=1e-10)


def double_grid(mf, b, c):
    """Direct sum over all point pairs, with atomic grids built one by one."""
    mol, g = mf.mol, mf.nlcgrids
    tab = g.gen_atomic_grids(mol, g.atom_grid, g.radi_method, g.level, g.prune)
    x, w = g.get_partition(mol, tab, g.radii_adjust, g.atomic_radii, g.becke_scheme, concat=False)
    dm = mf.make_rdm1()
    dm = dm if dm.ndim == 2 else dm.sum(axis=0)
    data = []
    for xa, wa in zip(x, w):
        rho = dft.numint.eval_rho(mol, dft.numint.eval_ao(mol, xa, deriv=1), dm, xctype='GGA')
        keep = rho[0] >= 1e-8
        n, grad2 = rho[0, keep], (rho[1:, keep]**2).sum(axis=0)
        omega = np.sqrt(c*grad2**2/n**4 + 4*np.pi*n/3)
        kappa = 1.5*b*np.pi*(n/(9*np.pi))**(1/6)
        data.append((xa[keep], (n*wa[keep]), omega, kappa))
    out = np.zeros((mol.natm,)*2)
    for i, (x1, q1, o1, k1) in enumerate(data):
        for j, (x2, q2, o2, k2) in enumerate(data):
            r2 = ((x1[:, None] - x2)**2).sum(axis=2)
            g1, g2 = o1[:, None]*r2 + k1[:, None], o2*r2 + k2
            out[i, j] = .5*q1 @ (-1.5/(g1*g2*(g1 + g2))) @ q2
    return out


@pytest.mark.parametrize('atom, spin', [('He 0 0 0; O 0 0 2.6; H 0 .3 3.55', 1),
                                        ('O 0 0 0; H 0 0 .96; H .93 0 -.24', 0)])
def test_vv10_against_direct_double_grid(atom, spin):
    mf = small_nl(molecule(atom, spin=spin), cls=dft.UKS if spin else dft.RKS)
    (b, c), fac = mf._numint.nlc_coeff(mf.xc)[0]
    d = adld.nonlocal_vv10(mf)
    assert fac == 1 and abs(d.shares - double_grid(mf, b, c)).max() < 1e-12
    dm = mf.make_rdm1()
    dm = dm if dm.ndim == 2 else dm.sum(axis=0)
    e = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)[1]
    assert abs(d.energy + d.constant - e) < 1e-11
    assert abs(d.constant - (3/b**2)**.75/32*d.details['nelec']) < 1e-14
    again = adld.nonlocal_vv10(mf, params=(b, c))
    assert abs(again.shares - d.shares).max() < 1e-15


def test_vv10_symmetry_motion_and_separation():
    mf = small_nl(molecule('N 0 0 0; N 0 0 1.1'))
    d = adld.nonlocal_vv10(mf)
    assert abs(d.atoms[0] - d.atoms[1]) < 1e-10
    he, far = (small_nl(molecule(a)) for a in ('He 0 0 0', 'He 0 0 0; He 0 0 25'))
    one, two = adld.nonlocal_vv10(he), adld.nonlocal_vv10(far)
    x = adld.difference(two, [one, one], [[0], [1]])
    assert -1e-6 < x.pairs[0, 1] < 0 and abs(np.diag(x.shares)).max() < 1e-8
    # rotation: the atomic grids do not turn with the molecule
    atoms = []
    for theta in (0., .7):
        c, s = np.cos(theta), np.sin(theta)
        mol = molecule([('O', (0, 0, 0)), ('H', (0, 1.8*s, 1.8*c)), ('H', (1.7, -.45*s, -.45*c))],
                       'Bohr')
        mf = dft.RKS(mol, xc='wb97m-v')
        mf.grids.level = mf.nlcgrids.level = 3
        atoms.append(adld.nonlocal_vv10(mf.run(conv_tol=1e-10)).atoms)
    assert abs(atoms[0] - atoms[1]).max() < 5e-6


# ------------------------------------------------------------------ EDA-NOCV
def test_eda_nocv():
    mol = molecule(WATER)
    mf = scf.RHF(mol)
    mf.disp = 'd3bj'
    mf.run(conv_tol=1e-11)
    res = eda_nocv.eda(mf, W2)
    x = res['adld']
    assert abs(x.energy - res['dispersion']) < 1e-14
    own = [adld.dispersion(f['mf_own']).atoms for f in res['fragments']]
    assert abs(x.atoms - (adld.dispersion(mf).atoms - np.concatenate(own))).max() < 1e-14
    assert 'Dispersion interaction by atom' in eda_nocv.table(res)
    assert 'adld' not in eda_nocv.eda(mf, W2, adld=False)


def test_eda_nocv_vv10():
    mf = small_nl(molecule('He 0 0 0; H 0 0 2.4; H 0 0 3.14'), 'wb97x-v')
    assert 'adld' not in eda_nocv.eda(mf, [[0], [1, 2]])
    res = eda_nocv.eda(mf, [[0], [1, 2]], adld=True)
    e = [float(m._numint.nr_nlc_vxc(m.mol, m.nlcgrids, m.xc, m.make_rdm1())[1])
         for m in [mf] + [f['mf'] for f in res['fragments']]]
    x = res['adld']
    assert abs(x.energy + x.constant - (e[0] - e[1] - e[2])) < 1e-10
    assert x.fragments([[0], [1, 2]])[0, 1] < -1e-5


# ----------------------------------------------------------------- LED, HFLD
def test_orbital_partition_rules():
    """A hand-made solver: two fragments, three orbitals, known populations."""
    p = np.array([[.7, .1, .05], [.25, .8, .05], [.05, .1, .9]])
    plan = SimpleNamespace(led_requested=True, atom_fragment=np.array([0, 0, 1]), nfrag=2,
                           lmo_fragments=np.array([0, 0, 1]), subsystem=None)
    i, j = np.array([0, 0, 1, 0, 1, 2]), np.array([2, 1, 2, 0, 1, 2])
    e = -np.array([1., 7., 2., 5., 6., 8.])
    plan.orbital_pairs = {'lccsd': (i, j, 10*e), 'weak': (i[:3], j[:3], e[:3])}
    plan.orbital_triples = [(np.array([[0, 1, 2], [0, 0, 1]]), np.array([-3., -6.]))]
    s = SimpleNamespace(fragment_plan=plan, n=3, bf_atom=np.arange(3), mol=molecule('He 0 0 0'),
                        orb=SimpleNamespace(C_lmo=np.sqrt(p), S=np.eye(3)))
    strong = SimpleNamespace(interfragment={(0, 2): SimpleNamespace(dispersion=-4.),
                                            (1, 2): SimpleNamespace(dispersion=-6.)})
    d = adld.local_solver(s, strong, ('weak',), tails='molecule')
    half = np.array([5., 8., 13.])/-2                    # weak pair (0,1) is intra-fragment
    assert np.allclose(d.atoms, p@half, atol=1e-14)
    d = adld.local_solver(s, strong, ('weak',))
    q = np.array([[.7/.95, .1/.9, 0], [.25/.95, .8/.9, 0], [0, 0, 1.]])
    assert np.allclose(d.atoms, q@half, atol=1e-14)
    assert np.allclose(d.fragments([[0, 1], [2]]), [[0, -13], [0, 0]], atol=1e-14)
    assert abs(adld.local_solver(s, strong, ('weak',), weak=False).energy + 10) < 1e-14
    d3 = adld.local_solver(s, strong, ('weak',), triples='scaled')
    corr = -q@[50 + (70+10+7+1)/2, 60 + (70+20+7+2)/2, 80 + (10+20+1+2)/2]
    t = -q@[1+4, 1+2, 1.]
    assert np.allclose(d.details['correlation'], corr, atol=1e-12)
    assert np.allclose(d3.atoms, d.atoms*(corr + t)/corr, atol=1e-12)
    with pytest.raises(ValueError, match='cutoff'):
        adld.local_solver(s, strong, (), cutoff=.95)
    for bad in ({'population': 'iao'}, {'tails': 'none'}, {'triples': 'full'}):
        with pytest.raises(ValueError):
            adld.local_solver(s, strong, (), **bad)


# ------------------------------------------------------------ density, errors
def test_density_and_cube(tmp_path):
    mol = molecule(WATER)
    whole = adld.library_model(mol, model(mol, 'd3bj', False))
    parts = []
    for f in W2:
        m = molecule([mol._atom[i] for i in f], 'Bohr')
        parts.append(adld.library_model(m, model(m, 'd3bj', False)))
    x = adld.difference(whole, parts, W2)
    g = dft.gen_grid.Grids(mol).build()
    assert abs(adld.density(x, g.coords)@g.weights - x.energy) < 1e-7
    assert abs(adld.density(x, g.coords, alpha=.8)@g.weights - x.energy) < 1e-7
    val = adld.write_cube(x, tmp_path/'d.cube', nx=40, ny=40, nz=40)
    text = (tmp_path/'d.cube').read_text().split('\n')
    step = np.prod([float(text[3+k].split()[1+k]) for k in range(3)])
    assert abs(val.sum()*step - x.energy) < 2e-3*abs(x.energy)
    assert 'Sum' in adld.table(x)


def test_interaction_density_rules():
    """Three fragments with one s orbital each: the DID is a sum of three known densities."""
    mol = molecule('He 0 0 0; He 0 0 3; He 0 4 0')
    s1 = mol.intor('int1e_ovlp')
    c = np.zeros((mol.nao, 3))
    for k, ao in enumerate(mol.aoslice_by_atom()[:, 2]):
        c[ao, k] = s1[ao, ao]**-.5
    plan = SimpleNamespace(led_requested=True, nfrag=3, lmo_fragments=np.arange(3),
                           orbital_pairs={'weak': (np.array([0]), np.array([2]), np.array([-8.]))})
    s = SimpleNamespace(fragment_plan=plan, n=3, mol=mol, orb=SimpleNamespace(C_lmo=c))
    strong = SimpleNamespace(interfragment={(0, 1): SimpleNamespace(dispersion=-4.),
                                            (1, 2): SimpleNamespace(dispersion=-6.)})
    g = dft.gen_grid.Grids(mol).build()
    rho = (mol.eval_gto('GTOval', g.coords) @ c)**2
    for kw, x in (({}, [6, 5, 7]), ({'weak': False}, [2, 5, 3]), ({'fragments': (1, 0)}, [2, 2, 0]),
                  ({'fragments': (0, 2)}, [4, 0, 4])):
        d = adld.interaction_density_solver(s, strong, ('weak',), g.coords, **kw)
        assert abs(d + rho @ x).max() < 1e-12
        assert abs(d @ g.weights + sum(x)) < 1e-5
    for bad in ((0, 0), (0, 3)):
        with pytest.raises(ValueError, match='fragment indices'):
            adld.interaction_density_solver(s, strong, (), g.coords, fragments=bad)


def test_input_errors():
    mol = molecule(WATER)
    d3, d4 = (adld.library_model(mol, model(mol, v, True), v) for v in ('d3bj', 'd4'))
    with pytest.raises(ValueError, match='different models'):
        adld.difference(d3, [d4])
    with pytest.raises(ValueError, match='does not match'):
        adld.difference(d3, [d3], [[0, 1]])
    with pytest.raises(ValueError, match='elements'):
        adld.difference(d3, [d3], [[1, 0, 2, 3, 4, 5]])
    with pytest.raises(ValueError):
        d3.fragments([[0, 1], [2, 3]])
    with pytest.raises(ValueError, match='alpha'):
        adld.density(d3, np.zeros((1, 3)), alpha=0)
    with pytest.raises(ValueError, match='led=True'):
        adld.local(SimpleNamespace(solver=None))


# ------------------------------------------------------------------------ GPU
def _gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not _gpu(), reason='no CUDA device')


@gpu
def test_gpu_vv10_and_d4():
    from gpu4pyscf import dft as gdft
    mol = molecule(WATER)
    out = []
    for cls in (dft.RKS, gdft.RKS):
        mf = cls(mol, xc='wb97m-v')
        mf.conv_tol = 1e-11
        mf.kernel()
        out.append(adld.nonlocal_vv10(mf))
    assert abs(out[0].shares - out[1].shares).max() < 1e-9
    e = float(mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, mf.make_rdm1())[1])
    assert abs(out[1].energy + out[1].constant - e) < 1e-9
    mf = gdft.RKS(mol, xc='pbe')
    mf.disp = 'd4'
    d = adld.dispersion(mf)
    assert d.model == 'd4+ATM'
    assert abs(d.shares - adld.library_model(mol, model(mol, 'd4', True)).shares).max() < 1e-15


@gpu
@pytest.mark.parametrize('name', ['hfld_water_limit_fixed', 'hfld_heh2', 'led_water_tight_led',
                                  't_hydrogen_limit', 't_water_limit', 't_water'])
def test_gpu_local_against_orca(name):
    from benchmarks.adld import run_local
    ref = DATA['led'][name]
    d = run_local(ref)
    triples = ref['method'] == 'ccsd(t)'
    # TightPNO (t_water) truncates the LED dispersion itself differently; see docs/M3_ADLD.md
    tol = 3e-5 if name == 't_water' else 2e-9
    for pop in ('mulliken', 'loewdin'):
        x = adld.local(d, population=pop, cutoff=.1, weak=False,
                       triples='scaled' if triples else None)
        assert abs(x.atoms - ref[pop]).max() < tol
        if triples:
            y = adld.local(d, population=pop, cutoff=.1, weak=False)
            c, t = x.details['correlation'], x.details['triples']
            assert abs(x.atoms - y.atoms*(c + t)/c).max() < 1e-12
            assert abs(t.sum() - d.e['t']) < 1e-10
    whole = adld.local(d)
    if ref['method'] == 'hfld':
        ld = d.dispersion
    else:
        ld = d.led.dispersion
        assert abs(whole.details['correlation'].sum() - d.e['ccsd']) < 1e-9
    if name in DATA['did']:
        did = DATA['did'][name]
        val, v = adld.interaction_density(d, did['coords_bohr'], weak=False), np.array(did['values'])
        assert np.linalg.norm(val - v) < (5e-2 if name == 't_water' else 2e-4)*np.linalg.norm(v)
    groups = [np.flatnonzero(d.solver.fragment_plan.atom_fragment == k) for k in range(2)]
    assert abs(whole.fragments(groups) - ld).max() < 1e-12
