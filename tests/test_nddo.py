"""Independent algebra, derivatives and external references for native NDDO."""
import json
from pathlib import Path

import numpy as np
import pytest
from pyscf import gto

from electrolites.nddo import NDDO, _atom
from electrolites.nddo_integrals import one_center, pair
from electrolites.nddo_params import TABLES, ORCA7

DATA = json.loads((Path(__file__).parents[1]/'benchmarks/data/nddo.json').read_text())


def molecule(name, profile='mopac'):
    xyz, charge, spin = DATA['molecules'][name]
    bohr = .529177210903 if profile == 'mopac' else .5291772083
    coords = [(s.split()[0], np.array(s.split()[1:], float)/bohr) for s in xyz.split(';')]
    return gto.M(atom=coords, unit='Bohr', spin=spin, charge=charge, basis='sto-3g', verbose=0)


@pytest.mark.parametrize('method', TABLES)
@pytest.mark.parametrize('r', [.65, 1.43, 3.7])
def test_h2_closed_form(method, r):
    """H2 has an exact occupied vector (1,1)/sqrt(2) at this symmetry."""
    mol = gto.M(atom=f'H 0 0 0; H 0 0 {r}', unit='Bohr', basis='sto-3g', verbose=0)
    mf = NDDO(mol, method).run()
    p = TABLES[method]['H']
    ev, bohr = 27.211386245988, .529177210903
    t = p.zs*r
    s = np.exp(-t)*(1+t+t*t/3)
    ds = -p.zs*np.exp(-t)*t*(1+t)/3
    gamma = 1/np.hypot(r, ev/p.gss)
    dgamma = -r*gamma**3
    electronic = 2*(p.uss+p.betas*s)/ev + .5*p.gss/ev - 1.5*gamma
    de = 2*p.betas*ds/ev - 1.5*dgamma
    u = bohr*r
    scale = 1+2*np.exp(-p.alpha*u)
    nuc = gamma*scale
    dn = dgamma*scale - bohr*p.alpha*(scale-1)*gamma
    for k, width, center in p.gaussians:
        gaussian = 2*k*np.exp(-width*(u-center)**2)/(u*ev)
        nuc += gaussian
        dn -= bohr*gaussian*(1/u + 2*width*(u-center))
    np.testing.assert_allclose(mf.e_tot, electronic+nuc, atol=5e-14, rtol=0)
    np.testing.assert_allclose(mf.gradient(), [[0, 0, -dn-de], [0, 0, dn+de]],
                               atol=5e-14, rtol=0)


@pytest.mark.parametrize('el,spin', [('H', 1), ('C', 2), ('N', 3), ('O', 2)])
@pytest.mark.parametrize('method', TABLES)
def test_atomic_high_spin(method, el, spin):
    p = TABLES[method][el]
    mol = gto.M(atom=f'{el} 0 0 0', spin=spin, basis='sto-3g', verbose=0)
    mf = NDDO(mol, method).run()
    if el == 'H':
        e = p.uss
    else:
        # Hund determinant s² p_alpha^k p_beta^n_beta. Each same-spin pair of
        # distinct p orbitals contributes Coulomb minus exchange.
        k, n_beta = mf.nelec[0]-1, mf.nelec[1]-1
        identical = n_beta
        parallel = k*(k-1)//2
        e = (2*p.uss + (k+n_beta)*p.upp + p.gss + (k+n_beta)*(2*p.gsp-p.hsp) +
             identical*p.gpp + (k*n_beta-identical+parallel)*p.gp2 -
             .5*parallel*(p.gpp-p.gp2))
    assert abs(mf.e_tot-e/27.211386245988) < 2e-13
    assert abs(mf.spin_square()[0]-spin*(spin+2)*.25) < 1e-13
    np.testing.assert_array_equal(mf.gradient(), np.zeros((1, 3)))


@pytest.mark.parametrize('profile,method,a,b', [
    ('mopac', 'MNDO', 'C', 'N'), ('mopac', 'AM1', 'B', 'F'),
    ('mopac', 'PM3', 'S', 'Cl'), ('mopac', 'AM1', 'Li', 'H'),
    ('mopac', 'PM3', 'Na', 'O'), ('orca7', 'AM1', 'P', 'S'),
    ('orca7', 'PM3', 'H', 'O'), ('orca7', 'PM3', 'Cl', 'Cl')])
@pytest.mark.parametrize('vector', [[1.1, .5, 2.3], [0., 0., 2.4], [1.4, 1.4, 1.4]])
def test_pair_tensor(profile, method, a, b, vector):
    a, b = [_atom(el, method, profile, {}) for el in (a, b)]
    r = np.array(vector)
    g, h, n = pair(a, b, r)
    inv, t, nn = pair(b, a, -r)
    np.testing.assert_allclose(g, inv.transpose(2, 3, 0, 1), atol=5e-15)
    np.testing.assert_allclose(h, t.T, atol=5e-15)
    assert abs(n-nn) < 2e-14
    np.testing.assert_allclose(g, g.swapaxes(0, 1), atol=5e-15)
    np.testing.assert_allclose(g, g.swapaxes(2, 3), atol=5e-15)
    derivatives = pair(a, b, r, gradient=True)
    step = 1e-5
    for i, delta in enumerate(step*np.eye(3)):
        right = pair(a, b, r+delta)
        left = pair(a, b, r-delta)
        for analytic, plus, minus in zip(derivatives, right, left):
            np.testing.assert_allclose(analytic[i], (plus-minus)/(2*step), atol=6e-9, rtol=0)


@pytest.mark.parametrize('method', TABLES)
@pytest.mark.parametrize('name', ['water', 'nh2', 'oh', 'cation'])
def test_full_fock_and_energy(method, name):
    """Build a dense four-index AO tensor independently of padded J/K."""
    mf = NDDO(molecule(name), method).run()
    g = np.zeros((mf.nao,)*4)
    coords = mf.mol.atom_coords()
    start = 0
    for i, a in enumerate(mf._atoms):
        ai = slice(start, start+a.nbf)
        start += a.nbf
        pos = 0
        for j, b in enumerate(mf._atoms):
            bj = slice(pos, pos+b.nbf)
            pos += b.nbf
            block = one_center(a) if i == j else pair(a, b, coords[j]-coords[i])[0]
            g[ai, ai, bj, bj] = block[:a.nbf, :a.nbf, :b.nbf, :b.nbf]
    d = mf.make_rdm1()
    spins = d if mf.unrestricted else np.stack([d, d])*.5
    v = np.einsum('ijkl,skl->ij', g, spins)-np.einsum('ikjl,skl->sij', g, spins)
    h = mf.get_hcore()
    ec = np.sum(spins*(h+.5*v)) + mf.energy_nuc()
    np.testing.assert_allclose(v if mf.unrestricted else v[0], mf.get_veff(d), atol=3e-14)
    np.testing.assert_allclose(mf.get_ovlp(), np.eye(mf.nao), atol=0)
    assert abs(mf.e_tot-ec) < 1e-12
    assert abs(mf.e_tot-mf.energy_tot()) < 1e-12
    assert abs(mf.charges().sum()-mf.mol.charge) < 1e-12
    f = h+(v if mf.unrestricted else v[0])
    np.testing.assert_allclose(f @ mf.mo_coeff, mf.mo_coeff*mf.mo_energy[..., None, :],
                               atol=2e-9, rtol=0)


@pytest.mark.parametrize('method,name,profile', [
    ('MNDO', 'nh2', 'mopac'), ('AM1', 'bh3', 'mopac'), ('PM3', 'water', 'mopac'),
    ('MNDO', 'co', 'orca7'), ('AM1', 'ph3', 'orca7'), ('PM3', 'ch3', 'orca7')])
def test_relaxed_gradient(method, name, profile):
    mol = molecule(name, profile)
    mf = NDDO(mol, method, profile=profile).run()
    grad = mf.gradient()
    dm = mf.make_rdm1()
    coords = mol.atom_coords()
    np.testing.assert_allclose(grad.sum(axis=0), 0., atol=1e-13)
    np.testing.assert_allclose(np.cross(coords, grad).sum(axis=0), 0., atol=1e-8)
    delta = np.random.default_rng(91).normal(size=coords.shape)
    delta /= np.linalg.norm(delta)

    def energy(offset):
        m = mol.set_geom_(coords+offset*delta, unit='Bohr', inplace=False)
        return NDDO(m, method, profile=profile).kernel(dm)

    h = 2e-4
    numerical = (energy(-2*h)-8*energy(-h)+8*energy(h)-energy(2*h))/(12*h)
    assert abs(numerical-(grad*delta).sum()) < 3e-9


@pytest.mark.parametrize('profile', ['mopac', 'orca7'])
@pytest.mark.parametrize('method', TABLES)
def test_rotation_and_translation(profile, method):
    mol = molecule('formamide', profile)
    rotation = np.linalg.qr(np.random.default_rng(52).normal(size=(3, 3)))[0]
    xyz = mol.atom_coords() @ rotation + [3.2, -.56, 1.51]
    rotated = mol.set_geom_(xyz, unit='Bohr', inplace=False)
    a = NDDO(mol, method, profile=profile).run()
    b = NDDO(rotated, method, profile=profile).run()
    assert abs(a.e_tot-b.e_tot) < 3e-12
    np.testing.assert_allclose(a.gradient() @ rotation, b.gradient(), atol=2e-9, rtol=0)
    np.testing.assert_allclose(a.charges(), b.charges(), atol=2e-9)


@pytest.mark.parametrize('key', ['MNDO:lif', 'AM1:bh3', 'AM1:ph3', 'AM1:sih4',
                                 'PM3:sbh', 'PM3:ch3', 'PM3:hcl', 'PM3:bcl3',
                                 'MNDO:formamide', 'AM1:nh4', 'PM3:cation'])
@pytest.mark.parametrize('profile', ['mopac', 'orca7'])
def test_external_reference(key, profile):
    method, name = key.split(':')
    mf = NDDO(molecule(name, profile), method, profile=profile).run()
    e, nuc, grad = DATA['cases'][key][profile]
    assert abs(mf.e_tot-e) < 5e-7
    assert abs(mf.energy_nuc()-nuc) < (3e-7 if profile == 'mopac' else 5e-12)
    # ORCA returns gradients consistent with 0.01 bohr integral differences.
    limit = 2e-7 if profile == 'mopac' else 8e-5
    np.testing.assert_allclose(mf.gradient().ravel(), grad, rtol=0, atol=limit)


@pytest.mark.parametrize('method', TABLES)
@pytest.mark.parametrize('name', ['h2', 'co', 'water', 'oh', 'n2'])
def test_orca_energy_and_reported_gradient(method, name):
    case = DATA['cases'][method+':'+name]
    mol = molecule(name, 'orca7')
    mf = NDDO(mol, method, profile='orca7').run()
    dm = mf.make_rdm1()

    def frozen(h):
        coords = mol.atom_coords()
        coords[1, 2] += h
        m = mol.set_geom_(coords, unit='Bohr', inplace=False)
        return NDDO(m, method, profile='orca7').energy_tot(dm)

    # The reference endpoints here are fresh displaced ORCA SCF jobs.
    e1, e2, e3, e4 = case['displaced']
    analytic = mf.gradient()[1, 2]
    reported = case['orca7'][2][5]
    assert abs(analytic-(e4-e3)/.0002) < 3e-8
    assert abs(analytic-reported) > 1e-6
    assert abs((frozen(.01)-frozen(-.01))/.02-reported) < 2e-7
    if name == 'h2':
        assert abs((e2-e1)/.02-reported) < 2e-11


@pytest.mark.parametrize('key', [key for key, row in DATA['cases'].items() if 'ndoparas' in row])
def test_orca_parameter_changes(key):
    method, name, _ = key.split(':')
    case = DATA['cases'][key]
    calc = NDDO(molecule(name, 'orca7'), method, profile='orca7',
                parameters=case.get('parameters')).run()
    e, n, _ = case['orca7']
    assert abs(calc.e_tot-e) < 8e-7
    assert abs(calc.energy_nuc()-n) < 1e-12
    ordinary = DATA['cases'][method+':'+name]['orca7'][0]
    if 'parameters' in case:
        assert abs(e-ordinary) > 9e-7
    else:
        assert abs(e-ordinary) < 3e-12


def test_scf_controls_and_reset():
    mol = molecule('water')
    mf = NDDO(mol, 'am1')
    with pytest.raises(ValueError, match='converge'):
        mf.gradient()
    with pytest.raises(ValueError, match='SCF'):
        mf.make_rdm1()
    mf.max_cycle = 1
    with pytest.raises(RuntimeError, match='unconverged'):
        mf.kernel()
    assert not mf.converged
    mf.max_cycle = 100
    e = mf.kernel()
    dm = mf.make_rdm1()
    assert abs(mf.kernel(dm)-e) < 2e-13
    assert mf.cycles == 2
    assert mf.spin_square() == (0., 1.)
    with pytest.raises(ValueError, match='symmetric'):
        mf.get_veff(np.triu(dm))
    with pytest.raises(ValueError, match='real'):
        mf.get_veff(dm.astype(complex))
    with pytest.raises(ValueError, match='valence'):
        mf.energy_tot(np.eye(mol.nao))
    mf.reset(molecule('h2'))
    assert not mf.converged and mf.mo_coeff is None and mf.nao == 2
    mf.diis_space = 0
    with pytest.raises(ValueError, match='controls'):
        mf.kernel()
    mf.diis_space, mf.max_memory = 4, 0
    with pytest.raises(MemoryError):
        mf.kernel()


def test_restrictions():
    mol = molecule('water')
    with pytest.raises(ValueError, match='requires UHF'):
        NDDO(molecule('oh'), unrestricted=False)
    with pytest.raises(ValueError, match='MNDO'):
        NDDO(mol, 'PM6')
    with pytest.raises(ValueError, match='profile'):
        NDDO(mol, profile='unknown')
    with pytest.raises(ValueError, match='cpu'):
        NDDO(mol, backend='cuda')
    with pytest.raises(ValueError, match='absent'):
        NDDO(mol, parameters={'C': {'betas': -20}})
    for row in ({'zs': -.1}, {'bad': 2.}, {'gaussians': [[.2, 1.]]}, {'gss': np.nan}):
        with pytest.raises(ValueError, match='parameters'):
            NDDO(mol, parameters={'O': row})
    with pytest.raises(NotImplementedError, match='parameters'):
        NDDO(molecule('mgh'), 'PM3', profile='orca7')
    with pytest.raises(NotImplementedError, match='parameters'):
        NDDO(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0))
    with pytest.raises(ValueError, match='coincident'):
        NDDO(gto.M(atom='H 0 0 0; H 0 0 0', basis='sto-3g', verbose=0)).kernel()
    with pytest.raises(ValueError, match='ghosts'):
        NDDO(gto.M(atom='ghost-H 0 0 0; He 0 0 1', basis='sto-3g', verbose=0))


def test_parameter_coverage():
    for method, table in TABLES.items():
        assert len(table) == 25
        assert len(ORCA7[method]) == (22 if method == 'PM3' else 16)
        for profile, expected in [('mopac', table), ('orca7', ORCA7[method])]:
            present = {atom.split()[0] for key, case in DATA['cases'].items()
                       if key.startswith(method+':') and case.get(profile)
                       for atom in DATA['molecules'][key.split(':')[1]][0].split(';')}
            assert set(expected) == present


@pytest.mark.parametrize('method,name', [('MNDO', 'nh2'), ('AM1', 'benzene'),
                                         ('PM3', 'ch3'), ('PM3', 'sbh')])
def test_gpu(method, name):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('No CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('CUDA unavailable')
    mol = molecule(name, 'orca7')
    cpu = NDDO(mol, method, profile='orca7').run()
    gpu = NDDO(mol, method, profile='orca7', backend='gpu').run()
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    assert abs(cpu.e_tot-gpu.e_tot) < 2e-12
    assert abs(cpu.energy_tot()-gpu.energy_tot()) < 2e-12
    np.testing.assert_allclose(cpu.gradient(), gpu.gradient(), atol=3e-9)
    np.testing.assert_allclose(cpu.make_rdm1(), gpu.make_rdm1().get(), atol=3e-9)
    np.testing.assert_allclose(cpu.spin_square(), gpu.spin_square(), atol=3e-9)


@pytest.mark.parametrize('key', [key for key, item in DATA['cases'].items() if 'overlap' in item])
def test_hydride_overlap_diagnostic(key):
    """Isolate a finite-series cutoff in the two external programs.

    An exact exponential and a low-order Taylor approximation are integrated
    independently of the Slater recurrence. Use the published angles and
    OpenMOPAC bfn series orders applicable to these hydrides.
    """
    from math import factorial
    from scipy.special import roots_laguerre, roots_legendre

    method, name = key.split(':')
    item = DATA['cases'][key]
    mf = NDDO(molecule(name), method).run()
    h = mf.get_hcore()
    atom, hydrogen = mf._atoms[:2]
    n, zb = atom.n, hydrogen.p.zs
    r = np.linalg.norm(mf.mol.atom_coords()[1])
    t, w = roots_laguerre(32)
    eta, v = roots_legendre(24)
    for ell, za in enumerate((atom.p.zs, atom.p.zp)):
        a, b = (za+zb)*r/2, (za-zb)*r/2
        xi = 1+t[:, None]/a
        jac = (r/2)**3*(xi**2-eta**2)/a
        ra = (r/2)*(xi+eta)
        # The first bond points along (1,1,1)/sqrt(3), so p_x brings
        # projection 1/sqrt(3), cancelling its angular normalization.
        proj = 1 if ell == 0 else (xi*eta+1)/(xi+eta)
        norm = .5*np.sqrt((2*za)**(2*n+1)*(2*zb)**3/(2*factorial(2*n)))
        kernel = np.exp(-a)*norm*jac*proj*ra**(n-1)
        exact = w @ (kernel*np.exp(-b*eta)) @ v
        order = 7 if b <= 1 else 12 if b <= 2 else 15
        series = sum((-b*eta)**i/factorial(i) for i in range(order+1))
        printed = w @ (kernel*series) @ v
        beta = atom.p.betas if ell == 0 else atom.p.betap
        factor = (hydrogen.p.betas+beta)/(2*atom.ev)
        assert abs(exact-h[4, ell]/factor) < 5e-13
        assert abs(printed-item['overlap']['mopac'][ell]) < 3e-12
        if 'orca7' in item['overlap']:
            assert abs(printed-item['overlap']['orca7'][ell]) < 5.2e-7
        # A diagnostic substitution in this test alone. All four bonds
        # are equivalent by tetrahedral symmetry.
        rows = [0] if ell == 0 else [1, 2, 3]
        for i in rows:
            h[i, 4:] *= printed/exact
            h[4:, i] = h[i, 4:]
    assert abs(mf.kernel(mf.make_rdm1())-item['mopac'][0]) < 3e-7


def test_ge_h_breathing_limit():
    # The ORCA pairs straddle b=1 for the p-Ge / s-H overlap. A rounded
    # overlap coefficient alone cannot explain the change in slope.
    derivatives, external = [], []
    for digits in (3, 4, 5, 6):
        names = [f'ge{sign}{digits}' for sign in 'mp']
        vals = [NDDO(molecule(k, 'orca7'), 'PM3', profile='orca7').kernel() for k in names]
        refs = [DATA['cases']['PM3:'+k]['orca7'][0] for k in names]
        derivatives.append((vals[1]-vals[0])/(2*10.**-digits))
        external.append((refs[1]-refs[0])/(2*10.**-digits))
    assert np.ptp(derivatives) < 5e-7
    assert .2 < derivatives[-1] < .21
    assert external[0] > .2 and external[-1] < -1.
