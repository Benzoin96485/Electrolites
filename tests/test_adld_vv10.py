"""Independent double integrals, grid bookkeeping and SCF consistency for VV10."""
import numpy as np
import pytest
from pyscf import dft, gto

from electrolites import adld


def molecule(atom, unit='Angstrom', **kw):
    return gto.M(atom=atom, unit=unit, verbose=0, **{'basis': '6-31g', **kw})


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
        mf.grids.level = 2
        mf.nlcgrids.atom_grid = (36, 110)
        mf.nlcgrids.prune = None
        atoms.append(adld.nonlocal_vv10(mf.run(conv_tol=1e-10)).atoms)
    assert abs(atoms[0] - atoms[1]).max() < 5e-6


def test_sorted_grid_custom_dm_and_parameters():
    mol = molecule('He 0 0 0; He 0 0 2.3')
    mf = dft.RKS(mol, xc='pbe')
    mf.nlcgrids.atom_grid = (17, 26)
    mf.nlcgrids.prune = None
    dm = mf.get_init_guess()
    params = 6.4, .0093
    a = adld.nonlocal_vv10(mf, params=params, dm=dm)
    empty = adld.nonlocal_vv10(mf, params=params, dm=np.zeros_like(dm))
    assert empty.energy == empty.constant == 0.
    assert mf.nlcgrids.coords is None
    grid = mf.nlcgrids.copy().build()
    perm = np.random.default_rng(123).permutation(len(grid.weights))
    for k in ('coords', 'weights', 'atm_idx'):
        setattr(grid, k, getattr(grid, k)[perm])
    b = adld.nonlocal_vv10(mf, params=params, dm=np.array([dm/2, dm/2]), grids=grid)
    assert abs(a.shares-b.shares).max() < 1e-14
    assert abs(adld.difference(a, [b]).constant) < 1e-14
    other = adld.nonlocal_vv10(mf, params=(6., .0093), dm=dm)
    with pytest.raises(ValueError, match='parameters'):
        adld.difference(a, [other])
    for bad in ((0., .0093), (6., -.01), (np.nan, .0093)):
        with pytest.raises(ValueError, match='coefficients'):
            adld.nonlocal_vv10(mf, params=bad, dm=dm)
    with pytest.raises(ValueError, match='converge'):
        adld.nonlocal_vv10(mf, params=params)
    for bad in (np.ones((3, 3)), np.triu(np.ones_like(dm)), dm*np.nan):
        with pytest.raises(ValueError):
            adld.nonlocal_vv10(mf, params=params, dm=bad)
    with pytest.raises(NotImplementedError, match='real'):
        adld.nonlocal_vv10(mf, params=params, dm=dm.astype(complex))
    grid.atm_idx = None
    with pytest.raises(ValueError, match='atom index'):
        adld.nonlocal_vv10(mf, params=params, dm=dm, grids=grid)
    grid.atm_idx = np.full(len(grid.weights), mol.natm)
    with pytest.raises(ValueError, match='atom index'):
        adld.nonlocal_vv10(mf, params=params, dm=dm, grids=grid)


@pytest.mark.parametrize('atom, spin', [('He 0 0 0; O 0 0 2.6; H 0 .3 3.55', 1),
                                        ('O 0 0 0; H 0 0 .96; H .93 0 -.24', 0)])
def test_gpu_nlc(atom, spin):
    cp = pytest.importorskip('cupy')
    try:
        visible = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        visible = 0
    if not visible:
        pytest.skip('no CUDA device')
    gdft = pytest.importorskip('gpu4pyscf.dft')
    mol = molecule(atom, spin=spin)
    mf = small_nl(mol, cls=gdft.UKS if spin else gdft.RKS)
    assert mf.converged
    d = adld.decompose(mf)
    dm = mf.make_rdm1()
    total = dm if dm.ndim == 2 else dm.sum(axis=0)
    e = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, total)[1]
    assert abs(d.energy + d.constant - e) < 1e-10
    grid = dft.gen_grid.Grids(mol)
    for k in ('coords', 'weights', 'atm_idx'):
        setattr(grid, k, cp.asnumpy(getattr(mf.nlcgrids, k)))
    # Native CPU & GPU screen density below 1e-8 and 1e-10 respectively.
    h = adld.nonlocal_vv10(mf, grids=grid)
    assert np.max(abs(d.shares-h.shares)) < 1e-9
