"""RIJCOSX energies, exchange matrices and gradients (docs/M6_COSX.md)."""
import numpy as np
import pytest
from pyscf import gto
from pyscf.dft import gen_grid
from pyscf.sgx import sgx, sgx_jk

from electrolites.cosx import _pair_bounds, cosx, energy_on_grid, tile_order

H2CO = 'O .02 .01 .68; C 0 0 -.53; H .03 .94 -1.12; H -.02 -.93 -1.13'
NH2 = 'N 0 0 .14; H 0 .80 -.49; H .05 -.80 -.50'


def has_gpu():
    try:
        import cupy
        import gpu4pyscf  # noqa: F401
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


gpu = pytest.mark.skipif(not has_gpu(), reason='needs a GPU')


def mole(atom, basis='def2-svp', **kw):
    return gto.M(atom=atom, basis=basis, spin=int(atom is NH2), verbose=0, **kw)


def method(mol, xc='hf'):
    if xc == 'hf':
        return mol.UHF() if mol.spin else mol.RHF()
    mf = (mol.UKS if mol.spin else mol.RKS)(xc=xc)
    mf.grids.level = 1
    return mf


def reference_k(mol, dm, level=1):
    """Unscreened PySCF seminumerical K."""
    s = sgx.SGX(mol)
    s.sgx_tol_energy = s.sgx_tol_potential = None
    s.build(level=level)
    return sgx_jk.get_k_only(s, dm, 1, 1e-15)


# ------------------------------------------------------------ helpers, CPU
def test_grids_have_the_published_angular_schemes():
    """Lebedev grids of the five regions and radial points 15 eps - 40 +
    beta row of Helmich-Paris et al., J. Chem. Phys. 155, 104109 (2021),
    Table I and Eq. 43, with their eps and beta = 5."""
    table = [[14, 26, 50, 50, 26], [14, 26, 50, 110, 50],
             [26, 50, 110, 194, 110], [26, 110, 194, 302, 194],
             [26, 194, 302, 434, 302], [50, 302, 434, 590, 434],
             [110, 434, 590, 770, 590]]
    for row, eps in enumerate((3.816, 4.020, 4.338, 4.871)):
        assert np.array_equal(sgx_jk.SGX_RAD_GRIDS[row],
                              [int(15*eps - 40 + 5*r) for r in range(1, 8)])
    got = [[gen_grid.LEBEDEV_ORDER[x] for x in y]
           for y in gen_grid.SGX_ANG_MAPPING[:7]]
    assert got == table


def test_pyscf_overlap_fit_scalar_and_derivative():
    """PySCF's inner-only fit has the scalar energy of the outer-only fit.
    Among these two PySCF settings, only the symmetric fit is self-adjoint.
    The independent matrix comparison is in test_cosx_variational.py."""
    mol = mole(H2CO)
    mf = mol.RHF().run()
    dm, exact = mf.make_rdm1(), mf.get_k()
    d = np.random.default_rng(1).normal(size=dm.shape)*.01
    d = d + d.T
    err, slope = {}, {}
    for sym in (True, False):
        s = sgx.SGX(mol)
        s.sgx_tol_energy = s.sgx_tol_potential = None
        s._symm_ovlp_fit = sym
        s.build(level=1)

        def k(x):
            return sgx_jk.get_k_only(s, x, 1, 1e-15)

        def t(x):
            return np.sum(x*k(x))
        err[sym] = .25*np.sum(dm*(k(dm) - exact))
        slope[sym] = (t(dm + d) - t(dm - d))/2 - 2*np.sum(k(dm)*d)
    assert abs(err[True] - err[False]) < 2e-6
    assert max(map(abs, err.values())) < 1e-4
    assert abs(slope[True]) < 1e-11
    assert abs(slope[False]) > 1e-7


def test_tiles_are_a_compact_permutation():
    rng = np.random.default_rng(1)
    x = rng.random((1000, 3))
    idx = tile_order(x)
    assert np.array_equal(np.sort(idx), np.arange(1000))
    size = np.ptp(x[idx][:960].reshape(-1, 64, 3), axis=1).max(axis=1).mean()
    assert size < .7


@pytest.mark.parametrize('li,lj', [(0, 0), (1, 0), (2, 1), (3, 2)])
def test_pair_bounds_hold(li, lj):
    """The primitive-pair bound against libcint on random points."""
    rng = np.random.default_rng(li)
    r = np.array([.4, -.3, 1.1])
    a, b = 1.3, .35
    mol = gto.M(atom=[['He', (0, 0, 0)], ['He', r]], unit='Bohr', cart=True,
                basis={'He': [[li, [a, 1.]], [lj, [b, 1.]]]}, verbose=0)
    ca, cb = (mol._env[mol._bas[i, 6]] for i in (0, 1))       # raw coefficients
    pts = np.vstack((rng.normal(size=(300, 3)) * 3, [[0, 0, 0]], [r * b / (a + b)]))
    ints = abs(mol.intor('int1e_grids', grids=pts, shls_slice=(0, 1, 3, 4)))
    p, d = a + b, np.linalg.norm(r)
    v0, q = _pair_bounds(np, li, lj, a, p, b / p * d, a / p * d)
    ang = [(.2820948, .4886025, 1., 1.)[i] for i in (li, lj)]
    f = abs(ca * cb) * ang[0] * ang[1] * np.exp(-a * b / p * d * d)
    far = np.linalg.norm(pts - r * b / p, axis=1)
    bound = f * np.minimum(v0, q / np.maximum(far, 1e-12))
    assert np.all(ints.max(axis=(1, 2)) <= bound * (1 + 1e-6))
    assert ints.max() > 1e-3 * bound.max()


@pytest.mark.parametrize('atom,xc', [(H2CO, 'hf'), (NH2, 'hf'), (H2CO, 'camb3lyp')])
def test_cpu_energy_and_final_grid(atom, xc):
    mol = mole(atom)
    exact = method(mol, xc).density_fit('def2-universal-jfit', only_dfj=True)
    exact.run(conv_tol=1e-10)
    mf = cosx(method(mol, xc)).run(conv_tol=1e-10)
    assert mf.converged
    assert abs(mf.e_tot - exact.e_tot) < 1e-5
    coarse = cosx(method(mol, xc), final_level=1).run(conv_tol=1e-10)
    assert abs(coarse.e_tot - mf.e_tot) > 1e-7
    assert abs(energy_on_grid(coarse, 2) - mf.e_tot) < 5e-8


def test_cpu_gradient_fd():
    mol = mole(H2CO, '6-31g')
    scan = cosx(method(mol)).run(conv_tol=1e-12)
    g = scan.nuc_grad_method().kernel()
    x, scan = mol.atom_coords(), scan.as_scanner()
    for h in (1e-3, 5e-4):
        d = np.zeros_like(x)
        d[0, 2] = h
        fd = (scan(mol.set_geom_(x + d, 'Bohr', inplace=False))
              - scan(mol.set_geom_(x - d, 'Bohr', inplace=False))) / 2 / h
        assert abs(fd - g[0, 2]) < 1e-6


def test_unsupported():
    mol = mole(H2CO)
    with pytest.raises(ValueError):
        cosx(mol.RHF(), level=3, final_level=2)
    with pytest.raises(ValueError):
        cosx(mol.RHF().density_fit())
    with pytest.raises(NotImplementedError):
        cosx(mol.ROHF())
    with pytest.raises(TypeError):
        cosx(mol)
    with pytest.raises(ValueError):
        energy_on_grid(cosx(mol.RHF()), 2)


# -------------------------------------------------------------------- GPU
@gpu
@pytest.mark.parametrize('basis,cart', [('def2-qzvp', False), ('cc-pvtz', False),
                                        ('6-31g*', True)])
def test_gpu_k_against_pyscf(basis, cart):
    """s to g shells, general contractions, cartesian functions."""
    import cupy as cp
    from electrolites.cosx import Exchange
    mol = mole(NH2, basis, cart=cart)
    rng = np.random.default_rng(3)
    dm = rng.random((2, mol.nao, mol.nao)) - .5
    dm = dm + dm.transpose(0, 2, 1)
    ref = reference_k(mol, dm)
    k = Exchange(mol, 1, tol=1e-15).get_k(cp.asarray(dm)).get()
    assert abs(k - ref).max() < 1e-9 * abs(ref).max()
    screened = Exchange(mol, 1, tol=1e-10).get_k(cp.asarray(dm)).get()
    assert abs(screened - ref).max() < 1e-7


@gpu
def test_gpu_k_identities():
    import cupy as cp
    from electrolites.cosx import Exchange
    mol = mole(NH2)
    eng = Exchange(mol, 1, tol=1e-14)
    rng = np.random.default_rng(5)
    a, b = cp.asarray(rng.random((2, mol.nao, mol.nao)) - .5)
    ka, kb = eng.get_k(cp.stack((a, b)), hermi=0)
    assert abs(ka - eng.get_k(a, hermi=0)).max() < 1e-11
    assert abs(ka.T - eng.get_k(a.T, hermi=0)).max() < 1e-11
    assert abs((ka * b).sum() - (kb * a).sum()) < 1e-10       # self-adjoint
    s, t = a + a.T, a - a.T
    assert abs(eng.get_k(s) - eng.get_k(s, hermi=0)).max() < 1e-11
    assert abs(eng.get_k(t, hermi=2) - eng.get_k(t, hermi=0)).max() < 1e-11
    lr, sr = eng.get_k(s, omega=.3), eng.get_k(s, omega=-.3)
    assert abs(lr + sr - eng.get_k(s)).max() < 1e-11
    mix = eng.get_k(s, omega=.3, lr_factor=1., sr_factor=.2)
    assert abs(mix - lr - .2 * sr).max() < 1e-11
    with mol.with_range_coulomb(.3):
        ref = reference_k(mol, s.get())
    assert abs(lr.get() - ref).max() < 1e-9


@gpu
@pytest.mark.parametrize('atom,xc', [
    (H2CO, 'hf'), (NH2, 'hf'), (H2CO, 'pbe0'), (NH2, 'camb3lyp'),
    (H2CO, 'hse06'), (H2CO, 'wb97x')])
def test_gpu_scf_and_gradient_against_cpu(atom, xc):
    mol = mole(atom)
    ref = cosx(method(mol, xc)).run(conv_tol=1e-11)
    mf = cosx(method(mol, xc).to_gpu(), tol=1e-12).run(conv_tol=1e-11)
    assert mf.converged
    assert abs(mf.e_tot - ref.e_tot) < 1e-7
    g = mf.nuc_grad_method().kernel()
    assert abs(g - ref.nuc_grad_method().kernel()).max() < 2e-6


@gpu
def test_gpu_uhf_equals_rhf():
    mol = mole(H2CO)
    a = cosx(mol.RHF().to_gpu()).run(conv_tol=1e-11)
    b = cosx(mol.UHF().to_gpu()).run(conv_tol=1e-11)
    assert abs(a.e_tot - b.e_tot) < 1e-9
    ga, gb = (m.nuc_grad_method().kernel() for m in (a, b))
    assert abs(ga - gb).max() < 1e-7
    assert abs(ga.sum(axis=0)).max() < 1e-9          # translation


@gpu
@pytest.mark.parametrize('atom,xc', [(H2CO, 'hf'), (NH2, 'hf'), (NH2, 'camb3lyp')])
def test_gpu_gradient_fd(atom, xc):
    mol = mole(atom, '6-31g')
    mf = method(mol, xc).to_gpu()
    if xc != 'hf':
        mf.grids.atom_grid = (60, 194)
        mf.grids.prune = None
    mf = cosx(mf, tol=1e-13)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.kernel()
    assert mf.converged
    grad = mf.nuc_grad_method()
    grad.grid_response = True
    g = grad.kernel()
    x, scan = mol.atom_coords(), mf.as_scanner()
    for h in (1e-3, 5e-4):
        for i, j in ((0, 2), (2, 1)):
            d = np.zeros_like(x)
            d[i, j] = h
            fd = (scan(mol.set_geom_(x + d, 'Bohr', inplace=False))
                  - scan(mol.set_geom_(x - d, 'Bohr', inplace=False))) / 2 / h
            assert abs(fd - g[i, j]) < 1e-6


@gpu
def test_gpu_incremental_and_final_grid():
    import cupy as cp
    mol = mole(H2CO)
    mf = cosx(mol.RHF().to_gpu()).run(conv_tol=1e-11)
    dm = mf.make_rdm1().view(cp.ndarray)
    full = float(cp.vdot(dm, mf.get_hcore() + .5 * mf.get_veff(dm=dm)))
    assert abs(full + mol.energy_nuc() - mf.e_tot) < 1e-9
    coarse = cosx(mol.RHF().to_gpu(), final_level=1).run(conv_tol=1e-11)
    assert abs(energy_on_grid(coarse, 2) - mf.e_tot) < 5e-8


@gpu
@pytest.mark.parametrize('atom,xc', [(H2CO, 'hf'), (NH2, 'hf'), (NH2, 'camb3lyp')])
def test_gpu_rimp2_gradient_fd(atom, xc):
    """D02: the RI-MP2 (or double-hybrid type) gradient on a COSX reference."""
    import electrolites
    from gpu4pyscf.mp.dfmp2 import DFMP2
    from gpu4pyscf.mp.dfump2 import DFUMP2
    electrolites.enable('dfmp2_grad')
    mol = mole(atom, '6-31g')

    def energy(m, grad=False):
        mf = method(m, xc).to_gpu()
        if xc != 'hf':
            mf.grids.atom_grid = (99, 590)
            mf.grids.prune = None
        mf = cosx(mf, level=1, final_level=1, tol=1e-13)
        mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
        mf.kernel()
        assert mf.converged
        pt = (DFUMP2 if m.spin else DFMP2)(mf, auxbasis='def2-svp-ri')
        pt.kernel()
        return pt.Gradients().kernel() if grad else mf.e_tot + pt.e_corr
    g, x = energy(mol, True), mol.atom_coords()
    for h in (1e-3, 5e-4):
        d = np.zeros_like(x)
        d[0, 2] = h
        fd = (energy(mol.set_geom_(x + d, 'Bohr', inplace=False))
              - energy(mol.set_geom_(x - d, 'Bohr', inplace=False))) / 2 / h
        assert abs(fd - g[0, 2]) < (1e-6 if xc == 'hf' else 2e-5)
