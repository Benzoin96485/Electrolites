"""pV and GOSTSHYP: quadrature, finite differences, limits and invariances."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.special import exprel

from electrolites import pressure
from electrolites.pressure import GPA, attach

WATER = 'O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46'
NH2 = 'N 0 0 .1; H 0.1 .80 -.52; H 0 -.82 -.50'
SMALL = dict(lebedev_order=11)


def run(mf, **kw):
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-7
    mf.max_cycle = 100
    if kw:
        mf = attach(mf, **kw)
    mf.kernel()
    assert mf.converged
    return mf


def fd_gradient(make, atom, components, step):
    out = []
    coords = gto.M(atom=atom, spin=None, verbose=0).atom_coords()
    symbols = [a.split()[0] for a in atom.split(';')]
    for a, x in components:
        e = []
        for s in (1, -1):
            c = coords.copy()
            c[a, x] += s*step
            e.append(make(list(zip(symbols, c))).e_tot)
        out.append((e[0]-e[1])/(2*step))
    return np.array(out)


def test_units_and_input():
    # ORCA 7 prints 3.398930921743e-04 Eh/bohr^3 for 10 GPa.
    assert 10*GPA == pytest.approx(3.398930921743e-04, rel=1e-6)
    mol = gto.M(atom='He', verbose=0)
    for bad in (-1., np.nan, np.inf):
        with pytest.raises(ValueError):
            attach(scf.RHF(mol), bad)
    with pytest.raises(ValueError):
        attach(scf.RHF(mol), 1., surface_discretization_method='SES')
    mf = attach(scf.RHF(mol), 1.)
    for call in (mf.density_fit, mf.PCM, lambda: attach(mf, 1.)):
        with pytest.raises(ValueError):
            call()
    for call in (mf.TDA, mf.Hessian, mf.MP2):
        with pytest.raises(NotImplementedError):
            call()
    with pytest.raises(NotImplementedError):
        attach(scf.GHF(mol), 1.)
    with pytest.raises(ValueError):
        attach(scf.UHF(gto.M(atom='H', spin=1, verbose=0)), 1.)
    pcm = scf.RHF(mol).PCM()
    with pytest.raises(ValueError):
        attach(pcm, 1., vdw_scale=1.5)


def test_moments_by_quadrature():
    """g and f against real-space quadrature centred on the surface points."""
    mol = gto.M(atom=WATER, basis='6-31g*', verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    model = pressure.Pressure(mol, 10., **SMALL).build()
    model.kernel(dm)
    order = np.argsort(model._omega)
    for i in order[[0, len(order)//2]]:
        k = model._active[i]
        c, n = (model.surface[key][k] for key in ('grid_coords', 'norm_vec'))
        omega = np.pi*np.log(2.)/model.surface['area'][k]
        # An extra integration centre on the surface point resolves the Gaussian.
        centres = gto.M(atom=mol._atom+[['He', c]], unit='Bohr', basis='sto-3g', verbose=0)
        grid = dft.gen_grid.Grids(centres)
        grid.atom_grid, grid.prune = (120, 1202), None
        grid.build()
        x, w = grid.coords-c, grid.weights
        gauss = (omega/np.pi)**1.5*np.exp(-omega*(x**2).sum(axis=1))
        ao = mol.eval_gto('GTOval', grid.coords)
        rho = np.einsum('gi,ij,gj->g', ao, dm, ao, optimize=True)
        assert model.info['g'][i] == pytest.approx((w*rho*gauss).sum(), rel=1e-6)
        assert model.info['f'][i] == pytest.approx(
            (w*rho*gauss*(-2.*omega*(x @ n))).sum(), rel=1e-6)


@pytest.mark.parametrize('suppress', [False, True])
def test_potential_and_response(suppress):
    """Fock matrix and its response, including points with f < 0 in a tight cavity."""
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run()
    dm = mf.make_rdm1()
    model = pressure.Pressure(mol, 50., vdw_scale=.45, suppress_negative=suppress, **SMALL)
    v = model.kernel(dm)[1]
    assert model.info['negative'] > 0
    d = np.random.default_rng(1).normal(size=dm.shape)*1e-2
    d += d.T
    v1 = model.response(dm, d[None])[0]
    assert abs(v1-v1.T).max() < 1e-12
    for h in (4e-4, 2e-4):
        e, vs = zip(*(model.kernel(dm+s*h*d) for s in (1, -1)))
        assert (e[0]-e[1])/(2*h) == pytest.approx(np.vdot(v, d), rel=3e-5)
        assert abs((vs[0]-vs[1])/(2*h)-v1).max() < 3e-4*abs(v1).max()


def test_zero_pressure_and_invariance():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    plain = run(scf.RHF(mol))
    zero = run(scf.RHF(mol), gostshyp=0., pv=0., **SMALL)
    assert zero.e_tot == pytest.approx(plain.e_tot, abs=1e-11)
    assert abs(zero.nuc_grad_method().kernel()-plain.nuc_grad_method().kernel()).max() < 1e-7
    ref = run(scf.RHF(mol), gostshyp=50., pv=5., **SMALL)
    g = ref.nuc_grad_method().kernel()
    assert abs(g.sum(axis=0)).max() < 1e-7
    # The Lebedev grid has octahedral symmetry: a 90 degree turn is exact.
    turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    mol2 = mol.set_geom_(mol.atom_coords() @ turn.T+[1., 2., 3.], unit='Bohr', inplace=False)
    moved = run(scf.RHF(mol2), gostshyp=50., pv=5., **SMALL)
    assert moved.e_tot == pytest.approx(ref.e_tot, abs=1e-10)
    assert abs(moved.nuc_grad_method().kernel()-g @ turn.T).max() < 1e-7


def test_volume_of_sphere():
    mol = gto.M(atom='He 1 2 3', verbose=0)
    model = pressure.Pressure(mol, vdw_scale=1.2)
    r = 1.2*pressure.pcm.modified_Bondi[2]
    assert model.volume() == pytest.approx(4.*np.pi*r**3/3., rel=1e-10)


def test_hydrogen_atom_radial_reference():
    """H atom at 100 GPa against a radial solution with analytic angular averages."""
    exps = .02*2.2**np.arange(12)
    mol = gto.M(atom='H', basis={'H': [[0, [a, 1.]] for a in exps]}, spin=1, verbose=0)
    radius = 3.
    table = np.full(100, radius)
    mf = run(scf.uhf.UHF(mol), gostshyp=100., radii_table=table)

    # psi = sum_k c_k exp(-a_k r^2), Gauss-Legendre panels in r.
    x, w = np.polynomial.legendre.leggauss(40)
    edges = np.linspace(0., 1., 13)**2*30.
    r = np.concatenate([(b-a)*x/2+(a+b)/2 for a, b in zip(edges, edges[1:])])
    w = np.concatenate([(b-a)*w/2 for a, b in zip(edges, edges[1:])])*4*np.pi*r**2
    chi = np.exp(-r[:, None]**2*exps)
    dchi = -2*r[:, None]*exps*chi
    s = np.einsum('g,gi,gj->ij', w, chi, chi)
    h = np.einsum('g,gi,gj->ij', w, dchi, dchi)/2-np.einsum('g,gi,gj->ij', w/r, chi, chi)
    weights = np.unique(np.round(mf.with_pressure.surface['area'], 10), return_counts=True)

    def average(omega, big):
        # Sphere average of G(r-C), |C| = big.
        return ((omega/np.pi)**1.5*np.exp(-omega*(r-big)**2)
                *exprel(-4*omega*r*big))

    ops = []
    for area in weights[0]:
        omega = np.pi*np.log(2.)/area
        eps = 1e-4
        d = [(average(omega, radius+k*eps)-average(omega, radius-k*eps))/(2*k*eps) for k in (1, 2)]
        slope = -(4*d[0]-d[1])/3
        ops.append([np.einsum('g,gi,gj->ij', w*o, chi, chi) for o in (average(omega, radius), slope)])
    from scipy.linalg import eigh
    f, e, last = h, 0., 1.
    p = 100.*GPA
    for _ in range(100):
        c = eigh(f, s)[1][:, 0]
        e = c @ h @ c
        f = h.copy()
        for area, n, (g, t) in zip(*weights, ops):
            a, b = c @ g @ c, c @ t @ c
            e += n*p*area*a/b
            f += n*p*area*(g/b-a*t/b**2)
        if abs(e-last) < 1e-13:
            break
        last = e
    assert mf.e_tot == pytest.approx(e, abs=1e-8)
    assert e > -.4999


def test_pressure_derivative():
    """dE/dp of the self-consistent energy is E_GOSTSHYP/p."""
    mol = gto.M(atom='He', basis='cc-pvdz', verbose=0)
    ref = run(scf.RHF(mol), gostshyp=20.)
    slope = ref.with_pressure.e_gostshyp/20.
    assert slope > 0
    for h in (1., .5):
        e = [run(scf.RHF(mol), gostshyp=20.+s*h).e_tot for s in (1, -1)]
        assert (e[0]-e[1])/(2*h) == pytest.approx(slope, rel=1e-4)


def rks(mol):
    mf = dft.RKS(mol, xc='pbe')
    mf.grids.atom_grid = (40, 194)
    return mf


def roks(mol):
    mf = dft.ROKS(mol, xc='pbe')
    mf.grids.atom_grid = (40, 194)
    return mf


def uks(mol):
    mf = dft.UKS(mol, xc='pbe0')
    mf.grids.atom_grid = (40, 194)
    return mf


@pytest.mark.parametrize('kind,surface,solvent', [
    ('rhf', 'ISWIG', False), ('rhf', 'SWIG', False), ('uhf', 'ISWIG', False),
    ('rohf', 'ISWIG', False), ('df', 'ISWIG', False), ('rks', 'ISWIG', False),
    ('uks', 'ISWIG', False), ('roks', 'ISWIG', False), ('rhf', 'SWIG', True), ('uhf', 'ISWIG', True)])
def test_gradient(kind, surface, solvent):
    atom, spin = (NH2, 1) if kind in ('uhf', 'uks', 'rohf', 'roks') else (WATER, 0)
    method = {'rhf': scf.RHF, 'uhf': scf.UHF, 'rohf': scf.ROHF, 'rks': rks, 'uks': uks, 'roks': roks,
              'df': lambda m: scf.RHF(m).density_fit()}[kind]

    def make(geometry, unit='Bohr'):
        mol = gto.M(atom=geometry, basis='6-31g', spin=spin, unit=unit, verbose=0)
        mf = method(mol)
        kw = dict(gostshyp=60., pv=8.)
        if solvent:
            mf = mf.PCM()
            mf.with_solvent.lebedev_order = 11
            mf.with_solvent.surface_discretization_method = surface
        else:
            kw.update(SMALL, surface_discretization_method=surface)
        return run(mf, **kw)

    mf = make(atom, 'Angstrom')
    grad = mf.nuc_grad_method()
    if kind in ('rks', 'uks', 'roks'):
        grad.grid_response = True
    g = grad.kernel()
    assert abs(grad.de_pressure).max() > 1e-3
    components = [(1, 1), (0, 2)]
    exact = np.array([g[c] for c in components])
    for h in ((2e-3, 1e-3) if kind == 'rhf' and not solvent else (1e-3,)):
        assert abs(fd_gradient(make, atom, components, h)-exact).max() < 1e-6


def test_second_order_scf_and_scanner():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    ref = run(scf.RHF(mol), gostshyp=50., **SMALL)
    soscf = attach(scf.RHF(mol), 50., **SMALL).newton()
    soscf.conv_tol = 1e-12
    assert soscf.kernel() == pytest.approx(ref.e_tot, abs=1e-9)
    scan = ref.nuc_grad_method().as_scanner()
    other = gto.M(atom=WATER.replace('.77', '.80'), basis='6-31g', verbose=0)
    e, g = scan(other)
    fresh = run(scf.RHF(other), gostshyp=50., **SMALL)
    assert e == pytest.approx(fresh.e_tot, abs=1e-9)
    assert abs(g-fresh.nuc_grad_method().kernel()).max() < 1e-6


def test_trace_switch_and_its_two_derivatives():
    """The C-infinity trace switch differs from the quintic area switch."""
    lo, hi = pressure.TRACE_WINDOW
    width = hi-lo
    x = lo+width*np.array([.16, .32, .5, .7, .825, 1.2])
    x = np.r_[x, -x]
    for suppress in (False, True):
        q, first, second = pressure._reciprocal(x, suppress)
        step = width*1.e-5
        plus, minus = (pressure._reciprocal(x+t, suppress) for t in (step, -step))
        np.testing.assert_allclose((plus[0]-minus[0])/(2*step)*width**2, first*width**2,
                                   rtol=1.e-7, atol=5.e-8)
        np.testing.assert_allclose((plus[1]-minus[1])/(2*step)*width**3, second*width**3,
                                   rtol=2.e-7, atol=5.e-7)
        assert q[2]*x[2] == pytest.approx(.5)
        if suppress:
            assert np.count_nonzero(q[x < 0]) == 0
        else:
            np.testing.assert_allclose(q[:6], -q[6:])
    with np.errstate(all='raise'):
        tiny = np.array([0., 1.e-250, -1.e-200, lo, -lo])
        assert np.count_nonzero(pressure._reciprocal(tiny, False)) == 0


@pytest.mark.parametrize('suppress', [False, True])
def test_negative_amplitudes_relaxed_gradient(suppress):
    """The same 5 negative candidates remain at both displacements."""
    from pyscf.data import nist

    table = np.zeros(120)
    table[[1, 8]] = np.array([.495, .684])/nist.BOHR

    def make(geometry, unit='Bohr'):
        mol = gto.M(atom=geometry, unit=unit, basis='def2-svp', verbose=0)
        mf = scf.RHF(mol)
        mf.level_shift = .3
        mf = run(mf, gostshyp=1., radii_table=table, lebedev_order=17, suppress_negative=suppress)
        assert mf.with_pressure.info['negative'] == 5
        assert mf.with_pressure.info['suppressed'] == (5 if suppress else 0)
        return mf

    mf = make(WATER, 'Angstrom')
    p = mf.with_pressure
    dm = mf.make_rdm1()
    e = p.kernel(dm)[0]
    idx = p.info['f'] < 0.
    assert p.info['regularized'] == 0
    # Sum of the five negative dE entries in ORCA 7.0.0 water_negative.
    if suppress:
        assert np.count_nonzero(p.info['amplitude'][idx]) == 0
    else:
        assert p.info['energy'][idx].sum() == pytest.approx(-2.6014413520349e-6, abs=1.e-11)
        assert mf.e_tot == pytest.approx(-75.959811930174, abs=1.e-9)
    # Independent restriction to positive traces, on the same density.
    keep = pressure.Pressure(mf.mol, 1., radii_table=table, lebedev_order=17)
    keep.kernel(dm)
    expected = keep.info['energy'][~idx].sum() if suppress else keep.info['energy'].sum()
    assert e == pytest.approx(expected, abs=1.e-13)
    g = mf.nuc_grad_method().kernel()
    errors = [fd_gradient(make, WATER, [(1, 1)], h)[0]-g[1, 1] for h in (1.e-3, 5.e-4)]
    assert abs(errors[1]) < .31*abs(errors[0])+1.e-8
    assert abs(4*errors[1]-errors[0])/3 < 3.e-8


def test_invalid_pressure_data():
    mol = gto.M(atom='He', verbose=0)
    with pytest.raises(ValueError, match='boolean'):
        pressure.Pressure(mol, 1., suppress_negative='False')
    p = pressure.Pressure(mol, 1., **SMALL)
    dm = np.eye(mol.nao)
    with pytest.raises(ValueError, match='two spin'):
        p.kernel(np.stack([dm]*3))
    with pytest.raises(ValueError, match='perturbation'):
        p.response(dm, np.zeros((3, 4)))
    with pytest.raises(NotImplementedError, match='real'):
        p.response(dm, dm*1.j)
