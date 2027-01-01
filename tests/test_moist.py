"""SvdW-DROP cavity and continuum models: analytic bodies, spheres, finite differences."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation

from electrolites import drop, moist, pressure

WATER = 'O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46'
NH2 = 'N 0 0 .1; H 0.1 .80 -.52; H 0 -.82 -.50'
ALL = [('C-PCM', {}), ('COSMO', {}), ('IEF-PCM', {}), ('SS(V)PE', {}), ('DPCM', {}),
       ('LPB', {'kappa': .3}), ('NLE', {'eps_inf': 1.8, 'correlation_length': 8.}),
       ('SLIC', {'slic': moist.SLIC_WATER})]
SMALL = {'lebedev_order': 11}


# ---- cavity -------------------------------------------------------------------
def test_sphere_is_exact():
    s = drop.build([[1., 2., 3.]], [3.2], 50)
    assert s['area'].sum() == pytest.approx(4*np.pi*3.2**2, rel=1e-13)
    assert s.volume() == pytest.approx(4*np.pi*3.2**3/3, rel=1e-13)
    assert s['mean_curvature'] == pytest.approx(1/3.2, rel=1e-12)
    assert abs(s.volume_gradient()).max() < 1e-10


def body(z, r1, r2, k):
    """Area and volume of the two-atom surface by one-dimensional quadrature."""
    def level(rho, x):
        d1, d2 = np.hypot(rho, x)-r1, np.hypot(rho, x-z)-r2
        low = min(d1, d2)
        return low-np.log(np.exp(-k*(d1-low))+np.exp(-k*(d2-low)))/k

    def profile(t):
        # Polar angle about the middle of the overlap region.
        f = brentq(lambda q: level(q*np.sin(t), mid+q*np.cos(t)), 1e-3, 30., xtol=1e-14)
        return f

    mid = .5*(r1+z-r2)
    volume = quad(lambda t: 2*np.pi/3*profile(t)**3*np.sin(t), 0, np.pi, limit=400,
                  epsabs=1e-9, epsrel=1e-9)[0]

    def strip(t):
        h = 1e-5
        q = profile(t)
        slope = (profile(t+h)-profile(t-h))/(2*h)
        return 2*np.pi*q*np.sin(t)*np.hypot(q, slope)
    area = quad(strip, 1e-4, np.pi-1e-4, limit=400, epsabs=1e-7, epsrel=1e-7)[0]
    return area, volume


@pytest.mark.parametrize('z', [1.5, 3.])
def test_two_spheres(z):
    area, volume = body(z, 3.5, 3., 5.5)
    error = []
    for points in (302, 1202):
        s = drop.build([[0, 0, 0], [0, 0, z]], [3.5, 3.], points)
        error.append((abs(s['area'].sum()/area-1), abs(s.volume()/volume-1)))
    assert max(error[1]) < 1e-3
    assert max(error[0]) < 4e-3
    # A sharp blend approaches the union of the spheres.
    c1 = (z*z+3.5**2-3.**2)/(2*z)
    h1, h2 = 3.5-c1, 3.-(z-c1)
    union = 4*np.pi*(3.5**3+3.**3)/3-np.pi*(h1**2*(3*3.5-h1)+h2**2*(3*3.-h2))/3
    v = [drop.build([[0, 0, 0], [0, 0, z]], [3.5, 3.], 1202, blend=(k, 1., 0., 3.)).volume()
         for k in (10., 20.)]
    assert abs(v[1]-union) < .4*abs(v[0]-union) < .01*union


def test_points_lie_on_the_level_set():
    mol = gto.M(atom=WATER, verbose=0)
    blend = (3.7, 1.2, .7, 1.9)
    s = drop.for_molecule(mol, 110, blend=blend)
    d = np.linalg.norm(s['grid_coords'][:, None]-mol.atom_coords(), axis=2)-s['R_J']
    u = np.exp(-3.7*d/3)
    total = 1.2*(u**3).sum(axis=1)+1.9*u.prod(axis=1)
    total += .7*sum((u[:, i]*u[:, j])**1.5 for i, j in ((0, 1), (0, 2), (1, 2)))
    assert abs(np.log(total)).max() < 1e-10
    # Closest points: the anchors lie on the surface normals.
    st = s._state
    off = np.cross(st['a']-s['grid_coords'], s['norm_vec'])
    assert abs(off).max() < 1e-9


def test_branch_weights():
    """Closed two-branch formula, sum rule and derivatives of the shares."""
    x = np.array([[1., 1.4], [1., 1.], [1., 2.5]])
    g = np.array([[.7, .9], [1., 1.], [.4, .8]])
    w, dx, dg = drop._share(x, g)
    d = np.minimum(x[:, 1]-x[:, 0], 1.)
    b = (1-d)**6*(7+22*d+27*d**2+12*d**3+2*d**4)/14
    assert w[:, 0] == pytest.approx(g[:, 0]*(1-g[:, 1]*b), abs=1e-14)
    assert w[:, 1] == pytest.approx(g[:, 1]*(1-g[:, 0]*(1-b)), abs=1e-14)
    x, g = np.array([[1., 1.2, 1.5, 2.1]]), np.array([[.7, .3, .9, .8]])
    w, dx, dg = drop._share(x, g)
    assert w.sum() == pytest.approx(1-(1-g).prod(), abs=1e-14)
    h = 1e-5
    for j in range(4):
        e = np.zeros((1, 4))
        e[0, j] = h
        assert (drop._share(x+e, g)[0]-drop._share(x-e, g)[0])/(2*h) == pytest.approx(
            dx[:, :, j], abs=1e-8)
        assert (drop._share(x, g+e)[0]-drop._share(x, g-e)[0])/(2*h) == pytest.approx(
            dg[:, :, j], abs=1e-8)
    # Softmax of the published scheme.
    w, dx, dg = drop._softmax(x, g, .3)
    assert w == pytest.approx(g*np.exp(-x/.3)/np.exp(-x/.3).sum(), abs=1e-14)
    for j in range(4):
        e = np.zeros((1, 4))
        e[0, j] = h
        assert (drop._softmax(x+e, g, .3)[0]-drop._softmax(x-e, g, .3)[0])/(2*h) == \
            pytest.approx(dx[:, :, j], abs=1e-8)
        assert (drop._softmax(x, g+e, .3)[0]-drop._softmax(x, g-e, .3)[0])/(2*h) == \
            pytest.approx(dg[:, :, j], abs=1e-8)


HELIUM = {
    819.973730: [[0, 0, 0], [-.107076, -1.415836, -1.692806], [-.107076, 1.415836, -1.692806],
                 [1.816142, .998915, -3.792356], [1.816142, -.998915, -3.792356],
                 [.412514, 1.449535, -5.254985], [.412514, -1.449535, -5.254985],
                 [2.484329, 0, -.836448], [-.367554, -1.972795, 2.201839],
                 [-.367554, 1.972795, 2.201839], [-1.254186, 0, -2.251373],
                 [-1.028014, 0, -4.860351]],
    405.971401: [[0, 0, 0], [-2.62598, .79534, -.53145], [-.00884, 1.67486, -2.05513],
                 [-2.69356, -1.00671, -3.35151]]}


@pytest.mark.parametrize('area', HELIUM)
def test_branches_against_orca(area):
    """Areas printed by ORCA 7.0: equidistant branches, and a closed gate on the nearest one."""
    x = np.array(HELIUM[area])/.529177210903
    s = drop.build(x, np.full(len(x), 3.174739889), 110, blend=(2., 1., 0., 3.), scheme='ORCA7')
    assert np.bincount(s._state['branches']['anchor']).max() > 1
    assert s['area'].sum() == pytest.approx(area, abs=2e-5)


def functional(centers, radii, points=50, gradient=False, scheme='DROP'):
    """A function of all surface quantities and its nuclear gradient."""
    s = drop.build(centers, radii, points, scheme=scheme)
    c = np.array([.3, -.2, .5])
    x, a, f = s['grid_coords'], s['area'], s['switch_fun']
    xi, curve, n = s['charge_exp'], s['mean_curvature'], s['norm_vec'] @ c
    density = np.sin(x @ c)+n**2+curve**2+1/xi+f**2
    if not gradient:
        return (a*density).sum()
    return s, s.pullback(coords=(a*np.cos(x @ c))[:, None]*c, normals=(2*a*n)[:, None]*c,
                         area=density, switch=2*a*f, exponent=-a/xi**2, curvature=2*a*curve)


@pytest.mark.parametrize('scheme', ['DROP', 'MOIST2'])
def test_cavity_derivatives(scheme):
    """Two step sizes, also for a ring whose hole closes (several branches, open gates)."""
    t = np.arange(6)*np.pi/3
    ring = np.c_[np.cos(t), np.sin(t), .1*np.cos(3*t)]
    water = gto.M(atom=WATER, verbose=0).atom_coords()
    rng = np.random.default_rng(1)
    for x, rad, branches in ((water, [3.4, 2.5, 2.5], 1), (6.05*ring, [3.]*6, 2)):
        s, g = functional(x, rad, 50 if len(x) == 3 else 110, True, scheme)
        most = max(idx.shape[1] for idx, *_ in s._state['shares'])
        assert most >= branches
        d = rng.normal(size=x.shape)
        d /= np.linalg.norm(d)
        error = []
        for h in (1e-4, 5e-5):
            points = 50 if len(x) == 3 else 110
            up, low = (functional(x+t*d, rad, points, scheme=scheme) for t in (h, -h))
            fd = (up-low)/(2*h)
            error.append(abs(fd-(g*d).sum()))
        assert error[1] < 1e-4 and error[1] < .3*error[0]+1e-8


def test_bond_scan_is_smooth():
    """The slopes integrate to the area and volume while the neck opens.

    The area rises by 3 bohr^2 within 0.05 bohr here. The defect of the
    trapezoid rule per step falls with the third power of the step; a jump
    would stay. The published softmax does jump where a second solution
    appears, so this holds for the compositing scheme.
    """
    defect = []
    for n in (40, 160):
        z = np.linspace(6.7, 6.85, n+1)
        values, slopes = [], []
        for x in z:
            s = drop.build([[0, 0, 0], [.1, .2, x]], [3.5, 3.], 50, scheme='MOIST2')
            values.append([s['area'].sum(), s.volume()])
            slopes.append([s.pullback(area=np.ones(len(s['area'])))[1, 2],
                           s.volume_gradient()[1, 2]])
        values, slopes = np.array(values), np.array(slopes)
        step = .5*(z[1]-z[0])*(slopes[1:]+slopes[:-1])
        defect.append(abs(np.diff(values, axis=0)-step).max(axis=0))
    assert (defect[1] < defect[0]/15.).all() and defect[1].max() < 3e-3
    far = drop.build([[0, 0, 0], [0, 0, 12.]], [3.5, 3.], 50)
    assert far['area'].sum() == pytest.approx(4*np.pi*(3.5**2+3**2), rel=1e-9)


def test_translation_and_rotation():
    mol = gto.M(atom=WATER, verbose=0)
    x, rad = mol.atom_coords(), np.array([3.4, 2.5, 2.5])
    ref = drop.build(x, rad, 110)
    turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    same = drop.build(x @ turn.T+[1., -2., 3.], rad, 110)
    assert same['area'].sum() == pytest.approx(ref['area'].sum(), abs=1e-9)
    assert same.volume() == pytest.approx(ref.volume(), abs=1e-9)
    assert abs(ref.volume_gradient().sum(axis=0)).max() < 1e-10
    # Other rotations change the error of the switched grids only: compare with
    # the volume of the level set by a product grid of rays.
    u, w = np.polynomial.legendre.leggauss(40)
    phi = np.arange(80)*np.pi/40
    t = np.sqrt(1-u*u)
    rays = np.stack([np.outer(t, np.cos(phi)), np.outer(t, np.sin(phi)),
                     np.outer(u, np.ones(80))], axis=-1).reshape(-1, 3)
    low, high = np.full(len(rays), .5), np.full(len(rays), 12.)
    for _ in range(45):
        mid = .5*(low+high)
        r = x.mean(axis=0)+mid[:, None]*rays
        e = np.exp(-5.5*(np.linalg.norm(r[:, None]-x, axis=2)-rad))
        inside = e.sum(axis=1)+3*e.prod(axis=1)**(1/3) > 1.
        low, high = np.where(inside, mid, low), np.where(inside, high, mid)
    exact = (np.repeat(w, 80)*low**3).sum()*np.pi/120
    rms = []
    for n in (110, 1202):
        v = [drop.build(x @ q.T, rad, n).volume()/exact-1
             for q in Rotation.random(8, random_state=1).as_matrix()]
        rms.append(np.sqrt(np.mean(np.square(v))))
    assert rms[0] < 5e-3 and rms[1] < 7e-4 and rms[1] < .3*rms[0]


def test_cavity_input():
    with pytest.raises(ValueError):
        drop.build([[0, 0, 0]], [-1.])
    with pytest.raises(ValueError):
        drop.build([[0, 0, 0]], [1.], 111)
    with pytest.raises(ValueError):
        drop.build([[0, 0, 0]], [1.], scheme='nearest')
    with pytest.raises(ValueError):
        drop.build([[0, 0, 0]], [1.], blend=(0., 1., 0., 3.))
    with pytest.raises(NotImplementedError):
        drop.for_molecule(gto.M(atom='He 0 0 0; ghost-He 0 0 2', verbose=0))


# ---- continuum models on a sphere -----------------------------------------------
def reaction(name, n, r, eps, kappa=0., eps_inf=None):
    """Reaction potential over the potential of an n-pole, both on the sphere."""
    if name in ('LPB', 'NLE'):
        x = kappa*r
        # -r k_n'(r)/k_n(r) of the decaying Yukawa solutions, n = 0, 1.
        decay = (1+x, (x*x+2*x+2)/(1+x))[n]
        if name == 'LPB':
            return (n+1-eps*decay)/(n+eps*decay)
        a = 1/(eps*(n+1))+(1/eps_inf-1/eps)/decay
        return (a*(n+1)-1)/(1+a*n)
    if name == 'C-PCM':
        return -(eps-1)/eps
    if name == 'COSMO':
        return -(eps-1)/(eps+.5)
    return -(n+1)*(eps-1)/((n+1)*eps+n)


@pytest.mark.parametrize('name', ['C-PCM', 'COSMO', 'IEF-PCM', 'SS(V)PE', 'DPCM', 'LPB', 'NLE'])
def test_multipoles_in_a_sphere(name):
    """Charge and dipole at the centre: boundary-value solution for every linear model."""
    r, eps = 3.5, 6.
    kw = {'LPB': {'kappa': .4}, 'NLE': {'eps_inf': 2., 'correlation_length': 5.}}.get(name, {})
    kappa = {'LPB': .4, 'NLE': np.sqrt(3.)/5.}.get(name, 0.)
    solvent = moist.Continuum(gto.M(atom='He', verbose=0), name, eps, **kw)
    error = {0: [], 1: []}
    for points in (302, 1202):
        s = drop.build([[0, 0, 0]], [r], points)
        model = solvent._make_model(np, s)
        dipole = s['norm_vec'] @ [.6, 0., .8]
        for n, shape in ((0, np.ones(points)), (1, dipole)):
            v, vn = shape/r**(n+1), -(n+1)*shape/r**(n+2)
            q = model.charges(v, vn)
            # A layer sigma = (2n+1)/(4 pi r) u has the potential u on the sphere.
            exact = .5*(2*n+1)*reaction(name, n, r, eps, kappa, 2.)*(1., 1/3)[n]/r**(2*n+1)
            error[n].append(abs(.5*(q @ v)/exact-1))
    for n in (0, 1):
        assert error[n][1] < 3e-3
        # The tabulated exponents limit the monopole to about 1e-7.
        assert error[n][1] < .8*error[n][0]+5e-7


def test_born_and_slic_ion():
    """An ion: Born energy, total charge, and the scalar SLIC equation of a sphere."""
    eps = 78.4
    for charge, atom in ((1, 'Li'), (-1, 'F')):
        mol = gto.M(atom=atom, charge=charge, basis='6-31g', verbose=0)
        dm = scf.RHF(mol).run().make_rdm1()
        born = -.5*(1-1/eps)/4.
        for name in ('C-PCM', 'DPCM', 'IEF-PCM'):
            m = moist.Continuum(mol, name, eps, radii_table={3: 4., 9: 4.}, lebedev_order=41)
            assert m.kernel(dm)[0] == pytest.approx(born, rel=2e-3)
            assert m.charges(dm).sum() == pytest.approx(-charge*(1-1/eps), rel=2e-3)
        a, b, g = (moist.SLIC_WATER[k] for k in ('alpha', 'beta', 'gamma'))
        # The field just inside is that of the ion, because the layer has none.
        field = charge/16.
        h = a*np.tanh(b*field-g)+a*np.tanh(g)
        ratio = 1/(1-(1-1/eps)*h)
        m = moist.Continuum(mol, 'SLIC', eps, slic=moist.SLIC_WATER,
                            radii_table={3: 4., 9: 4.}, lebedev_order=41)
        assert m.kernel(dm)[0] == pytest.approx(born*ratio, rel=3e-3)
        assert (ratio < 1) == (charge > 0)


def test_limits_between_models():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()

    def energy(name, eps=20., **kw):
        return moist.Continuum(mol, name, eps, lebedev_order=17, **kw).kernel(dm)[0]
    ief = energy('IEF-PCM')
    assert energy('LPB', kappa=0.) == pytest.approx(ief, abs=2e-7)
    local = [energy('NLE', eps_inf=20., correlation_length=x) for x in (3., 30.)]
    assert local[0] == pytest.approx(local[1], abs=1e-12)
    assert local[0] == pytest.approx(ief, abs=2e-7)
    # Long correlation: the optical dielectric constant; short: the static one.
    assert energy('NLE', eps_inf=2., correlation_length=1e5) == pytest.approx(
        energy('IEF-PCM', 2.), rel=2e-3)
    assert energy('NLE', eps_inf=2., correlation_length=1e-2) == pytest.approx(ief, rel=2e-2)
    flat = {'alpha': 0., 'beta': 1., 'gamma': 0.}
    assert energy('SLIC', slic=flat) == pytest.approx(energy('DPCM'), abs=1e-12)
    assert energy('C-PCM', np.inf) == pytest.approx(energy('COSMO', np.inf), abs=1e-14)
    assert energy('C-PCM', 1.) == 0.
    # 0.15 mol/L in water: 7.8 Angstrom (ORCA 7 manual).
    assert .529177/moist.debye_kappa(78.36, .15) == pytest.approx(7.8, abs=.05)


# ---- solute coupling --------------------------------------------------------------
@pytest.mark.parametrize('name, kw', ALL)
def test_potential_response_gradient(name, kw):
    """Fock matrix, its response and the explicit gradient at a fixed density."""
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    kw = dict(kw, **SMALL)
    m = moist.Continuum(mol, name, 20., **kw)
    v = m.kernel(dm)[1]
    rng = np.random.default_rng(3)
    d = rng.normal(size=dm.shape)*.1
    d += d.T
    v1 = m._B_dot_x(d)
    gradient = m.grad(dm)
    assert abs(gradient.sum(axis=0)).max() < 1e-11
    error = []
    for h in (1e-3, 5e-4):
        (ep, vp), (em, vm) = (m.kernel(dm+s*h*d) for s in (1, -1))
        error.append((abs((ep-em)/(2*h)-np.vdot(v, d)), abs((vp-vm)/(2*h)-v1).max()))
    # Only SLIC is nonlinear; its errors fall with the square of the step.
    assert error[1][0] < .3*error[0][0]+1e-11 and error[1][0] < 1e-7
    assert error[1][1] < .3*error[0][1]+1e-11 and error[1][1] < 1e-5*abs(v1).max()
    step = rng.normal(size=(3, 3))
    step /= np.linalg.norm(step)
    error = []
    for h in (4e-3, 2e-3):
        e = [moist.Continuum(mol.set_geom_(mol.atom_coords()+s*h*step, unit='Bohr',
                                           inplace=False), name, 20., **kw).kernel(dm)[0]
             for s in (1, -1)]
        error.append(abs((e[0]-e[1])/(2*h)-(gradient*step).sum()))
    assert error[1] < 1e-7 and error[1] < .3*error[0]+1e-10


@pytest.mark.parametrize('name', ['C-PCM', 'IEF-PCM', 'SS(V)PE'])
def test_against_pyscf_on_spheres(name):
    """The same switched spheres in PySCF's own PCM code."""
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    ref = scf.RHF(mol).PCM()
    ref.with_solvent.method, ref.with_solvent.eps = name, 20.
    ref.with_solvent.surface_discretization_method = 'ISWIG'
    ref.with_solvent.lebedev_order = 11
    mf = moist.attach(scf.RHF(mol), name, 20., cavity='ISWIG', **SMALL)
    for m in (ref, mf):
        m.conv_tol, m.conv_tol_grad = 1e-12, 1e-8
        m.kernel()
    assert mf.e_tot == pytest.approx(ref.e_tot, abs=1e-10)
    assert abs(mf.nuc_grad_method().kernel()-ref.nuc_grad_method().kernel()).max() < 1e-7


def total(mol, make, gradient=False):
    mf = make(mol)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-12, 1e-7, 100
    mf.kernel()
    assert mf.converged
    assert np.linalg.norm(mf.get_grad(mf.mo_coeff, mf.mo_occ, mf.get_fock())) < 1e-6
    return (mf, mf.nuc_grad_method().kernel()) if gradient else mf.e_tot


@pytest.mark.parametrize('make', [
    lambda mol: pressure.attach(moist.attach(scf.UHF(mol), 'IEF-PCM', 20., **SMALL),
                                gostshyp=30., pv=5.),
    lambda mol: pressure.attach(scf.UHF(mol), gostshyp=30., pv=5., lebedev_order=11,
                                surface_discretization_method='DROP', blend=(4.5, 1., 0., 3.)),
    lambda mol: moist.attach(scf.ROHF(mol), 'SLIC', 78., slic=moist.SLIC_WATER,
                             point_potential=True, **SMALL)])
def test_full_gradient(make):
    """SCF gradients with solvent, pressure on the smooth cavity, and both."""
    mol = gto.M(atom=NH2, basis='6-31g', spin=1, verbose=0)
    mf, g = total(mol, make, True)
    assert abs(g.sum(axis=0)).max() < 1e-7
    step = np.random.default_rng(5).normal(size=(3, 3))
    step /= np.linalg.norm(step)
    error = []
    for h in (4e-3, 2e-3):
        e = [total(mol.set_geom_(mol.atom_coords()+s*h*step, unit='Bohr', inplace=False), make)
             for s in (1, -1)]
        error.append(abs((e[0]-e[1])/(2*h)-(g*step).sum()))
    assert error[1] < 1e-6 and error[1] < .35*error[0]+2e-8


def test_dft_newton_and_gsolv():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    mf = dft.RKS(mol, xc='pbe').density_fit()
    mf.grids.level = 1
    out = moist.gsolv(mf, 'IEF-PCM', 78.36, **SMALL)
    assert out['dgsolv'] == pytest.approx(out['model']+out['polarization'], abs=1e-12)
    assert out['polarization'] > 0 > out['dgsolv']
    assert out['dgsolv_kcal'] == pytest.approx(out['dgsolv']*627.5095, rel=1e-6)
    # The polarization is the rise of the gas-phase energy with the density in solution.
    e0 = out['gas'].energy_tot(out['solution'].make_rdm1())
    assert out['polarization'] == pytest.approx(e0-out['e_gas'], abs=1e-9)
    for name, kw in (('C-PCM', {}), ('SLIC', {'slic': moist.SLIC_WATER})):
        first = moist.attach(scf.RHF(mol), name, 20., **kw, **SMALL).run(conv_tol=1e-11)
        second = moist.attach(scf.RHF(mol), name, 20., **kw, **SMALL).newton().run(conv_tol=1e-11)
        assert second.converged and second.e_tot == pytest.approx(first.e_tot, abs=1e-9)


def test_gsolv_with_relaxation():
    """Water against ORCA 7 GSOLV with Opt (separately optimized geometries)."""
    pytest.importorskip('geometric')
    mf = scf.RHF(gto.M(atom=WATER, basis='def2-svp', verbose=0))
    mf.conv_tol = 1e-11
    out = moist.gsolv(mf, 'IEF-PCM', 78.355, lebedev_order=17, optimize=True)
    assert out['e_gas'] == pytest.approx(-75.961338494, abs=1e-7)
    assert out['e_solution'] == pytest.approx(-75.971353597, abs=1e-7)
    assert out['model'] == pytest.approx(-.011004608, abs=5e-7)
    assert out['relaxation'] > 0
    assert out['dgsolv'] == pytest.approx(
        out['model']+out['polarization']+out['relaxation'], abs=1e-12)


def test_model_input():
    mol = gto.M(atom='He', verbose=0)
    mf = scf.RHF(mol)
    for name, kw in (('X', {}), ('LPB', {}), ('C-PCM', {'kappa': .1}), ('NLE', {}),
                     ('NLE', {'eps_inf': 90., 'correlation_length': 5.}), ('SLIC', {}),
                     ('SLIC', {'slic': {'alpha': 1.}}), ('IEF-PCM', {'phi_static': .1}),
                     ('SLIC', {'slic': moist.SLIC_WATER, 'phi_static': np.nan}),
                     ('SLIC', {'slic': {**moist.SLIC_WATER, 'beta': -np.inf}}),
                     ('SLIC', {'slic': {'alpha': .6, 'beta': 1., 'gamma': 0.}}),
                     ('C-PCM', {'cavity': 'SES'}), ('C-PCM', {'lebedev_order': 12})):
        with pytest.raises(ValueError):
            moist.attach(mf, name, **kw)
    with pytest.raises(ValueError):
        moist.debye_kappa(78., np.inf)
    with pytest.raises(ValueError, match='AO density'):
        moist.Continuum(mol)._total(np.zeros(mol.nao**2))
    with pytest.raises(ValueError):
        moist.attach(mf, 'C-PCM', .5)
    with pytest.raises(NotImplementedError):
        moist.attach(scf.GHF(mol))
    wet = moist.attach(mf)
    for call in (wet.density_fit, wet.PCM, lambda: moist.attach(wet),
                 lambda: moist.attach(pressure.attach(mf, 1.))):
        with pytest.raises(ValueError):
            call()
    from electrolites import moist_hessian
    assert isinstance(wet.Hessian(), moist_hessian.Hessian)
    with pytest.raises(ValueError, match='converge'):
        wet.Hessian().kernel()
    for call in (wet.TDA, wet.MP2):
        with pytest.raises(NotImplementedError):
            call()
    assert type(wet.undo_solvent()) is type(mf)
    with pytest.raises(ValueError):
        pressure.attach(wet, 1., surface_discretization_method='ISWIG')
