"""Isodensity cavity, cavitation and dispersion: finite differences, limits, ORCA 7.0."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.data import nist
from scipy import constants
from scipy.optimize import brentq

from electrolites import drop, isodensity, moist, nonelectrostatic, pressure

WATER = 'O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46'
NH2 = 'N 0 0 .1; H 0.1 .80 -.52; H 0 -.82 -.50'
ISO = {'cavity': 'ISODENSITY', 'lebedev_order': 11}


def water(basis='sto-3g', atom=WATER, **kw):
    return gto.M(atom=atom, basis=basis, verbose=0, **kw)


def tight(mf):
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-8
    mf.kernel()
    assert mf.converged
    return mf


def moved(mol, d, h):
    return mol.set_geom_(mol.atom_coords()+h*d, unit='Bohr', inplace=False)


# ---- isodensity surface -----------------------------------------------------------
def test_atom_gives_a_sphere():
    """One contracted Gaussian: the radius of the surface is known in closed form."""
    a, n = .8, 2.
    mol = gto.M(atom='He 1 2 3', unit='Bohr', basis={'He': [[0, [a, 1.]]]}, verbose=0)
    dm = np.array([[n]])
    r = np.sqrt(np.log(n*(2*a/np.pi)**1.5/2e-3)/(2*a))
    s = drop.for_molecule(mol, 50, method='ISODENSITY', dm=dm, rho0=2e-3)
    assert s['area'].sum() == pytest.approx(4*np.pi*r*r, rel=1e-12)
    assert s.volume() == pytest.approx(4*np.pi*r**3/3, rel=1e-12)
    assert s['mean_curvature'] == pytest.approx(1/r, rel=1e-10)
    # Volume of the sphere for n electrons: dV/dn = 4 pi r^2 dr/dn = pi r/(a n).
    v = s.response(**s.volume_terms())
    assert v[0, 0] == pytest.approx(np.pi*r/(a*n), rel=1e-10)


def test_surface_is_the_density_contour():
    """Volume against rays from the centre; independent of rotation within the grid error."""
    mol = water()
    dm = tight(scf.RHF(mol)).make_rdm1()
    s = drop.for_molecule(mol, 1202, method='ISODENSITY', dm=dm)
    ao = mol.eval_gto('GTOval', s['grid_coords'])
    assert np.einsum('gi,ij,gj->g', ao, dm, ao) == pytest.approx(1e-3, rel=1e-9)
    u, w = np.polynomial.legendre.leggauss(24)
    volume = 0.
    for x, wx in zip(u, w):
        for phi in np.arange(48)*np.pi/24:
            e = np.array([np.sqrt(1-x*x)*np.cos(phi), np.sqrt(1-x*x)*np.sin(phi), x])

            def excess(q):
                c = mol.eval_gto('GTOval', (q*e)[None])[0]
                return np.log(c @ dm @ c/1e-3)
            volume += wx*np.pi/72*brentq(excess, .8, 9.)**3
    assert s.volume() == pytest.approx(volume, rel=2e-3)


def test_core_potentials():
    """The filling removes the hole of the valence density at the nucleus."""
    mol = gto.M(atom='Br 0 0 0; H 0 0 1.4145', basis='def2-svp', ecp={'Br': 'lanl2dz'},
                verbose=0)
    level = isodensity.Isodensity(mol, scf.RHF(mol).run().make_rdm1(), [4.2, 2.5])
    assert level.value(np.array([[0., 0., 0.]]))[0] < -np.log(99.)
    x = np.array([[.3, .4, .5]])
    for d in np.eye(3)*1e-4:
        up, low = level.jet(x+d), level.jet(x-d)
        _, g, h = level.jet(x)
        k = d.argmax()
        assert (up[0]-low[0])/2e-4 == pytest.approx(g[:, k], abs=1e-5)
        assert (up[1]-low[1])[0]/2e-4 == pytest.approx(h[0, k], abs=1e-4)


# ---- energy derivatives ---------------------------------------------------------------
MODELS = [('C-PCM', {}), ('IEF-PCM', {}), ('SS(V)PE', {}), ('DPCM', {}), ('LPB', {'kappa': .3}),
          ('SLIC', {'slic': moist.SLIC_WATER})]


@pytest.mark.parametrize('name, kw', MODELS)
def test_model_derivatives(name, kw):
    """Fock matrix and explicit gradient at an unrelaxed density, two step sizes."""
    mol = water()
    dm = scf.RHF(mol).run().make_rdm1()
    rng = np.random.default_rng(2)
    change, d = rng.normal(size=dm.shape), rng.normal(size=(3, 3))
    change += change.T
    solvent = moist.Continuum(mol, name, 20., **ISO, **kw)
    _, v = solvent.kernel(dm)
    g = solvent.grad(dm)

    def energy(m, p):
        return moist.Continuum(m, name, 20., **ISO, **kw).kernel(p)[0]
    error = []
    for h in (2e-3, 1e-3):
        error.append((
            (energy(mol, dm+h/4*change)-energy(mol, dm-h/4*change))/(h/2)-(v*change).sum(),
            (energy(moved(mol, d, h), dm)-energy(moved(mol, d, -h), dm))/(2*h)-(g*d).sum()))
    error = abs(np.array(error))
    assert (error[1] < 2e-6).all()
    assert (error[1] < .3*error[0]+1e-8).all()


CASES = [
    (scf.RHF, WATER, 0, 'solvent'), (scf.UHF, NH2, 1, 'both'), (dft.RKS, WATER, 0, 'both'),
    (dft.UKS, NH2, 1, 'pressure')]


@pytest.mark.parametrize('method, atom, spin, terms', CASES)
def test_scf_gradient(method, atom, spin, terms):
    """Relaxed energies: the total derivative needs the surface response in the Fock matrix."""
    def make(mol):
        mf = method(mol)
        if method in (dft.RKS, dft.UKS):
            mf.xc = 'pbe0'
            mf.grids.level = 1
        if terms != 'pressure':
            mf = moist.attach(mf, 'C-PCM', 20., nonelectrostatic='water', **ISO)
        if terms != 'solvent':
            mf = pressure.attach(mf, 20., 10., **({} if terms == 'both' else {
                'surface_discretization_method': 'ISODENSITY', 'lebedev_order': 11}))
        return tight(mf)
    mol = water(atom=atom, spin=spin)
    grad = make(mol).nuc_grad_method()
    if method in (dft.RKS, dft.UKS):
        grad.grid_response = True
    g = grad.kernel()
    d = np.random.default_rng(3).normal(size=(3, 3))
    error = [(make(moved(mol, d, h)).e_tot-make(moved(mol, d, -h)).e_tot)/(2*h)-(g*d).sum()
             for h in (2e-3, 1e-3)]
    # Quadratic convergence, and nothing left without the leading error of the differences.
    assert abs(error[1]) < .3*abs(error[0])+2e-8
    assert abs(4*error[1]-error[0])/3 < 1e-7


def test_vacuum_and_invariance():
    mol = water()
    gas = tight(scf.RHF(mol))
    assert tight(moist.attach(scf.RHF(mol), 'C-PCM', 1., **ISO)).e_tot == \
        pytest.approx(gas.e_tot, abs=1e-10)
    turn = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    ref = tight(moist.attach(scf.RHF(mol), 'C-PCM', 20., **ISO))
    other = mol.set_geom_(mol.atom_coords() @ turn.T+[1., -2., 3.], unit='Bohr', inplace=False)
    mf = tight(moist.attach(scf.RHF(other), 'C-PCM', 20., **ISO))
    assert mf.e_tot == pytest.approx(ref.e_tot, abs=1e-9)
    g = ref.nuc_grad_method().kernel()
    assert mf.nuc_grad_method().kernel() == pytest.approx(g @ turn.T, abs=1e-6)
    # A denser contour lies inside, so the solvation is stronger.
    near = tight(moist.attach(scf.RHF(mol), 'C-PCM', 20., isovalue=2e-3, **ISO))
    assert near.with_solvent.surface.volume() < ref.with_solvent.surface.volume()
    assert near.e_tot < ref.e_tot


ORCA = [('C-PCM', 0., 0., -75.973440308986, 148.858051), ('IEF-PCM', 0., 0., -75.973353450685, None),
        ('C-PCM', 10., 0., -75.955361146741, None), (None, 10., 0., -75.942071404203, None),
        (None, 0., 10., -75.902904487072, None)]


@pytest.mark.parametrize('name, load, pv, energy, area', ORCA)
def test_isodensity_against_orca(name, load, pv, energy, area):
    """ORCA 7.0: HF/def2-SVP, 170 points, point-charge potential, no pruning."""
    mf = scf.RHF(water('def2-svp'))
    grid = {'lebedev_order': 21, 'scheme': 'ORCA7'}
    if name:
        mf = moist.attach(mf, name, 78.355, cavity='ISODENSITY', point_potential=True, **grid)
    if load or pv:
        mf = pressure.attach(mf, load, pv, **({} if name else dict(
            surface_discretization_method='ISODENSITY', **grid)))
    tight(mf)
    assert mf.e_tot == pytest.approx(energy, abs=2e-9)
    if area:
        assert mf.with_solvent.surface['area'].sum() == pytest.approx(area, abs=1e-4)


def test_coincident_points_and_core():
    """HI: points of both spheres meet on the axis, and iodine has a core potential (ORCA 7.0)."""
    mol = gto.M(atom='I 0 0 0; H 0 0 1.61', basis='def2-svp', ecp={'I': 'def2-svp'}, verbose=0)
    mf = tight(moist.attach(scf.RHF(mol), 'C-PCM', 78.355, cavity='ISODENSITY', scheme='ORCA7',
                            lebedev_order=21, point_potential=True))
    x = mf.with_solvent.surface['grid_coords']
    r = np.linalg.norm(x[:, None]-x, axis=2)+np.eye(len(x))
    assert r.min() < 1e-8
    assert mf.e_tot == pytest.approx(-297.234721326280, abs=2e-9)
    g = mf.nuc_grad_method().kernel()
    assert abs(g[:, :2]).max() < 1e-7


def test_isodensity_input():
    mol = water()
    radii = np.ones(mol.natm)
    with pytest.raises(ValueError, match='total AO'):
        isodensity.build(mol, np.zeros((2, mol.nao, mol.nao)), radii)
    with pytest.raises(ValueError, match='finite'):
        isodensity.build(mol, np.full((mol.nao, mol.nao), np.nan), radii)
    with pytest.raises(NotImplementedError, match='real densities'):
        isodensity.build(mol, np.eye(mol.nao, dtype=complex), radii)
    with pytest.raises(ValueError):
        moist.Continuum(mol, isovalue=1e-3)
    with pytest.raises(ValueError):
        moist.Continuum(mol, cavity='ISODENSITY', blend=(5.5, 1., 0., 3.)).kernel(np.eye(mol.nao))
    with pytest.raises(ValueError):
        moist.Continuum(mol, cavity='ISODENSITY', isovalue=-1.).kernel(np.eye(mol.nao))
    with pytest.raises(RuntimeError):
        moist.Continuum(mol, cavity='ISODENSITY').build()
    mf = tight(moist.attach(scf.RHF(mol), **ISO))
    with pytest.raises(NotImplementedError):
        mf.gen_response()
    assert mf.Hessian().kernel().shape == (mol.natm, mol.natm, 3, 3)
    p = tight(pressure.attach(scf.RHF(mol), 5., surface_discretization_method='ISODENSITY',
                              lebedev_order=11))
    with pytest.raises(NotImplementedError):
        p.gen_response()


# ---- cavitation and dispersion --------------------------------------------------------
@pytest.mark.parametrize('atom, spin, energy', [
    ('H', 1, .00044969518259), ('C', 2, .00190892742672), ('N', 3, -.00459379567740),
    ('O', 2, .00116232261666), (WATER, 0, .00098734844892)])
def test_nonelectrostatic_against_orca(atom, spin, energy):
    mol = water(atom=atom, spin=spin)
    assert nonelectrostatic.solvation(mol)['energy'] == pytest.approx(energy, abs=2e-9)


def test_nonelectrostatic_terms():
    """Limits of the scaled particle theory, exposed areas and finite differences."""
    r = np.array([0., 1e3])
    free = nonelectrostatic.cavitation(r, 2.6, .005, pressure=0.)
    y = 4*np.pi*.005*2.6**3/3
    kt = 298.15*constants.k/nist.HARTREE2J
    # A point excludes the volume of the solvent spheres only.
    assert free[0] == pytest.approx(-kt*np.log(1-y), rel=1e-8)
    load = nonelectrostatic.cavitation(r, 2.6, .005, pressure=1e9)-free
    assert load[1] == pytest.approx(4*np.pi*1e9/3*nist.BOHR_SI**3
                                    / nist.HARTREE2J*1e9, rel=1e-8)
    atoms = [nonelectrostatic.solvation(water(atom=a, spin=None))['energy'] for a in 'CO']
    pair = nonelectrostatic.solvation(water(atom='C 0 0 0; O 0 0 30'))
    assert pair['energy'] == pytest.approx(sum(atoms), abs=1e-14)
    mol = water(atom=NH2, spin=1)
    # Synthetic number density for differentiation, not a solvent parameter.
    density = .004
    ref = nonelectrostatic.solvation(mol, 'toluene', density=density, gradient=True)
    assert ref['energy'] == pytest.approx(ref['cavitation']+ref['dispersion'])
    assert abs(ref['gradient'].sum(axis=0)).max() < 1e-15
    d = np.random.default_rng(4).normal(size=(3, 3))
    error = []
    for h in (4e-4, 2e-4):
        up, low = (nonelectrostatic.solvation(moved(mol, d, t), 'toluene', density=density)
                   for t in (h, -h))
        error.append((up['energy']-low['energy'])/(2*h)-(ref['gradient']*d).sum())
    assert abs(error[1]) < 2e-8 and abs(error[1]) < .3*abs(error[0])
    for solvent in set(nonelectrostatic.SOLVENTS) - {'water'}:
        with pytest.raises(ValueError, match='number density'):
            nonelectrostatic.solvation(mol, solvent)
    with pytest.raises(ValueError):
        nonelectrostatic.solvation(water(atom='F 0 0 0; H 0 0 .92'))
    with pytest.raises(ValueError):
        nonelectrostatic.solvation(mol, 'acetone')
    for settings in ({'density': np.nan}, {'temperature': np.inf},
                     {'pressure': np.inf}, {'sigma': {'H': .2, 'N': np.nan}},
                     {'solvent_radius': -1.}, {'density': 1.}):
        with pytest.raises(ValueError):
            nonelectrostatic.solvation(mol, **settings)


def test_free_energy_with_all_terms():
    out = moist.gsolv(scf.RHF(water()), 'C-PCM', 78.355, nonelectrostatic='water', **ISO)
    plain = moist.gsolv(scf.RHF(water()), 'C-PCM', 78.355, **ISO)
    extra = nonelectrostatic.solvation(water())['energy']
    assert out['nonelectrostatic'] == pytest.approx(extra, abs=1e-14)
    assert out['dgsolv']-plain['dgsolv'] == pytest.approx(extra, abs=1e-8)
