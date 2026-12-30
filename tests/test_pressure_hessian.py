"""Explicit and relaxed Hessians of the pressure models, with independent slopes."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.dft import gen_grid
from pyscf.solvent import pcm
from scipy.optimize import brentq
from scipy.special import erf

from electrolites.pressure import GPA, Pressure, attach

WATER = 'O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46'
NH2 = 'N 0 0 .1; H 0.1 .80 -.52; H 0 -.82 -.50'
TURN = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])


def moved(mol, delta):
    return mol.set_geom_(mol.atom_coords()+delta, unit='Bohr', inplace=False)


def check_slopes(h, values, energy, axis=(1, 1), steps=(1.e-3, 5.e-4),
                 grad_tol=1.e-6, energy_tol=4.e-6):
    """Compare a full column with central gradient differences, its diagonal with energies."""
    a, x = axis
    n = len(h)
    errors = []
    for step in steps:
        delta = np.zeros((n, 3))
        delta[a, x] = step
        (ep, gp), (em, gm) = (values(t) for t in (delta, -delta))
        errors.append([np.max(abs((gp-gm)/(2*step)-h[a, :, x])),
                       abs((ep+em-2*energy)/step**2-h[a, a, x, x])])
    assert np.all(np.array(errors[1]) < [grad_tol, energy_tol]), errors
    assert errors[1][0] < .36*errors[0][0]+.1*grad_tol, errors


@pytest.mark.parametrize('surface', ['SWIG', 'ISWIG'])
def test_volume_hessian(surface):
    mol = gto.M(atom=WATER, verbose=0)
    settings = dict(lebedev_order=11, surface_discretization_method=surface)
    model = Pressure(mol, **settings)
    h = model.volume_hessian()
    assert np.max(abs(h-h.transpose(1, 0, 3, 2))) < 1.e-11
    assert np.max(abs(h.sum(axis=0))) < 1.e-11
    # Independent slopes of every surface-gradient component and the volume.
    def values(delta):
        p = Pressure(moved(mol, delta), **settings).build()
        return p.volume(), p.surface.volume_gradient()

    for a, x in np.ndindex(mol.natm, 3):
        check_slopes(h, values, model.volume(), (a, x), steps=(4.e-4, 2.e-4),
                     grad_tol=6.e-5, energy_tol=2.e-4)
    new = mol.atom_coords() @ TURN.T+[.33, -.39, 5.]
    ht = Pressure(mol.set_geom_(new, unit='Bohr', inplace=False), **settings).volume_hessian()
    np.testing.assert_allclose(ht, TURN @ h @ TURN.T, atol=2.e-11, rtol=1.e-11)
    model.max_memory = .15
    np.testing.assert_allclose(model.volume_hessian(), h, atol=2.e-12)
    model.max_memory = .001
    with pytest.raises(MemoryError):
        model.volume_hessian()


def test_volume_special_cases():
    helium = gto.M(atom='He 2 3 4', verbose=0)
    assert np.max(abs(Pressure(helium).volume_hessian())) < 1.e-14
    p = Pressure(helium, surface_discretization_method='ISODENSITY')
    with pytest.raises(NotImplementedError, match='isodensity'):
        p.volume_hessian()
    p = Pressure(helium).build()
    helium.set_geom_(np.zeros((1, 3)), unit='Bohr')
    with pytest.raises(ValueError, match='stale'):
        p.volume_hessian()


def test_hard_cutoff_on_removed_or_retained_point():
    # Put the +x point on the He sphere at PySCF's iSwiG per-factor cutoff.
    rad = 2.
    unit = gen_grid.MakeAngularGrid(302)
    xi = pcm.XI[302]/(rad*np.sqrt(4*np.pi*unit[0, 3]))
    rho = brentq(lambda d: 1.-.5*(erf(xi*(rad-d))+erf(xi*(rad+d)))-1.e-8, 0., rad)
    mol = gto.M(atom=[('He', np.zeros(3)), ('He', (rad+rho)*unit[0, :3])],
                unit='Bohr', verbose=0)
    with pytest.raises(ValueError, match='hard cutoff'):
        Pressure(mol, radii_table=np.full(120, rad)).volume_hessian()


def reference(kind, mol, gpu=False, **opts):
    if kind in ('lda', 'pbe', 'upbe0', 'tpss'):
        mf = dft.KS(mol, xc=kind.lstrip('u'))
        mf.grids.atom_grid, mf.grids.prune = (30, 110), None
        mf.small_rho_cutoff = 0
    else:
        mf = scf.HF(mol)
    if kind == 'df':
        mf = mf.density_fit()
    if gpu:
        mf = mf.to_gpu()
    opts.setdefault('lebedev_order', 11)
    if kind == 'pcm':
        mf = mf.PCM()
        mf.with_solvent.lebedev_order = opts.pop('lebedev_order')
        mf.with_solvent.surface_discretization_method = opts.pop(
            'surface_discretization_method', 'ISWIG')
    mf = attach(mf, **opts)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-13, 3.e-10, 160
    mf.conv_tol_cpscf = 1.e-10
    mf.kernel()
    assert mf.converged
    return mf


def energy_grad(mf):
    from electrolites._population import host
    grad = mf.nuc_grad_method()
    if hasattr(grad, 'grid_response'):
        grad.grid_response = True
    return mf.e_tot, host(grad.kernel())


@pytest.mark.parametrize('kind', ['rhf', 'uhf', 'df', 'pcm', 'lda', 'pbe', 'upbe0', 'tpss'])
def test_pv_total(kind):
    spin = int(kind.startswith('u'))
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)

    def run(mol):
        return reference(kind, mol, pv=10.)

    mf = run(mol)
    obj = mf.Hessian()
    h = obj.kernel()
    assert np.max(abs(h.sum(axis=0))) < 1.e-6
    np.testing.assert_allclose(obj.de_pressure, 10.*GPA*mf.with_pressure.volume_hessian())
    check_slopes(h, lambda delta: energy_grad(run(moved(mol, delta))), mf.e_tot,
                 grad_tol=2.e-6, energy_tol=6.e-6)
    if kind == 'rhf':
        vacuum = mf.undo_pressure().Hessian().kernel()
        np.testing.assert_allclose(h, vacuum+obj.de_pressure, atol=1.e-11)
        idx = [2, 0]
        np.testing.assert_allclose(obj.hess(atmlst=idx), h[np.ix_(idx, idx)], atol=1.e-11)
        with pytest.raises(ValueError, match='atmlst'):
            obj.kernel(atmlst=[0, 0])


def test_pressure_hessian_scope():
    mol = gto.M(atom=WATER, basis='sto3g', verbose=0)
    mf = attach(scf.RHF(mol), pv=5.)
    with pytest.raises(ValueError, match='converge'):
        mf.Hessian().kernel()
    for ref in (scf.ROHF(mol), scf.ROHF(mol).density_fit()):
        with pytest.raises(NotImplementedError, match='RHF'):
            attach(ref, pv=5.).Hessian()
    with pytest.raises(NotImplementedError, match='isodensity'):
        attach(scf.RHF(mol), pv=5., surface_discretization_method='ISODENSITY').Hessian()


def device():
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('requires a GPU')
    pytest.importorskip('gpu4pyscf')
    return cp


@pytest.mark.parametrize('kind', ['rhf', 'uhf', 'df', 'pcm', 'pbe', 'upbe0'])
def test_pv_gpu(kind):
    cp = device()
    spin = int(kind.startswith('u'))
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)
    cpu, gpu = (reference(kind, mol, use_gpu, pv=10.) for use_gpu in (False, True))
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    h = gpu.Hessian().kernel()
    np.testing.assert_allclose(h, cpu.Hessian().kernel(), rtol=0, atol=3.e-6)
