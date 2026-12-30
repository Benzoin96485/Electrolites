"""Explicit and relaxed Hessians of the pressure models, with independent slopes."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.dft import gen_grid
from pyscf.solvent import pcm
from scipy.linalg import expm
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


@pytest.mark.parametrize('surface', ['ISWIG', 'SWIG', 'DROP'])
def test_volume_angular_response(surface):
    """A general rotation moves the atoms relative to the fixed angular grids."""
    mol = gto.M(atom=WATER, verbose=0)
    xyz = mol.atom_coords()
    xyz -= xyz.mean(axis=0)
    generator = np.array([[0., -1., 3.], [1., 0., -2.], [-3., 2., 0.]])/np.sqrt(14.)

    def rotated(angle):
        coords = xyz @ expm(angle*generator.T)
        new = mol.set_geom_(coords, unit='Bohr', inplace=False)
        return Pressure(new, lebedev_order=11, surface_discretization_method=surface).build()

    p = rotated(0.)
    velocity = xyz @ generator.T
    acceleration = velocity @ generator.T
    hv = np.einsum('abxy,by->ax', p.volume_hessian(), velocity)
    curvature = (hv*velocity+p.surface.volume_gradient()*acceleration).sum()
    errors = []
    for h in (4.e-4, 2.e-4):
        up, down = rotated(h), rotated(-h)
        fd = (up.surface.volume_gradient()-down.surface.volume_gradient())/(2*h)
        errors.append(np.max(abs(fd-hv)))
        assert abs((up.volume()+down.volume()-2*p.volume())/h**2-curvature) < 1.e-4
    assert errors[1] < min(4.e-5, .3*errors[0])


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
    if kind in ('lda', 'pbe', 'upbe0', 'tpss', 'cam-b3lyp', 'utpss'):
        mf = dft.KS(mol, xc=kind.lstrip('u'))
        mf.grids.atom_grid, mf.grids.prune = (30, 110), None
        mf.small_rho_cutoff = 0
    else:
        mf = scf.HF(mol)
    if kind in ('df', 'dfpcm', 'udfpcm'):
        mf = mf.density_fit()
    if gpu:
        mf = mf.to_gpu()
    opts.setdefault('lebedev_order', 11)
    if kind in ('pcm', 'dfpcm', 'udfpcm'):
        mf = mf.PCM()
        mf.with_solvent.lebedev_order = opts.pop('lebedev_order')
        mf.with_solvent.surface_discretization_method = opts.pop(
            'surface_discretization_method', 'ISWIG')
    mf = attach(mf, **opts)
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-13, 3.e-10, 160
    if gpu or 'dfpcm' in kind:
        mf.conv_tol, mf.conv_tol_grad = 1.e-12, 2.e-9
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
    if kind == 'rhf':
        # The independent dense solve below checks to 1e-11.
        obj.response_tol = 1.e-12
    h = obj.kernel()
    assert np.max(abs(h.sum(axis=0))) < 1.e-6
    np.testing.assert_allclose(obj.de_pressure, 10.*GPA*mf.with_pressure.volume_hessian())
    check_slopes(h, lambda delta: energy_grad(run(moved(mol, delta))), mf.e_tot,
                 grad_tol=2.e-6, energy_tol=6.e-6)
    if kind == 'rhf':
        # Build an independent dense response matrix for the small vacuum
        # reference. The default block iteration can drop dependent RHSs
        # before reaching the requested physical tolerance.
        from pyscf import lib

        def direct(op, rhs, **kw):
            identity = np.eye(rhs.shape[-1])
            return np.linalg.solve(identity+op(identity).T, rhs.T).T

        with lib.temporary_env(lib, krylov=direct):
            vacuum = mf.undo_pressure().Hessian().kernel()
        np.testing.assert_allclose(h, vacuum+obj.de_pressure, rtol=0., atol=1.e-11)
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
    old = getattr(gpu, 'cphf_grids', None)
    h = gpu.Hessian().kernel()
    assert getattr(gpu, 'cphf_grids', None) is old
    np.testing.assert_allclose(h, cpu.Hessian().kernel(), rtol=0, atol=3.e-6)
    if kind == 'upbe0':
        gpu.small_rho_cutoff = 1.e-5
        with pytest.raises(NotImplementedError, match='density pruning'):
            gpu.Hessian().kernel()


@pytest.mark.parametrize('kind', ['rhf', 'uhf', 'df', 'pcm', 'pbe', 'upbe0'])
def test_gost_gpu(kind):
    cp = device()
    spin = int(kind.startswith('u'))
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)
    cpu, gpu = (reference(kind, mol, use_gpu, gostshyp=40., pv=6.) for use_gpu in (False, True))
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    c, g = cpu.Hessian(), gpu.Hessian()
    h = g.kernel()
    np.testing.assert_allclose(h, c.kernel(), rtol=0, atol=3.e-6)
    np.testing.assert_allclose(g.de_pressure, c.de_pressure, rtol=0., atol=3.e-7)


@pytest.mark.parametrize('kind', ['rhf', 'uhf', 'df', 'pcm', 'lda', 'pbe', 'upbe0', 'tpss'])
def test_gost_relaxed(kind):
    spin = int(kind.startswith('u'))
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)

    def run(mol):
        return reference(kind, mol, gostshyp=40., pv=6.)

    mf = run(mol)
    obj = mf.Hessian()
    h = obj.kernel()
    assert np.max(abs(h.sum(axis=0))) < 1.e-6
    assert abs(obj.de_pressure).max() > 1.e-3
    check_slopes(h, lambda delta: energy_grad(run(moved(mol, delta))), mf.e_tot,
                 grad_tol=2.e-6, energy_tol=6.e-6)
    if kind == 'rhf':
        cur = mf.nuc_grad_method().kernel()
        new = mol.atom_coords() @ TURN.T+[1., 2., 3.]
        rotated = run(mol.set_geom_(new, unit='Bohr', inplace=False))
        np.testing.assert_allclose(rotated.nuc_grad_method().kernel(), cur @ TURN.T, atol=2.e-8)
        np.testing.assert_allclose(rotated.Hessian().kernel(), TURN @ h @ TURN.T, atol=2.e-7)
        # Failing to add pressure to the CPHF kernel omits the density dependence
        # of the amplitudes even if the explicit pressure Hessian is complete.
        from pyscf import lib
        p = mf.with_pressure
        with lib.temporary_env(p, response=lambda dm, dm1: np.zeros_like(dm1)):
            frozen = mf.Hessian().kernel()
        assert abs(frozen-h).max() > 1.e-5


@pytest.mark.parametrize('cart', [False, True])
@pytest.mark.parametrize('surface', ['ISWIG', 'SWIG'])
def test_gost_fixed(cart, surface):
    """Nontrivial d functions, a contracted sp basis, moving widths, normals and points."""
    mol = gto.M(atom=WATER, basis='cc-pvdz', cart=cart, verbose=0)
    dm = scf.RHF(mol).run().make_rdm1()
    opts = dict(lebedev_order=11, surface_discretization_method=surface, gostshyp=40., pv=6.)
    p = Pressure(mol, **opts)
    h, dv = p.fixed_derivatives(dm)
    assert np.max(abs(h-h.transpose(1, 0, 3, 2))) < 1.e-12
    assert np.max(abs(h.sum(axis=0))) < 1.e-12
    assert np.max(abs(dv.sum(axis=0))) < 1.e-12
    assert np.max(abs(dv-dv.swapaxes(-1, -2))) < 1.e-12

    def slope(delta):
        q = Pressure(moved(mol, delta), **opts)
        return q.grad(dm), q.kernel(dm)[1]

    d = np.zeros((3, 3))
    d[1, 1] = 1.
    differences = []
    for step in (1.e-3, 5.e-4):
        (gp, vp), (gm, vm) = (slope(s*d) for s in (step, -step))
        differences.append((gp-gm)/(2*step)-h[1, :, 1])
        assert abs((vp-vm)/(2*step)-dv[1, 1]).max() < 1.e-7
    coarse, fine = differences
    assert abs(fine).max() < .32*abs(coarse).max()+3.e-8
    assert abs((4*fine-coarse)/3).max() < 1.e-7
    if not cart and surface == 'ISWIG':
        p.max_memory = 8.
        h1, dv1 = p.fixed_derivatives(dm)
        np.testing.assert_allclose(h1, h, atol=2.e-12)
        np.testing.assert_allclose(dv1, dv, atol=2.e-12)
        p.max_memory = .001
        with pytest.raises(MemoryError):
            p.fixed_derivatives(dm)


@pytest.mark.parametrize('suppress', [False, True])
def test_gost_negative_hessian(suppress):
    from pyscf.data import nist

    mol = gto.M(atom=WATER, basis='def2-svp', verbose=0)
    table = np.zeros(120)
    table[[1, 8]] = np.array([.495, .684])/nist.BOHR

    def run(m):
        mf = scf.RHF(m)
        mf.level_shift = .3
        mf = attach(mf, gostshyp=1., radii_table=table, lebedev_order=17,
                    suppress_negative=suppress)
        mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1.e-13, 2.e-10, 180
        mf.conv_tol_cpscf = 1.e-10
        mf.kernel()
        assert mf.converged and mf.with_pressure.info['negative'] == 5
        return mf

    mf = run(mol)
    h = mf.Hessian().kernel()
    # Steep reciprocal on a small negative f. Check quadratic scaling first,
    # then cancel the leading h^2 term without pushing energy FD into roundoff.
    d = np.zeros((3, 3))
    d[1, 1] = 1.
    columns, curvatures = [], []
    for step in (1.e-3, 5.e-4, 2.5e-4):
        (ep, gp), (em, gm) = (energy_grad(run(moved(mol, s*d))) for s in (step, -step))
        columns.append((gp-gm)/(2*step)-h[1, :, 1])
        curvatures.append((ep+em-2*mf.e_tot)/step**2-h[1, 1, 1, 1])
    assert abs(columns[1]).max() < .3*abs(columns[0]).max()+5.e-7
    # Energy differences divide the SCF error by h**2, so use the two
    # larger steps for energies, and the two smaller ones for gradients.
    assert abs(4*columns[2]-columns[1]).max()/3 < 1.e-6
    assert abs(4*curvatures[1]-curvatures[0])/3 < 7.e-6


def test_gost_reference_guards():
    mol = gto.M(atom=WATER, basis='sto3g', verbose=0)
    post = attach(scf.RHF(mol).run(), gostshyp=5.)
    with pytest.raises(ValueError, match='SCF'):
        post.Hessian().kernel()
    mf = reference('rhf', mol, gostshyp=5.)
    mf.with_pressure.gostshyp = 10.
    with pytest.raises(ValueError, match='stale'):
        mf.Hessian().kernel()
    mf.with_pressure.gostshyp = 5.
    with pytest.raises(ValueError, match='converged SCF orbitals'):
        mf.Hessian().kernel(mo_occ=mf.mo_occ*.5)
    mf.mo_energy[:] = 0.
    with pytest.raises(ValueError, match='gap'):
        mf.Hessian().kernel()


def test_narrow_area_second_derivative():
    """Closed-form s Gaussian density convolved with a normalized pressure Gaussian."""
    from electrolites._pressure_integrals import GaussianBasis, Overlaps
    from electrolites._pressure_hessian import SurfaceBlock

    mol = gto.M(atom='He 0 0 0', basis={'He': [[0, [.7, 1.]]]}, verbose=0)
    basis = GaussianBasis(mol, np.ones((1, 1)))
    area = np.array([.00022, .00037, .0008, .0012, .01, 1., 4.])
    width = np.pi*np.log(2.)
    omega = width/area
    c = np.broadcast_to([.2, .31, 1.5], (len(area), 3))
    block = SurfaceBlock(np.arange(len(area)), None, None, None)
    ints = Overlaps(basis, block, c, omega)
    # Density exponent 2*0.7, effective exponent b of the convolution.
    b = 1.4/(1.+1.4*area/width)
    br2 = b*(c*c).sum(axis=1)
    g = (b/np.pi)**1.5*np.exp(-br2)
    for index in range(4):
        coeff = np.zeros((len(area), 4))
        coeff[:, index] = 1.
        h = basis.second(ints, coeff)[2]
        nu = 1.5 if index == 0 else 2.5
        moment = g if index == 0 else 2.*b*c[:, index-1]*g
        exact = (b/width)**2*((br2-nu)**2+nu-2.*br2)*moment
        np.testing.assert_allclose(h, exact, rtol=2.e-8, atol=2.e-10)


@pytest.mark.parametrize('kind', ['rhf', 'uhf'])
@pytest.mark.parametrize('gpu', [False, True], ids=['cpu', 'gpu'])
def test_response_shift(kind, gpu):
    if gpu:
        device()
    spin = int(kind == 'uhf')
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)
    mf = reference(kind, mol, gpu, gostshyp=40., pv=6.)
    obj = mf.Hessian()
    h = obj.kernel()
    assert obj.response_residual < 1.e-10
    obj.level_shift = .3
    shifted = obj.kernel()
    assert obj.response_residual < 1.e-10
    np.testing.assert_allclose(shifted, h, rtol=0., atol=1.e-9)


def test_pressure_bad_response(monkeypatch):
    from pyscf import lib
    mol = gto.M(atom=WATER, basis='sto3g', verbose=0)
    obj = reference('rhf', mol, gostshyp=5.).Hessian()
    obj.level_shift = -.03
    with pytest.raises(ValueError, match='shift'):
        obj.kernel()
    obj.level_shift = 0.
    with lib.temporary_env(obj, max_memory=.001):
        with pytest.raises(MemoryError, match='pressure'):
            obj.kernel()
    # Simulate an inner solve which returns early, with an incorrect result.
    monkeypatch.setattr(lib, 'krylov', lambda op, rhs, **kw: np.zeros_like(rhs))
    with pytest.raises(RuntimeError, match='CPHF/CPKS residual'):
        obj.kernel()
    assert obj.de is None


@pytest.mark.parametrize('kind', ['cam-b3lyp', 'utpss', 'dfpcm', 'udfpcm'])
def test_additional_response_terms(kind):
    spin = int(kind.startswith('u'))
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)

    def run(m):
        return reference(kind, m, gostshyp=40., pv=6.)

    mf = run(mol)
    obj = mf.Hessian()
    h = obj.kernel()
    assert abs(h.sum(axis=0)).max() < 1.e-8
    assert obj.response_residual <= obj.response_tol
    d = np.zeros((3, 3))
    d[1, 1] = 1.
    errors = []
    for step in (.001, .0005):
        gp, gm = (energy_grad(run(moved(mol, t*d)))[1] for t in (step, -step))
        errors.append((gp-gm)/(2*step)-h[1, :, 1])
    assert abs((4*errors[1]-errors[0])/3).max() < 2.e-7
    if 'dfpcm' in kind:
        mf.with_solvent.vdw_scale += .1
    else:
        mf.xc = 'lda'
    with pytest.raises(ValueError, match='stale'):
        obj.kernel()


@pytest.mark.parametrize('symbol, basis', [('He', 'sto3g'), ('H', '6-31g')])
@pytest.mark.parametrize('gpu', [False, True], ids=['cpu', 'gpu'])
def test_atomic_pressure_response(symbol, basis, gpu):
    if gpu:
        device()
    # No virtual orbitals (He) or no occupied beta orbitals (H).
    mol = gto.M(atom=f'{symbol} 1 2 3', basis=basis, spin=int(symbol == 'H'), verbose=0)
    ref = scf.RHF(mol) if symbol == 'He' else scf.uhf.UHF(mol)
    if gpu:
        ref = ref.to_gpu()
    mf = attach(ref, gostshyp=5., pv=10., lebedev_order=11,
                surface_discretization_method='DROP').run()
    assert mf.converged
    obj = mf.Hessian()
    assert abs(obj.kernel()).max() < 1.e-12
    assert obj.response_residual < 1.e-12


@pytest.mark.parametrize('kind', ['cam-b3lyp', 'utpss', 'dfpcm', 'udfpcm'])
def test_additional_gpu(kind):
    cp = device()
    spin = int(kind.startswith('u'))
    mol = gto.M(atom=NH2 if spin else WATER, spin=spin, basis='6-31g', verbose=0)
    cpu, gpu = (reference(kind, mol, dev, gostshyp=40., pv=6.) for dev in (False, True))
    assert isinstance(gpu.mo_coeff, cp.ndarray)
    obj = gpu.Hessian()
    np.testing.assert_allclose(obj.kernel(), cpu.Hessian().kernel(), rtol=0., atol=2.e-7)
    assert obj.response_residual <= obj.response_tol
