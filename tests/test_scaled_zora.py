"""Scalar ZORA small-component norms and single-point orbital energies."""
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy.integrate import quad
from scipy.special import erf
from pyscf import dft, gto, scf

from benchmarks import scaled_zora as bench
from electrolites import scalar_rel as sr


def hcl(nucmod=None):
    return gto.M(atom='Cl 0 .1 0; H .03 0 2.4', unit='Bohr',
                 basis='3-21g', nucmod=nucmod or {}, verbose=0)


def reference(mol, method=scf.RHF, **options):
    ref = sr.scalar_relativistic(method(mol), 'zora', grid=(160, 194), **options)
    ref.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    assert ref.converged
    return ref


@pytest.mark.parametrize('z,tol', [(10, 1.e-6), (20, 1.4e-5), (40, 3.2e-4), (80, .04)])
def test_hydrogenic_1s(z, tol):
    mf = sr.scalar_relativistic(scf.RHF(bench.ion(z)), 'zora', potential='nuclear',
                                light_speed=bench.C, grid=(500, 50)).run()
    result = sr.scaled_zora(mf)
    energy, norm = bench.dirac(z)
    assert abs(result['mo_energy'][0] - energy) < tol
    assert abs(result['small_norm2'][0] - norm) < tol / 9500
    assert abs(mf.mo_energy[0] - energy) > 1000 * tol
    assert result['scale'][0] == pytest.approx(1 / (1 + norm), abs=tol / 9500)


def test_heavy_ion_basis_convergence():
    # Six angular points suffice for s functions. A fine radial grid is
    # essential for the additional steep exponents at the point nucleus.
    energy, norm = bench.dirac(80)
    errors = []
    for n in (31, 39):
        mf = sr.scalar_relativistic(scf.RHF(bench.ion(80, n)), 'zora',
                                    potential='nuclear', light_speed=bench.C,
                                    grid=(4600, 6)).run()
        result = sr.scaled_zora(mf)
        errors.append(abs(result['mo_energy'][0] - energy))
    assert errors[1] < 2.e-5 < errors[0] < 4.e-4
    assert abs(result['small_norm2'][0] - norm) < 1.e-9


@pytest.mark.parametrize('finite', [False, True])
def test_one_gaussian_radial_integral(finite):
    # Normalize the radial kinetic-energy density of a single Gaussian.
    # No molecular grid, libcint derivative matrix or model-potential code.
    z, c = 40, bench.C
    alpha, zeta = 1300., 2000.
    mol = gto.M(atom=[[z, (0, 0, 0)]], basis=[[0, (alpha, 1.)]], spin=1,
                charge=z - 1, nucmod=(lambda *args: zeta) if finite else {}, verbose=0)

    def density(x):
        r = x / np.sqrt(2 * alpha)
        charge = z * (erf(np.sqrt(zeta) * r) if finite else 1.)
        return x**4 * np.exp(-x*x) / (1 + charge / (2 * c**2 * r))**2

    integral = quad(density, 0, np.inf, epsabs=1.e-13, epsrel=1.e-13)[0]
    expected = (3 * alpha / (4 * c**2)) * (8 / (3 * np.sqrt(np.pi))) * integral
    helper = sr.ScalarHelper(mol, 'zora', 'nuclear', grid=(400, 50), light_speed=c)
    assert_allclose(helper.zora_norm_matrix(), [[expected]], atol=1.e-13, rtol=1.e-10)


@pytest.mark.parametrize('potential', sr.POTENTIALS)
@pytest.mark.parametrize('finite', [True, False])
def test_derivative_of_kinetic_matrix(monkeypatch, potential, finite):
    # Under V -> V + delta the denominator derivative is Q. Keep the
    # additive nuclear term in hcore fixed to isolate this contribution.
    mol = hcl(gto.mole.dyall_nuc_mod if finite else None)

    def helper():
        return sr.ScalarHelper(mol, 'zora', potential, grid=(200, 302))

    q = helper().zora_norm_matrix()
    assert_allclose(q, q.T, atol=2.e-16, rtol=0)
    assert np.linalg.eigvalsh(q).min() > 0
    potential_at = sr._model_potential

    def h(delta):
        monkeypatch.setattr(sr, '_model_potential',
                            lambda *args: potential_at(*args) + delta)
        return helper().get_hcore()

    step = 1.
    derivative = (h(step) - h(-step)) / (2 * step)
    # The finite difference integrates the free-particle term on the grid.
    # Replace that contribution with the known kinetic integral as in Q.
    grid = dft.gen_grid.Grids(mol)
    grid.atom_grid, grid.prune = helper().grid, None
    grid.build()
    grad = mol.eval_gto('GTOval_ip', grid.coords)
    t_grid = .5 * sum(g.T @ (g * grid.weights[:, None]) for g in grad)
    free = (mol.intor_symmetric('int1e_kin') - t_grid) / (2 * helper().light_speed**2)
    assert_allclose(q, derivative + free, atol=2.e-13, rtol=2.e-9)


def test_constant_shift_of_hydrogenic_potential(monkeypatch):
    # Both the explicit scalar potential and the kinetic denominator shift.
    c, z, delta = bench.C, 20, 3.5
    mol = bench.ion(z)
    s = mol.intor_symmetric('int1e_ovlp')
    potential_at = sr._model_potential

    def solve(shift):
        monkeypatch.setattr(sr, '_model_potential', lambda *args: potential_at(*args) + shift)
        ref = sr.scalar_relativistic(scf.RHF(mol), 'zora', potential='nuclear',
                                     light_speed=c, grid=(500, 50))
        ref.with_x2c.external = (shift * s, s * 0)
        return sr.scaled_zora(ref.run())

    a, b = solve(0.), solve(delta)
    assert abs(b['unscaled'][0] - a['unscaled'][0] - delta) > .01
    assert abs(b['mo_energy'][0] - a['mo_energy'][0] - delta) < 2.e-8


def test_one_centre_and_nonrelativistic_limit():
    mol = hcl()
    c = bench.C
    options = dict(method='zora', potential='nuclear', light_speed=c, grid=(200, 194))
    helper = sr.ScalarHelper(mol, one_centre=True, **options)
    q = helper.zora_norm_matrix()
    expected = mol.intor_symmetric('int1e_kin') / (2 * c**2)
    for ia, (_, _, p, r) in enumerate(mol.aoslice_by_atom()):
        atom = gto.M(atom=[[mol.atom_charge(ia), (0, 0, 0)]], basis='3-21g',
                     spin=1, verbose=0)
        expected[p:r, p:r] = sr.ScalarHelper(atom, **options).zora_norm_matrix()
    assert_allclose(q, expected, atol=1.e-14, rtol=1.e-11)
    fast = sr.ScalarHelper(mol, 'zora', light_speed=1.e8, grid=(180, 194))
    assert_allclose(fast.zora_norm_matrix() * 2.e16, mol.intor_symmetric('int1e_kin'),
                    rtol=1.e-11, atol=1.e-12)


@pytest.mark.parametrize('method', ['rhf', 'uhf', 'rohf', 'ghf', 'rks', 'uks'])
def test_post_scf_orbitals(method):
    open_shell = method in ('uhf', 'rohf', 'uks')
    # Water and its cation have an isolated frontier orbital even on a coarse grid.
    mol = gto.M(atom='O 0 0 .04; H .1 .94 -.03; H 0 -.24 .97',
                spin=int(open_shell), charge=int(open_shell), basis='sto-3g', verbose=0)
    ctor = {'rhf': scf.RHF, 'uhf': scf.UHF, 'rohf': scf.ROHF,
            'rks': dft.RKS, 'uks': dft.UKS, 'ghf': scf.GHF}[method]

    def build(mol):
        ref = ctor(mol)
        if method.endswith('ks'):
            ref.xc = 'lda,vwn'
            ref.grids.level = 0
        return ref

    mf = reference(mol, build)
    e0, c0, density = mf.mo_energy.copy(), mf.mo_coeff.copy(), mf.make_rdm1()
    total, h = mf.e_tot, mf.get_hcore()
    result = sr.scaled_zora(mf)
    assert np.array_equal(mf.mo_energy, e0) and np.array_equal(mf.mo_coeff, c0)
    assert np.array_equal(mf.make_rdm1(), density)
    assert mf.e_tot == total and np.array_equal(h, mf.get_hcore())
    q = mf.with_x2c.zora_norm_matrix()
    if method == 'ghf':
        q = np.kron(np.eye(2), q)
    expected = (c0.conj().swapaxes(-1, -2) @ q @ c0).diagonal(axis1=-2, axis2=-1)
    assert expected.shape == result['mo_energy'].shape == e0.shape
    assert_allclose(result['small_norm2'], expected, rtol=1.e-12, atol=1.e-15)
    assert_allclose(result['mo_energy'], e0 / (1 + expected), atol=1.e-12, rtol=0)
    assert (result['scale'] > 0).all() and (result['scale'] < 1).all()
    # Changing an arbitrary complex orbital phase cannot affect the norm.
    mf.mo_coeff = c0 * np.exp(1j * np.arange(c0.shape[-1]))
    other = sr.scaled_zora(mf)
    for k in result:
        assert_allclose(result[k], other[k], rtol=1.e-13, atol=1.e-15)
    result['unscaled'][...] = 0
    assert np.array_equal(mf.mo_energy, e0)


def test_no_implicit_scaling(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('ordinary SCF or gradient requested scaled ZORA data')

    monkeypatch.setattr(sr.ScalarHelper, 'zora_norm_matrix', forbidden)
    mf = reference(gto.M(atom='H 0 0 0; F 0 0 1', basis='sto-3g', verbose=0))
    assert_allclose(mf.Gradients().kernel().sum(axis=0), 0, rtol=0, atol=1.e-8)


def test_reject_inconsistent_references():
    mol = gto.M(atom='He 0 0 0', basis='3-21g', verbose=0)
    mf = scf.RHF(mol)
    for other in (mf, sr.scalar_relativistic(mf, 'dkh1')):
        with pytest.raises(ValueError, match='zora'):
            sr.scaled_zora(other)
    with pytest.raises(ValueError, match='requires ZORA'):
        sr.ScalarHelper(mol, 'x2c').zora_norm_matrix()
    for speed in (0., -2., np.nan, np.inf):
        with pytest.raises(ValueError, match='light_speed'):
            sr.ScalarHelper(mol, 'zora', light_speed=speed)
    zora = sr.scalar_relativistic(mf, 'zora', grid=(100, 50))
    with pytest.raises(ValueError, match='converged'):
        sr.scaled_zora(zora)
    zora.run()
    zora.with_x2c.potential = 'nuclear'
    with pytest.raises(ValueError, match='settings changed'):
        sr.scaled_zora(zora)
    zora.with_x2c.potential = 'model'
    zora.mo_coeff *= 1.1
    with pytest.raises(ValueError, match='normalized'):
        sr.scaled_zora(zora)
    zora.mo_energy[0] = np.nan
    with pytest.raises(ValueError, match='finite real'):
        sr.scaled_zora(zora)
    zora.mo_energy = zora.mo_energy[:1]
    with pytest.raises(ValueError, match='incompatible'):
        sr.scaled_zora(zora)


@pytest.mark.parametrize('spin,method,block', [(0, 'sap', False), (1, 'model', False),
                                              (0, 'nuclear', True)])
def test_gpu(spin, method, block):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    atoms = 'O 0 0 .04; H .1 .94 -.03; H 0 -.24 .97' if spin else 'Cl 0 0 0; H 0 .1 1.27'
    mol = gto.M(atom=atoms, charge=spin, spin=spin, basis='3-21g', verbose=0)
    factory = scf.UHF if spin else scf.RHF
    kwargs = dict(grid=(200, 194), potential=method, one_centre=block)
    cpu = sr.scalar_relativistic(factory(mol), 'zora', **kwargs)
    cpu.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    gpu = sr.scalar_relativistic(factory(mol).to_gpu(), 'zora', **kwargs)
    gpu.conv_tol, gpu.conv_tol_grad = 1.e-12, 1.e-9
    gpu.kernel(dm0=cp.asarray(cpu.make_rdm1()))
    assert cpu.converged and gpu.converged
    q = gpu.with_x2c.zora_norm_matrix()
    assert isinstance(q, cp.ndarray)
    assert_allclose(q.get(), cpu.with_x2c.zora_norm_matrix(), rtol=1.e-11, atol=2.e-15)
    a, b = sr.scaled_zora(cpu), sr.scaled_zora(gpu)
    for key in a:
        assert isinstance(b[key], cp.ndarray)
        assert_allclose(b[key].get(), a[key], rtol=0,
                        atol=5.e-8 if key in ('unscaled', 'mo_energy') else 5.e-11)


def test_orca7_switch_and_velocity_control():
    data = json.loads(bench.DATA.read_text())
    assert list(data) == list(bench.CASES)
    for name, row in data.items():
        on, off = bench.orca_input(name, True), bench.orca_input(name, False)
        assert on.replace('ScaleZORA true', 'ScaleZORA false') == off
        assert row['count'] > 0 and row['max_change'] == 0.
        assert row['on'] == row['off']
        assert abs(row['on']['printed'] - row['on']['gbw']) < 5.1e-7
    # The simple keyword agrees with an explicit rhoZORA input. The same
    # potential terms with the default DKH4 density give a different core.
    assert data['ar_keyword'] == data['ar_zora']
    assert abs(data['ar_model']['on']['gbw'] - data['ar_zora']['on']['gbw']) > 1.e-4
    # A positive control: changing C in the same %rel block changes the 1s energy.
    assert data['ar_fast']['off']['gbw'] - data['ar']['off']['gbw'] > .6
    for name in ('ar', 'ar_fast', 'ca19'):
        result = bench.solve(name)
        assert abs(result['unscaled'] - data[name]['off']['gbw']) < 5.e-7
        assert result['mo_energy'] - data[name]['on']['gbw'] > .2


def test_gpu_ion_standard_eigenproblem(monkeypatch):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    from gpu4pyscf.lib import cusolver

    def fail(*args, **kwargs):
        raise cusolver.LinAlgError('generalized solver unavailable')

    monkeypatch.setattr(cusolver, 'eigh', fail)
    mol = bench.ion(20)
    ref = sr.scalar_relativistic(scf.RHF(mol).to_gpu(), 'zora', potential='nuclear',
                                light_speed=bench.C, grid=(500, 50)).run()
    result = sr.scaled_zora(ref)
    assert isinstance(result['mo_energy'], cp.ndarray)
    assert abs(result['mo_energy'][0].item() - bench.dirac(20)[0]) < 1.4e-5
    h, s, v = ref.get_hcore(), ref.get_ovlp(), ref.mo_coeff[:, 0]
    assert cp.linalg.norm(h @ v - ref.mo_energy[0] * (s @ v)) < 1.e-6
    # Do not retry with possibly overwritten matrices.
    with pytest.raises(cusolver.LinAlgError):
        ref.eig(h, s, overwrite=True)
    assert not hasattr(ref.undo_x2c(), 'with_x2c')
    cpu = ref.to_cpu()
    assert cpu.with_x2c.xp is np
    assert_allclose(sr.scaled_zora(cpu)['mo_energy'][0], result['mo_energy'][0].item(),
                    atol=1.e-10, rtol=0)



def test_scaling_needs_convergence_under_the_current_hamiltonian():
    nr = scf.RHF(gto.M(atom='Ne 0 0 0', basis='3-21g', verbose=0)).run()
    ref = sr.scalar_relativistic(nr, 'zora', potential='nuclear', grid=(180, 110))
    assert nr.converged and np.array_equal(nr.mo_coeff, ref.mo_coeff)
    ref.get_hcore()
    with pytest.raises(ValueError, match='converged'):
        sr.scaled_zora(ref)
    for potential in ('nuclear', 'model'):
        ref.reset()
        ref.with_x2c.potential = potential
        ref.get_hcore()
        with pytest.raises(ValueError, match='converged'):
            sr.scaled_zora(ref)
        ref.run()
        assert np.isfinite(sr.scaled_zora(ref)['mo_energy']).all()
    assert ref.to_cpu() is ref
    assert not ref.undo_x2c().converged
    ref.with_x2c.reset()
    with pytest.raises(ValueError, match='converged'):
        sr.scaled_zora(ref)
    ref.get_hcore()
    with pytest.raises(ValueError, match='converged'):
        sr.scaled_zora(ref)
    ref.run()
    assert np.isfinite(sr.scaled_zora(ref)['mo_energy']).all()


def test_gpu_zora_keeps_only_current_eigenpairs():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    mol = gto.M(atom='Ne 0 0 0', basis='3-21g', verbose=0)
    cpu = reference(mol, potential='nuclear')
    gpu = cpu.to_gpu()
    gpu.get_hcore()
    assert gpu.to_gpu() is gpu
    a, b = sr.scaled_zora(cpu), sr.scaled_zora(gpu)
    assert_allclose(a['mo_energy'], b['mo_energy'].get(), atol=1.e-11, rtol=0)
    assert_allclose(sr.scaled_zora(gpu.to_cpu())['mo_energy'], a['mo_energy'], atol=1.e-11)
    # Rebuilding the AO matrix after conversion must preserve current eigenpairs.
    cpu_copy = gpu.to_cpu()
    cpu_copy.get_hcore()
    assert_allclose(sr.scaled_zora(cpu_copy)['mo_energy'], a['mo_energy'], atol=1.e-11, rtol=0)
    gpu.with_x2c.potential = 'model'
    with pytest.raises(ValueError, match='converged|settings'):
        sr.scaled_zora(gpu.to_cpu())
