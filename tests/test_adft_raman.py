"""Independent field, displacement and tensor checks of analytical ADFT Raman response."""
import json

import numpy as np
import pytest
from pyscf import gto

from benchmarks import adft_hessian as hess
from benchmarks import adft_raman as bench
from benchmarks.triplet_grad import _polish
from electrolites import adft, multipole


def solve(mol, dm0=None, **kwargs):
    mf = adft.ADFT(mol, fit_tol=4.e-13, **kwargs)
    mf.run(dm0=dm0, conv_tol=1e-13, conv_tol_grad=5e-10, max_cycle=150)
    assert mf.converged
    _polish(mf, tol=8e-12)
    return mf


def _energy_difference(mf, direction, field):
    """Only total SCF energies enter this mixed third derivative."""
    mol = mf.mol
    step, strength = .003, .003
    polar = []
    for k in (-2, -1, 1, 2):
        other = mol.set_geom_(mol.atom_coords()+k*step*direction, unit='Bohr', inplace=False)
        center = mf.copy().reset(other)
        center.chkfile = None
        energies = []
        for j in (-2, -1, 0, 1, 2):
            moved = multipole.with_field(center, efield=j*strength*field)
            moved.kernel(dm0=mf.make_rdm1())
            assert moved.converged
            energies.append(moved.e_tot)
        polar.append(np.array([1., -16, 30, -16, 1]) @ (np.array(energies)-energies[2])
                     / (12*strength**2))
    return np.array([1., -8, 8, -1]) @ polar / (12*step)


@pytest.mark.parametrize('charge,spin,alpha', [(0, 0, 2/3), (1, 1, {'O': .68, 'H': .75})])
def test_field_response(charge, spin, alpha):
    mol = gto.M(atom='O 0 0 0;H .1 0 .96;H .73 .57 -.33', basis='6-31g',
                charge=charge, spin=spin, verbose=0)
    mf = solve(mol, alpha=alpha)
    result = mf.raman_derivative(return_info=True)
    a = result['polarizability']
    b = result['hyperpolarizability']
    d = result['derivative']
    assert d.shape == (3, 3, 3, 3)
    assert result['min_curvature'] > .001
    assert max(v for k, v in result.items() if 'residual' in k) < 1.e-9
    np.testing.assert_allclose(a, multipole.polarizability(mf, velocity=False)['dipole_dipole'],
                               atol=2e-9, rtol=0)
    np.testing.assert_allclose(b, multipole.hyperpolarizability(mf), atol=2e-8, rtol=0)
    # A laboratory rotation rotates both Cartesian polarizability indices.
    axis = np.array([.4, -.25, .8])
    omega = np.cross(axis, np.eye(3)).T
    dr = np.cross(axis, mol.atom_coords())
    np.testing.assert_allclose(np.einsum('ax,axij->ij', dr, d), omega@a-a@omega,
                               atol=1.e-9, rtol=0)
    rng = np.random.default_rng(81)
    direction = rng.normal(size=(3, 3))
    direction /= np.linalg.norm(direction)
    actual = np.einsum('ax,axij,i,j->', direction, d, axis, axis)
    np.testing.assert_allclose(actual, _energy_difference(mf, direction, axis),
                               atol=8.e-6, rtol=0)


def test_restricted_and_empty_limits():
    mol = gto.M(atom='H .11 0 0;H 0 .1 .74', basis='6-31g', verbose=0)
    mf = solve(mol)
    u = solve(mol, np.asarray([.5*mf.make_rdm1()]*2), unrestricted=True)
    np.testing.assert_allclose(mf.raman_derivative(), u.raman_derivative(), atol=2e-9, rtol=0)
    atom = gto.M(atom='He .1 .23 .36', basis='sto-3g', verbose=0)
    empty = solve(atom).raman_derivative(return_info=True)
    for key in ('polarizability', 'hyperpolarizability', 'derivative'):
        np.testing.assert_allclose(empty[key], 0., atol=1.e-12)
    ion = gto.M(atom='H 0 0 0;H .23 .11 .83', charge=1, spin=1, basis='6-31g', verbose=0)
    mf = solve(ion)
    v = np.array([.5, -.6, .1])
    q = np.eye(6)[5].reshape(2, 3)
    np.testing.assert_allclose(v @ mf.raman_derivative()[1, 2] @ v,
                               _energy_difference(mf, q, v), atol=1.e-6, rtol=0)


def test_raman_controls():
    mol = gto.M(atom='H 0 0 0;H 0 0 1.7', basis='6-31g', verbose=0)
    with pytest.raises(ValueError, match='converge the SCF'):
        adft.ADFT(mol).raman_derivative()
    mf = solve(mol)
    u = solve(mol, np.array([.5*mf.make_rdm1()]*2), unrestricted=True)
    with pytest.raises(ValueError, match='unstable orbital response'):
        u.raman_derivative()
    with pytest.raises(ValueError, match='invalid response'):
        mf.raman_derivative(curvature_tol=0.)
    with pytest.raises(ValueError, match='invalid response'):
        mf.raman_derivative(residual_tol=np.nan)
    with pytest.raises(ValueError, match='invalid response'):
        mf.raman_derivative(residual_tol=True)
    applied = multipole.with_field(mf, efield=[0., 0., .001]).run()
    with pytest.raises(NotImplementedError, match='modified core'):
        applied.raman_derivative()
    mf.max_memory = .01
    with pytest.raises(MemoryError, match='max_memory'):
        mf.raman_derivative()
    mf.max_memory = 1000.
    mf.mo_energy[0] += 1.e-3
    with pytest.raises(ValueError, match='canonical SCF'):
        mf.raman_derivative()
    mf.get_hcore = lambda *args: np.eye(mol.nao)
    with pytest.raises(NotImplementedError, match='modified core'):
        mf.raman_derivative()


def test_gpu_raman():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA driver')
    row = json.loads(hess.DATA.read_text())['cation']
    cpu = hess.reference(row).raman_derivative(return_info=True)
    gpu = hess.reference(row, 'gpu').raman_derivative(return_info=True)
    for key in ('polarizability', 'hyperpolarizability', 'derivative'):
        np.testing.assert_allclose(cpu[key], gpu[key], atol=5.e-9, rtol=0)


def test_orca_archive_and_rotation():
    data = json.loads(bench.ARCHIVE.read_text())
    cases = list(bench.collect(data))
    assert len(cases) == 6
    assert sum(len(row['spectrum']) for _, _, _, modes, _ in cases for row in modes) == 64
    name, model, mass, controls, fields = cases[0]
    assert name == 'h2'
    mf = hess.reference(model)
    result = mf.raman(mass=mass, laser_nm=532.)
    modes = bench.spectrum(result)
    assert result['stokes'][0] > 0
    error = abs(bench.aligned(controls[2], modes)-modes)
    assert np.all(error <= [.02, .001, 2e-5, *[5e-5]*6])
    # The pair rotates under a transverse displacement of atom 1.
    length = np.linalg.norm(np.diff(mf.mol.atom_coords(), axis=0))
    a = controls[0]['alpha']
    expected = (a[2]-a[0])/length
    assert abs(result['derivative'][1, 0, 0, 2]-expected) < 2e-8
    assert abs(controls[0]['derivative'][3][4]-expected) > .006
    assert abs(controls[2]['derivative'][3][4]-expected) < 2e-6
    assert abs(fields[-1][0][4, 4]-expected) < 3e-6
    supplied = mf.Hessian(analytic=True).kernel()
    repeat = mf.raman(supplied, mass=mass)
    np.testing.assert_allclose(repeat['activity'], result['activity'], atol=1e-8, rtol=0)
    assert 'stokes' not in repeat


def test_open_shell_field_evidence():
    data = json.loads(bench.ARCHIVE.read_text())
    name, model, _, _, fields = next(case for case in bench.collect(data) if case[0] == 'cation')
    direct = np.asarray(data['cases'][bench.BETA][name]).reshape(3, 3, 3)
    assert abs(direct[0, 1, 1]-direct[1, 0, 1]) > .006
    mf = hess.reference(model)
    result = mf.raman_derivative(return_info=True)
    beta = result['hyperpolarizability']
    np.testing.assert_allclose(beta, fields[1][1][:3, bench._CART], atol=4e-6, rtol=0)
    np.testing.assert_allclose(result['derivative'].reshape(-1, 3, 3),
                               fields[1][0][1:, bench._CART], atol=2e-4, rtol=0)
    assert abs(bench.field_derivatives(model)[1]-beta[2, 2, 2]) < 6e-5
    assert abs(direct[2, 2, 2]-beta[2, 2, 2]) > .058


def test_archive_rejects_mismatched_tensors():
    data = json.loads(bench.ARCHIVE.read_text())
    first = data['cases'][bench.TIGHT]['water_0.002']['spectrum'][0]
    first[3:] = [-x for x in first[3:]]
    assert len(list(bench.collect(data))) == 6
    first[4] *= -1
    with pytest.raises(ValueError, match='inconsistent Raman spectrum'):
        list(bench.collect(data))
    first[4] *= -1
    del data['cases'][bench.POLAR]['water_xy_2']
    with pytest.raises(ValueError, match='incomplete Raman reference set'):
        list(bench.collect(data))
