"""Independent integral, fit and SCF checks of analytical ADFT second derivatives."""
import json

import numpy as np
import pytest
from pyscf import gto

from benchmarks import adft_hessian as bench
from benchmarks.triplet_grad import _polish
from electrolites import adft
from electrolites import _adft_hessian as hess


def solve(mol, dm0=None, **options):
    mf = adft.ADFT(mol, fit_tol=4e-13, **options)
    mf.run(dm0=dm0, conv_tol=1e-13, conv_tol_grad=5e-10, max_cycle=150)
    assert mf.converged
    _polish(mf, tol=8e-12)
    return mf


def test_three_center_gaussian_second_derivative():
    # Include general contractions and f functions. All atoms contribute
    # to the scalar weight, also when the first and last bases differ.
    basis = [[0, [3., 1., .2], [.5, .4, 1.]], [1, [.85, 1.]], [3, [.71, 1.]]]
    mol = gto.M(atom='H 0 0 0;H .2 .12 .7', basis={'H': basis}, verbose=0)
    aux = gto.M(atom=mol.atom, basis='def2-svp', verbose=0)
    first, last = hess._DerivativeBasis(mol), hess._DerivativeBasis(aux)
    assert max(first.residual, last.residual) < 1e-12
    rng = np.random.default_rng(112)
    a = rng.normal(size=aux.nao)
    w = rng.normal(size=(mol.nao, mol.nao))
    w = (w+w.T) / np.linalg.norm(w)
    h = hess._second_overlap(first, last, [(w, a)])
    np.testing.assert_allclose(h, h.T, atol=1.e-11, rtol=0)
    step = 1.e-5
    dx = rng.normal(size=mol.atom_coords().shape)

    def gradient(coeff):
        xyz = mol.atom_coords()+coeff*step*dx
        left, right = (m.set_geom_(xyz, unit='Bohr', inplace=False) for m in (mol, aux))
        d = hess._first_three(left, right, 'int3c1e_ip1')
        return np.einsum('xijk,ij,k->x', d, w, a)

    fd = (gradient(1)-gradient(-1))/(2*step)
    np.testing.assert_allclose(h @ dx.ravel(), fd, atol=2e-8, rtol=0)


@pytest.mark.parametrize('spin', [0, 1])
def test_fixed_ao_fit_derivatives(spin):
    mol = gto.M(atom='O 0 0 0;H .1 0 .96;H .73 .57 -.33', charge=spin,
                spin=spin, basis='6-31g', verbose=0)
    mf = solve(mol, alpha={1: .74, 8: .68})
    p = mf._spins(mf.make_rdm1())
    total = mf._fac * p.sum(axis=0)
    j1, j2 = hess._coulomb(mf.fit, total)
    x1, x2, projection = hess._exchange(mf.fit, p, mf._solve(p))
    assert projection < 1e-12
    np.testing.assert_allclose(j2, j2.T, atol=1e-11, rtol=0)
    np.testing.assert_allclose(x2, x2.T, atol=1e-11, rtol=0)
    d = np.random.default_rng(880).normal(size=mol.atom_coords().shape)
    d /= np.linalg.norm(d)
    step = 2.e-5

    def values(sign):
        moved = mol.set_geom_(mol.atom_coords()+sign*step*d, unit='Bohr', inplace=False)
        trial = mf.copy().reset(moved)
        fit = trial.fit
        fits = trial._solve(p)
        vx = fit.vx(np.asarray([f.a for f in fits]))
        return fit.j(total), fit.j_gradient(total).ravel(), vx, fit.x_gradient(p, fits).ravel()

    for a, b, analytic in zip(values(1), values(-1), (j1, j2, x1.swapaxes(0, 1), x2)):
        sample = np.einsum('a,a...->...', d.ravel(), analytic)
        np.testing.assert_allclose(sample, (a-b)/(2*step), atol=1e-8, rtol=0)


@pytest.mark.parametrize('spin,alpha', [(0, 'HF'), (1, {1: .75, 8: .68})])
def test_molecular_hessian_and_dipole_derivative(spin, alpha):
    mol = gto.M(atom='O 0 0 0;H .1 0 .96;H .73 .57 -.33', charge=spin, spin=spin,
                basis='6-31g', verbose=0)
    mf = solve(mol, alpha=alpha)
    dm = mf.make_rdm1().copy()
    calc = mf.Hessian(analytic=True)
    h = calc.kernel().transpose(0, 2, 1, 3).reshape(9, 9)
    mu = calc.dipole_derivatives
    assert mu.shape == (3, 3, 3)
    assert calc.max_asymmetry < 1.e-9 and calc.max_translation < 1.e-9
    assert 0 < calc.min_curvature and calc.response_residual < 1.e-10
    assert calc.estimated_memory_mb > 0
    np.testing.assert_allclose(mu.sum(axis=0), np.eye(3)*mol.charge, atol=1e-10)
    np.testing.assert_array_equal(mf.make_rdm1(), dm)
    step = np.random.default_rng(73).normal(size=(3, 3))
    step /= np.linalg.norm(step)
    fd = bench.finite_difference(mf, step)
    projected = step.ravel() @ np.hstack((h, mu.reshape(9, 3)))
    np.testing.assert_allclose(projected, fd, atol=5e-8, rtol=0)

    # Independently differentiate the SCF energies twice at a longer
    # step. No gradient or response quantity enters this stencil.
    delta = .004
    curv = 0.
    for multiplier, weight in ((1, 16.), (2, -1.)):
        for sign in (1, -1):
            xyz = mol.atom_coords() + sign * multiplier * delta * step
            moved = mol.set_geom_(xyz, unit='Bohr', inplace=False)
            curv += weight * (solve(moved, dm, alpha=alpha).e_tot-mf.e_tot)
    curv /= 12*delta**2
    assert abs(curv-step.ravel() @ h @ step.ravel()) < 2.e-7

    # A general off-equilibrium geometry needs the force term in the
    # rotational sum rule, which also tests the Cartesian index ordering.
    g = mf.Gradients().kernel()
    pos = mol.atom_coords()
    torque = np.cross(step, g)+np.cross(pos, (h @ step.ravel()).reshape(3, 3))
    np.testing.assert_allclose(torque.sum(axis=0), 0., atol=1.e-9)
    dip = mol.atom_charges() @ pos - np.einsum(
        'xij,ij->x', mol.intor('int1e_r'), dm.sum(axis=0) if spin else dm)
    axis = np.array([.34, -.71, .2])
    np.testing.assert_allclose(np.cross(axis, pos).ravel() @ mu.reshape(9, 3),
                               np.cross(axis, dip), atol=1.e-9)


def test_analytical_vs_numerical_and_restricted_limit():
    mol = gto.M(atom='H .11 0 0;H 0 .1 .74', basis='6-31g', verbose=0)
    mf = solve(mol)
    num = mf.Hessian(step=.001, order=4).kernel()
    analytic = mf.Hessian(analytic=True).kernel()
    np.testing.assert_allclose(analytic, num, atol=2e-7, rtol=0)
    unrestricted = solve(mol, np.array([.5*mf.make_rdm1()]*2), unrestricted=True)
    np.testing.assert_allclose(analytic, unrestricted.Hessian(analytic=True).kernel(),
                               atol=2e-9, rtol=0)


def test_empty_virtual_and_empty_spin():
    mol = gto.M(atom='He .1 .23 .36', basis='sto-3g', verbose=0)
    calc = solve(mol).Hessian(analytic=True)
    np.testing.assert_allclose(calc.kernel(), 0., atol=1e-11)
    np.testing.assert_allclose(calc.dipole_derivatives, 0., atol=1e-11)
    mol = gto.M(atom='H 0 0 0;H .23 .11 .83', basis='6-31g', charge=1, spin=1, verbose=0)
    mf = solve(mol)
    calc = mf.Hessian(analytic=True)
    h = calc.kernel()
    step = np.eye(6)[5].reshape(2, 3)
    row = np.r_[h[1, :, 2, :].ravel(), calc.dipole_derivatives[1, 2]]
    np.testing.assert_allclose(row, bench.finite_difference(mf, step), atol=5e-8, rtol=0)


def test_hessian_guards():
    mol = gto.M(atom='H 0 0 0;H 0 0 1.7', basis='6-31g', verbose=0)
    with pytest.raises(ValueError, match='converge the SCF'):
        adft.ADFT(mol).Hessian(analytic=True).kernel()
    mf = solve(mol)
    with pytest.raises(ValueError, match='numerical'):
        mf.Hessian(analytic=True, order=2)
    u = solve(mol, np.array([.5*mf.make_rdm1()]*2), unrestricted=True)
    with pytest.raises(ValueError, match='unstable orbital response'):
        u.Hessian(analytic=True).kernel()
    mf.max_memory = .01
    with pytest.raises(MemoryError, match='max_memory'):
        mf.Hessian(analytic=True).kernel()
    mf.max_memory = 1000.
    mf.mo_energy[0] += 1.e-3
    with pytest.raises(ValueError, match='canonical SCF'):
        mf.Hessian(analytic=True).kernel()


def test_numfreq_archive():
    data = json.loads(bench.ARCHIVE.read_text())
    cases = list(bench.collect(data))
    assert len(cases) == 6
    for name, model, _, _, ref in cases:
        if name == 'water_3':
            mf = bench.reference(model)
            calc = mf.Hessian(analytic=True)
            h = calc.kernel().transpose(0, 2, 1, 3).reshape(9, 9)
            np.testing.assert_allclose(h, ref[:, :9], atol=1.e-6, rtol=0)
            np.testing.assert_allclose(calc.dipole_derivatives.reshape(9, 3),
                                       ref[:, 9:], atol=8.e-6, rtol=0)

            row = data['cases'][f'{name}_{bench.H}']
            modes = bench.spectrum(mf.mol, h, calc.dipole_derivatives, row['mass'])
            error = abs(bench.aligned(row, modes)-modes)
            assert np.all(error <= [.02, .003, 2e-6, 2e-6, 2e-6])


def test_internal_mode_archive_checks():
    data = json.loads(bench.ARCHIVE.read_text())
    assert sum(len(row['spectrum']) for row in data['cases'].values()) == 32
    # Eigenvector phases are arbitrary. A single Cartesian reversal or
    # inconsistent intensity corrupts the archived observable.
    first = data['cases'][f'water_{bench.H}']['spectrum'][0]
    first[2:] = [-v for v in first[2:]]
    assert len(list(bench.collect(data))) == 6
    first[3] *= -1
    with pytest.raises(ValueError, match='inconsistent NumFreq spectrum'):
        list(bench.collect(data))
    first[3] *= -1
    first[1] += .01
    with pytest.raises(ValueError, match='inconsistent NumFreq spectrum'):
        list(bench.collect(data))


def test_gpu_hessian():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no CUDA driver')
    row = json.loads(bench.DATA.read_text())['cation']
    cpu = bench.reference(row).Hessian(analytic=True)
    gpu = bench.reference(row, 'gpu').Hessian(analytic=True)
    np.testing.assert_allclose(cpu.kernel(), gpu.kernel(), atol=5.e-9, rtol=0)
    np.testing.assert_allclose(cpu.dipole_derivatives, gpu.dipole_derivatives,
                               atol=5.e-9, rtol=0)
