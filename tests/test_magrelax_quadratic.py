"""Two-phonon curvature, interference, and wavefunction transport checks."""
from dataclasses import replace
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto
from pyscf.data import nist
from scipy.integrate import quad
from scipy.linalg import block_diag

from benchmarks.magrelax import FIELD, molecule
from benchmarks.magrelax_quadratic import ARCHIVE, FE, TERMS, example, native_replay, quadrature
from electrolites import aniso, magrelax as mr


@pytest.mark.parametrize('gap', [0., .3, 4., 25., 45.])
def test_product_space_against_continuum(gap):
    expected, actual = quadrature(gap)
    assert_allclose(actual, expected, rtol=2.e-11)
    if gap == 25.:
        assert actual[-1] < .5*actual[-2]
    if gap == 4.:
        assert actual[-1] > 1.1*actual[-2]


def test_single_oscillator_two_creation_factor():
    # A single oscillator gives a matrix element sqrt((n+1)(n+2))/2
    # multiplying its curvature. Average explicitly in number states.
    occ = np.arange(96)
    x = np.diag(np.sqrt(occ[1:]), 1)
    x = x+x.T
    p = .4**occ
    average = p[:-2] @ np.diag(.5*x@x, 2)**2 / p.sum()
    bose = .4/.6
    assert_allclose(average, .5*(1+bose)**2, atol=1.e-13)

    # Same label on both legs in the broadened oscillator spectrum.
    # The band below allows two emissions only.
    temp, nu, gamma = 12., 8., 2.
    gap = 2*nu
    g = 4*np.pi**2 * 29979245800.

    def leg(w):
        return (1+1/np.expm1(w/(aniso.KB_CM*temp)))/(np.pi*((w-nu)**2+1))

    integral = quad(lambda w: leg(w)*leg(gap-w), 6., 10., epsrel=1.e-13)[0]
    model = mr.SpinPhononModel([0., gap], [nu], np.zeros((1, 2, 2)),
                               quadratic_cm=[[[[0., .2j], [-.2j, 0.]]]])
    grid = mr.RamanGrid(6., 10., 50, vertices='quadratic')
    r = model.rates(temp, fwhm=gamma, raman=grid)
    assert_allclose(r.two_phonon.generator[0, 1], .5*g*integral*.2**2, rtol=1.e-11)
    assert_allclose(r.raman_pairs()[0, 0], r.two_phonon.generator[0, 1])
    assert_allclose(r.one_phonon.generator, 0.)
    assert_allclose(r.total.generator, model.rates(temp, fwhm=gamma,
                    raman=replace(grid, vertices='coherent', width=2.)).total.generator)


def test_near_cancellation_two_pathways():
    # Gap zero, one common virtual level. Tune the quadratic term to
    # cancel both real propagators at the center of a narrow band.
    e, freq, eta = [0., 0., 20.], 10., .8
    v = np.zeros((1, 3, 3))
    v[0, :2, 2] = v[0, 2, :2] = 1.
    w = np.zeros((1, 1, 3, 3))
    w[0, 0, 0, 1] = w[0, 0, 1, 0] = sum(z/(z*z+eta*eta) for z in (10., 30.))
    grid = mr.RamanGrid(9.999, 10.001, 10, width=eta)
    model = mr.SpinPhononModel(e, [freq], v, quadratic_cm=w)

    def rate(m, kind):
        return m.rates(10., raman=replace(grid, vertices=kind)).two_phonon.generator[0, 1]

    base = rate(model, 'linear')
    assert rate(model, 'coherent') < 2.e-9*base
    assert_allclose(rate(model, 'incoherent'), 2*base, rtol=1.e-8)
    assert_allclose(rate(replace(model, quadratic_cm=-w), 'coherent'), 4*base, rtol=1.e-8)


@pytest.mark.parametrize('kind', TERMS)
def test_degenerate_operators_thermal_balance_and_mode_rotation(kind):
    m = replace(example(0.), frequency_cm=[8., 8.])
    grid = mr.RamanGrid(0., 64., 110, vertices=kind)
    opts = dict(raman=grid, shape='damped', min_gap=100.)
    gen = m.secular(17., **opts)
    r = m.rates(17., **opts)
    assert_allclose(gen.diagonal_block, r.total.generator, rtol=2.e-12, atol=2.e-7)
    flux = r.total.generator*r.total.equilibrium
    assert_allclose(flux, flux.T, rtol=1.e-13)
    scale = abs(gen.dissipator).max()
    assert_allclose(gen.derivative(np.diag(gen.equilibrium)), 0., atol=2.e-14*scale)
    assert_allclose(np.einsum('iijk->jk', gen.dissipator), 0., atol=2.e-14*scale)
    for f, i in zip(*np.triu_indices(3, 1)):
        assert_allclose(r.raman_pairs(f, i).sum(), r.two_phonon.generator[f, i], rtol=1.e-12)

    # Real normal-mode rotation and a complex rotation in the degenerate
    # spin subspace. Transform both mode indices of the curvature.
    rot = np.array([[.6, .8], [-.8, .6]])
    u = block_diag([[.6j, .8], [.8, .6j]], 1.)
    v = np.einsum('am,mij->aij', rot, m.coupling_cm)
    w = np.einsum('am,bn,mnij->abij', rot, rot, m.quadratic_cm)
    other = replace(m, coupling_cm=u.conj().T @ v @ u,
                    quadratic_cm=u.conj().T @ w @ u).secular(17., **opts)
    rho = np.arange(9).reshape(3, 3)+np.eye(3)*.4j
    assert_allclose(other.derivative(u.conj().T @ rho @ u, interaction_picture=True),
                    u.conj().T @ gen.derivative(rho, interaction_picture=True) @ u,
                    atol=1.e-13*scale, rtol=5.e-13)
    shifted = replace(m, quadratic_cm=m.quadratic_cm+3.*np.eye(3)).secular(17., **opts)
    assert_allclose(shifted.dissipator, gen.dissipator, atol=1.e-12*scale)


def test_zero_field_elastic_dephasing():
    w = np.diag([.3, -.3])
    m = mr.SpinPhononModel([0., 2.], [5.], np.zeros((1, 2, 2)), quadratic_cm=[[w]])
    grid = mr.RamanGrid(1., 10., 44)
    q = m.secular(5., raman=grid)
    assert_allclose(q.diagonal_block, 0.)
    assert q.dissipator[0, 1, 0, 1].real < 0.
    rho = np.array([[.5, .5], [.5, .5]])
    assert_allclose(np.trace(q.derivative(rho)), 0.)


def test_basis_field_curvature_and_archive(tmp_path):
    m = example(4.)
    mu = aniso.GE*aniso._spin(1)
    ddm = m.quadratic_cm[:, :, None]*np.array([1., -2., 2.])[:, None, None]
    m = replace(m, moment=mu, moment_curvature=ddm)
    path = tmp_path/'test.npz'
    m.save_npz(path)
    m = mr.SpinPhononModel.load_npz(path)
    assert_allclose(m.moment_curvature, ddm)
    b = aniso.MUB_CM*np.array(FIELD)
    h = np.diag(m.energies_cm) + np.einsum('a,aij->ij', b, mu)
    w = m.quadratic_cm + np.einsum('a,mnaij->mnij', b, ddm)
    rng = np.random.default_rng(38)
    u = np.linalg.qr(rng.normal(size=(3, 3))+1j*rng.normal(size=(3, 3)))[0]
    shifted = mr.SpinPhononModel.from_hamiltonian(u @ h @ u.conj().T, m.frequency_cm,
                u @ m.coupling_cm @ u.conj().T, quadratic_cm=u @ w @ u.conj().T)
    opts = dict(raman=mr.RamanGrid(1., 60., 100))
    a = m.rates(15., field=FIELD, **opts)
    other = shifted.rates(15., **opts)
    assert_allclose(abs(a.quadratic_cm), abs(other.quadratic_cm), atol=2.e-16)
    assert_allclose(a.total.generator, other.total.generator, rtol=2.e-12)
    assert_allclose(a.raman_pairs(), other.raman_pairs(), rtol=2.e-12)
    assert_allclose(m.rates(20.).gap_rate, replace(m, quadratic_cm=None,
                    moment_curvature=None).rates(20.).gap_rate)


def test_cartesian_curvature():
    mol = gto.M(atom='H 0 0 -1; H 0 0 1', basis='sto-3g', unit='Bohr', verbose=0)
    v = np.array([[0., 0., -1.], [0., 0., 1.]])
    hess = .5*np.outer(v, v)
    m = aniso.SpinOrbitModel(np.array([0., 7.]), aniso._spin(.5), np.zeros((3, 2, 2)))
    d2 = np.einsum('ax,by->axby', v, v)
    ddh = d2[..., None, None]*m.moment[1]
    ddm = d2[..., None, None, None]*m.moment
    z = mr.displacements(mol, hess)[1]
    d = np.vdot(v, z)
    q = mr.SpinPhononModel.from_cartesian(m, mol, hess, np.zeros((2, 3, 2, 2)),
                                           curvature=ddh, moment_curvature=ddm)
    assert_allclose(q.quadratic_cm[0, 0], nist.HARTREE2WAVENUMBER*d**2*m.moment[1])
    assert_allclose(q.moment_curvature[0, 0], d**2*m.moment)


def test_invalid_inputs_and_defaults():
    m = example(3.)
    w = m.quadratic_cm.copy()
    with pytest.raises(ValueError, match='shape'):
        replace(m, quadratic_cm=w[0])
    w[1, 0] += 1.
    with pytest.raises(ValueError, match='symmetric'):
        replace(m, quadratic_cm=w)
    w[1, 0] += 1j
    with pytest.raises(ValueError, match='Hermitian'):
        replace(m, quadratic_cm=w)
    with pytest.raises(ValueError, match='operator'):
        replace(m, moment_curvature=w)
    with pytest.raises(ValueError, match='vertices'):
        mr.RamanGrid(1, 2, 12, vertices='raman_i')
    grid = mr.RamanGrid(1., 25., 25)
    plain = replace(m, quadratic_cm=None)
    with pytest.raises(ValueError, match='quadratic_cm'):
        plain.rates(5, raman=replace(grid, vertices='quadratic'))
    with pytest.raises(ValueError, match='symmetric'):
        m.rates(5, raman=replace(grid, scheme='orca'))
    for scheme in ('symmetric', 'orca'):
        g = replace(grid, scheme=scheme)
        a = m.rates(5., raman=replace(g, vertices='linear'))
        b = plain.rates(5., raman=g)
        assert_allclose(a.total.generator, b.total.generator)
        assert_allclose(a.raman_pairs(), b.raman_pairs())


def test_mixed_qdpt_curvature_from_untransported_field_levels():
    ref, hess, solve = molecule('CH2')
    n, h = 3, .04
    b = aniso.MUB_CM*np.asarray(FIELD)
    samples = []

    def eigenvalues(trial):
        u = trial.vectors[:, :n]
        electronic = (u.conj().T @ trial.hamiltonian @ u)*nist.HARTREE2WAVENUMBER
        # Keep stationary eigenvalues. Off-diagonal diagonalization
        # residuals in the displaced eigenbasis can be amplified by h^-2.
        electronic = np.diag(electronic.diagonal().real)
        energies = np.linalg.eigvalsh(electronic + np.einsum('a,aij->ij', b,
                                                            trial.zeeman()[:, :n, :n]))
        return energies - energies.mean()

    def evaluate(mol):
        q = solve(mol)
        samples.append(eigenvalues(q))
        # A different phase at every point must not affect the curvature.
        phase = np.exp(.37j*len(samples)*np.arange(len(q.levels_cm)))
        return replace(q, vectors=q.vectors*phase)

    result = mr.qdpt_derivatives(ref, hess, evaluate, levels=n, step=h, extrapolate=True,
                                  modes=[2, 0], quadratic=True)
    assert len(samples) == 16
    assert_allclose(result.pair_modes, [[2, 0]])
    assert result.pair_overlaps.shape == (1, 8, 3)
    assert result.pair_overlaps.min() > .999
    assert_allclose(result.pair_samples[4:], 2*result.pair_samples[:4])
    assert_allclose(result.pair_samples[:4], h*np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]))
    q = result.model.rates(15., field=FIELD)
    e, v, w = q.total.energies_cm, q.coupling_cm, q.quadratic_cm
    assert np.linalg.norm(w[0, 1]) > 1.e-6
    center = eigenvalues(ref)
    for a, bidx in [(0, 0), (1, 1), (0, 1)]:
        # Electronic eigenvalue curvature includes a change of eigenvectors.
        predicted = np.diag(w[a, bidx]).real.copy()
        for i, energy in enumerate(e):
            predicted[i] += sum(2*(v[a, i, j]*v[bidx, j, i]).real/(energy-e[j])
                                for j in range(n) if i != j)
        predicted -= predicted.mean()
        if a == bidx:
            pp, pm, cp, cm = samples[4*a:4*a+4]
            observed = (16*(pp+pm)-cp-cm-30*center)/(12*h*h)
        else:
            terms = np.array(samples[8:])
            observed = np.array([16, -16, -16, 16, -1, 1, 1, -1]) @ terms/(48*h*h)
        assert_allclose(observed, predicted, atol=2.e-8, rtol=3.e-4)


def test_single_mode_qdpt_has_no_mixed_pairs():
    ref, hess, solve = molecule('O2')
    result = mr.qdpt_derivatives(ref, hess, solve, levels=3, step=.02, quadratic=True)
    assert result.pair_modes.shape == (0, 2)
    assert result.pair_overlaps.shape == (0, 4, 3)
    assert_allclose(np.linalg.norm(result.model.quadratic_cm), .0119042, rtol=2.e-4)
    with pytest.raises(ValueError, match='boolean'):
        mr.qdpt_derivatives(ref, hess, solve, levels=3, quadratic=1)


def test_orca_raman_i_column_scales_with_both_linear_vertices():
    data = json.loads(ARCHIVE.read_text())
    assert data['version'] == '7.0.0'
    base = np.array(data['runs'][0]['rates'])
    for row in data['runs']:
        a, b = row['a'], row['b']
        t, single, double, total = np.array(row['rates']).T
        assert_allclose(t, base[:, 0])
        assert_allclose(single, base[:, 1]*a**2, rtol=1.e-8)
        assert_allclose(double, base[:, 2]*(a*b)**2, rtol=1.e-8)
        assert_allclose(total, single+double, rtol=1.e-8)
    assert max(native_replay()) < 3.e-6


def test_fe_low_modes_including_mixed_curvature():
    m = mr.SpinPhononModel.load_npz(FE)
    assert_allclose(m.frequency_cm, [78.29530129, 94.17816092, 121.70240499])
    opts = dict(field=FIELD, shape='damped', min_gap=.001, raman=mr.RamanGrid(0., 800., 800))
    q = m.rates(20., **opts)
    pairs = q.raman_pairs()
    assert_allclose(pairs[2, 0], 34.81413527, rtol=1.e-8)
    assert_allclose(pairs.sum(), 72.68744302, rtol=1.e-8)
    assert_allclose(q.two_phonon.gap_rate, 50.55699002, rtol=1.e-8)
    assert_allclose(q.total.generator, m.secular(20., **opts).diagonal_block, rtol=1.e-11)
    # The archived model represents only the three lowest normal modes.
    isolated = replace(m, quadratic_cm=None, moment_curvature=None)
    assert_allclose(isolated.rates(20., **opts).two_phonon.gap_rate, .00019140304968, rtol=1.e-8)
