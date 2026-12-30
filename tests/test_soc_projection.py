"""Spin projection compared with independent complete electron sectors."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import dft, gto, scf

from benchmarks.soc_multiplets import pure_model
from benchmarks.soc_projection import CH2, compare, reference
from electrolites import _soc_multiplets as sm
from electrolites import _soc_projection as sp
from electrolites import soc_response, somf


OPTIONS = dict(states=2, lower=2, higher=1, somf_device='cpu')


@pytest.fixture(scope='module')
def methylene():
    return soc_response.multiplet_space(reference())


def test_raising_stretched_coefficient():
    """The normalized projection of <1 alpha 2 alpha | U | 1 alpha 1 beta> is +1."""
    mol = SimpleNamespace(nelec=(2, 0), nelectron=2)
    plus = sm._operator(None, None, np.eye(2)[None], mol.nelec)
    space = SimpleNamespace(_mol=mol, _coeff=(np.eye(2),)*2, _plus=plus)
    z = np.zeros((3, 2, 2))
    z[0, 1, 0], z[0, 0, 1] = 1., -1.
    x = np.zeros((2, 2, 2))
    x[1, 1, 0] = 1.
    g, _, _, _, u = sp._integrate(space, x, np.array([1., 0.]), np.array([1., 0.]),
                                   2, z, np.zeros_like(z), None)
    assert_allclose(g, np.eye(2), atol=1.e-14)
    assert_allclose(u[0, 0, 1], 1., atol=1.e-14)


def test_pure_identity_and_quadrature():
    space = pure_model()
    pair = [1, 2]
    opts = dict(states=pair, lower=pair, higher=pair, method='1e')
    old = space.mix(**opts)
    for points in (None, 13):
        new = space.project(**opts, points=points)
        assert new.metadata['minimum_points'] == 3
        assert_allclose(new.gram, np.eye(7), atol=2.e-14)
        assert_allclose(new.transform, np.eye(7), atol=2.e-14)
        assert_allclose(new.soc, old.soc, atol=1.e-16)
        assert_allclose(new.unmixed_dipoles, old.unmixed_dipoles, atol=2.e-14)
    with pytest.raises(ValueError, match='at least 3'):
        space.project(**opts, points=2)


@pytest.mark.parametrize('model', ['tda', 'projected_hf'])
def test_ch2_full_determinants(methylene, model):
    out = methylene.project(**OPTIONS, energy_model=model)
    errors = compare(methylene, out)
    assert errors['soc'] < 1.e-16
    assert errors['dipole'] < 1.e-12
    assert max(errors.values()) < 2.e-10
    assert_allclose(out.s2, [2., 2., 0., 6.])
    assert_allclose(out.input_s2, methylene.mix(**OPTIONS).s2)
    assert_allclose(out.transform.T @ out.gram @ out.transform, np.eye(4), atol=2.e-13)
    assert out.metadata['points'] == 3
    more = methylene.project(**OPTIONS, energy_model=model, points=11)
    assert_allclose(more.energies, out.energies, atol=2.e-11)
    assert_allclose(more.socc_cm, out.socc_cm, atol=2.e-8)
    if model == 'tda':
        old = methylene.mix(**OPTIONS)
        assert_allclose(out.spin_free, old.spin_free)
        assert_allclose(abs(out.soc-old.soc).max(), 2.404554e-6, atol=3.e-10)
        assert out.projected_h is None
        assert out.metadata['reference_shift'] == 0.
    else:
        assert abs(out.metadata['reference_shift']) > 1.e-6
        assert out.projected_h is not None


def test_mixed_spin_operators(methylene):
    """Include a heavily contaminated singlet generator and its triplet neighbours."""
    out = methylene.project(states=[1, 2, 3], lower=[2, 5], higher=[1, 2],
                            method='1e', weight_tol=.01)
    errors = compare(methylene, out)
    assert errors['soc'] < 1.e-16
    assert max(errors.values()) < 2.e-11
    spin = np.array([s for _, s, _ in out.labels])
    assert_allclose(out.unmixed_dipoles[:, spin[:, None] != spin], 0.)
    assert_allclose(out.soc[abs(spin[:, None]-spin) > 1], 0.)


def test_unprojectable_roots_and_guards(methylene):
    with pytest.raises(ValueError, match='spin weight'):
        methylene.project(lower=1)
    for kwargs in (dict(energy_model='fake'), dict(drop_linear=True), dict(weight_tol=-.1),
                   dict(weight_tol=0.), dict(weight_tol=True), dict(points=1),
                   dict(method='unknown'), dict(degeneracy_tol=np.inf)):
        with pytest.raises(ValueError):
            methylene.project(states=1, **kwargs)
    bad = replace(methylene, sectors={})
    with pytest.raises(ValueError, match='not solved'):
        bad.project(higher=1)
    with pytest.raises(ValueError, match='at least one'):
        methylene.project()


def test_lines_and_area(methylene):
    out = methylene.project(**OPTIONS)
    zero = out.lines(0., tol=out.metadata['degeneracy_tol'])
    assert_allclose(zero['populations'].sum(), 1.)
    assert_allclose(zero['f_stimulated'], 0.)
    assert_allclose(zero['f_length'].sum(), out.oscillator_strengths().sum(), atol=1.e-7)
    lines = out.lines(300.)
    assert np.all(lines['f_length'] >= 0.)
    assert_allclose(lines['f_absorption']-lines['f_stimulated'], lines['f_length'], atol=2.e-15)
    grid = np.linspace(-1., 30., 4097)
    area = np.sum(out.spectrum(grid, temperature=300., fwhm_ev=.2))*(grid[1]-grid[0])
    assert_allclose(area, lines['f_length'].sum(), atol=1.e-12)
    for temp in (-1., np.nan, False):
        with pytest.raises(ValueError, match='temperature'):
            out.lines(temp)


def test_uks_projection():
    mol = gto.M(atom=CH2, basis='sto-3g', spin=2, verbose=0)
    mf = dft.UKS(mol, xc='pbe0')
    mf.grids.level = 0
    mf.run(conv_tol=1.e-12)
    space = soc_response.multiplet_space(mf, collinear='mcol')
    out = space.project(**OPTIONS)
    assert max(compare(space, out).values()) < 1.e-11
    with pytest.raises(NotImplementedError, match='UHF'):
        space.project(**OPTIONS, energy_model='projected_hf')


def test_half_integer_projection():
    mol = gto.M(atom='Li 0 0 0', basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-12)
    space = soc_response.multiplet_space(mf)
    with pytest.raises(ValueError, match='degenerate root group'):
        space.project(higher=1)
    for model in ('tda', 'projected_hf'):
        out = space.project([1, 2, 3], higher=[1, 2, 3], method='1e', energy_model=model)
        assert max(compare(space, out).values()) < 1.e-10
        assert_allclose(out.energies[::2], out.energies[1::2], atol=1.e-13)


@pytest.mark.skipif(not somf._have_gpu(), reason='needs a GPU')
@pytest.mark.parametrize('model', ['tda', 'projected_hf'])
def test_a100(model):
    mf = reference()
    opts = dict(states=2, lower=2, higher=1, energy_model=model)
    cpu = soc_response.projected_multiplets(mf, **opts, somf_device='cpu')
    gpu = soc_response.projected_multiplets(mf.to_gpu(), **opts, somf_device='gpu')
    assert gpu.metadata['backend'] == 'gpu'
    assert_allclose(gpu.energies, cpu.energies, atol=2.e-8, rtol=0.)
    assert_allclose(gpu.socc_cm, cpu.socc_cm, atol=2.e-6)
    assert_allclose(gpu.lines(300.)['f_length'].sum(), cpu.lines(300.)['f_length'].sum(), atol=2.e-9)


def test_projected_rank_and_variational_bound(methylene):
    from benchmarks.soc_projection import convergence
    opts = dict(lower=range(1, 21), method='1e', energy_model='projected_hf')
    with pytest.raises(ValueError, match='rank 19/20'):
        methylene.project(**opts)
    out = methylene.project(**opts, drop_linear=True)
    info = out.metadata['sectors'][-1]
    assert info['dimension'] == 490 and not info['complete']
    assert info['retained'] == 19 and info['discarded'] == 1
    assert out.transform.shape == (21, 20)
    assert out.roots[-1] == (-1, 19) and out.input_roots[-1] == (-1, 20)
    assert_allclose(info['weights'][0], 0., atol=2.e-14)
    assert max(compare(methylene, out).values()) < 3.e-10
    _, curve = convergence(methylene)
    errors = np.array([row[-1] for row in curve])
    assert np.all(np.diff(errors) < 1.e-10)
    assert errors[0] > errors[-1] > 0.


def test_complete_high_spin_space():
    mol = gto.M(atom='H 0 0 0; H 0 0 .95; H 0 1.15 .35', basis='sto-3g', spin=1, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-12)
    out = soc_response.projected_multiplets(mf, higher=1, method='1e', energy_model='projected_hf')
    info = out.metadata['sectors']
    assert info[1]['complete'] and info[1]['dimension'] == 1
    assert not info[0]['complete']
    # All three spatial orbitals are occupied by alpha electrons in the unique quartet.
    density = np.linalg.inv(mf.get_ovlp())
    e = mf.energy_tot(dm=np.stack((density, np.zeros_like(density))))
    assert_allclose(out.spin_free[-1]+out.metadata['reference_shift']+mf.e_tot, e, atol=2.e-12, rtol=0.)


def test_nonorthogonal_input_rotation_and_thermal_groups(methylene):
    """All columns include spin contamination. Rotate a degenerate input group."""
    from scipy.linalg import block_diag
    sec = methylene.sectors[0]
    rng = np.random.default_rng(42)
    u = np.linalg.qr(rng.standard_normal((4, 4)))[0]
    opts = dict(states=[1, 2, 3, 4], method='1e', weight_tol=.01)
    # Synthetic exact degeneracy on real generators only for this invariance test.
    start = replace(sec, energy=np.ones(4)*.2, s2=sec.s2[:4], _x=sec._x[:4])
    rot = replace(start, _x=u @ start._x)
    a, b = (replace(methylene, sectors={0: sector}).project(**opts) for sector in (start, rot))
    assert np.max(abs(a.gram-np.diag(a.gram.diagonal()))) > 1.e-6
    q = block_diag([1.], u)
    m = np.kron(q, np.eye(3))
    assert_allclose(b.gram, q @ a.gram @ q.T, atol=3.e-14)
    assert_allclose(b.transform, q @ a.transform @ q.T, atol=2.e-13)
    assert_allclose(b.soc, m @ a.soc @ m.T, atol=2.e-17)
    assert_allclose(b.unmixed_dipoles, m @ a.unmixed_dipoles @ m.T, atol=1.e-13)
    # Group all sublevels descended from each of the two spin-free energies.
    x, y = (r.lines(1.e5, tol=1.e-3) for r in (a, b))
    assert x['initial_count'].tolist() == [3] and x['final_count'].tolist() == [12]
    assert_allclose(y['f_length'], x['f_length'], atol=2.e-14)
    assert_allclose(x['populations'].sum(), 1., atol=2.e-15)
    assert 0. < x['f_stimulated'][0] < x['f_absorption'][0]


def test_bad_energy_and_weights(methylene):
    for change in (dict(density_fit=True), dict(reference_model='uks')):
        altered = replace(methylene, metadata=dict(methylene.metadata, **change))
        with pytest.raises(NotImplementedError, match='conventional'):
            altered.project(states=1, energy_model='projected_hf')
    altered = replace(methylene, metadata=dict(methylene.metadata, scf_energy=0.))
    with pytest.raises(ValueError, match='inconsistent'):
        altered.project(states=1, energy_model='projected_hf')
    with pytest.raises(ValueError, match='spin weight'):
        methylene.project(lower=1, energy_model='projected_hf', drop_linear=True, weight_tol=.5)
    sec = methylene.sectors[0]
    fake = replace(methylene, sectors={0: replace(sec, _x=2.*sec._x)})
    with pytest.raises(ValueError, match='orthonormal'):
        fake.project(states=1)


@pytest.mark.skipif(not somf._have_gpu(), reason='needs a GPU')
def test_a100_signed_and_rank():
    mf = reference()
    space = soc_response.multiplet_space(mf.to_gpu())
    out = space.project(states=2, lower=range(1, 21), higher=1, energy_model='projected_hf',
                        drop_linear=True, somf_device='gpu')
    assert out.metadata['sectors'][-1]['retained'] == 19
    err = compare(space, out)
    assert err['soc'] < 1.e-11
    assert max(err.values()) < 2.e-8
    grid = np.linspace(0., 20., 8192)
    pol = np.array([1., 1j, 0.])/np.sqrt(2.)
    a = out.spectrum(grid, temperature=1.e5, polarization=pol)
    b = out.spectrum(grid, temperature=1.e5, polarization=pol, device='cpu')
    assert_allclose(a, b, atol=3.e-13, rtol=0.)


@pytest.mark.skipif(not somf._have_gpu(), reason='needs a GPU')
def test_a100_uks_mcol():
    mol = gto.M(atom=CH2, basis='sto-3g', spin=2, verbose=0)
    mf = dft.UKS(mol, xc='pbe0')
    mf.grids.level = 0
    mf.run(conv_tol=1.e-12)
    opts = dict(states=2, lower=2, higher=1, collinear='mcol')
    cpu = soc_response.projected_multiplets(mf, **opts, somf_device='cpu')
    gpu = soc_response.projected_multiplets(mf.to_gpu(), **opts, somf_device='gpu')
    assert_allclose(gpu.energies, cpu.energies, atol=2.e-8, rtol=0.)
    assert_allclose(gpu.socc_cm, cpu.socc_cm, atol=2.e-6)


def test_polarized_sticks_and_broadening(methylene):
    from electrolites import ops
    out = methylene.project(states=[1, 2, 3], lower=[2, 5], higher=[1, 2],
                            method='1e', weight_tol=.01)
    grid = np.linspace(-1., 20., 8192)
    sticks = out.lines(1.e5)
    axes = [out.lines(1.e5, polarization=p)['f_length'] for p in np.eye(3)]
    assert_allclose(np.mean(axes, axis=0), sticks['f_length'], atol=2.e-15)
    curve = out.spectrum(grid, temperature=1.e5)
    assert_allclose(curve, ops.spectrum(sticks, grid, fwhm_ev=.1), atol=2.e-14)
    circ = np.array([1., 1j, 0.])/np.sqrt(2.)
    # Synthetic chiral transition to distinguish absorption from the reversed convention.
    dip = np.zeros((3, 2, 2), complex)
    dip[:, 1, 0], dip[:, 0, 1] = circ, circ.conj()
    chiral = replace(out, energies=np.array([0., .25]), dipoles=dip)
    assert_allclose(chiral.lines(polarization=circ)['f_length'], 0., atol=1.e-16)
    assert_allclose(chiral.lines(polarization=circ.conj())['f_length'], [.5], atol=1.e-16)
    for pol in ([1., 1., 1.], [0., 1.], [1., 0., np.nan]):
        with pytest.raises(ValueError, match='polarization'):
            out.lines(polarization=pol)
    for kwargs in (dict(grid_ev=[]), dict(grid_ev=[1j]), dict(grid_ev=grid, fwhm_ev=-1.),
                   dict(grid_ev=grid, device='invalid')):
        with pytest.raises(ValueError):
            out.spectrum(**kwargs)
    assert_allclose(out.spectrum(grid, tol=100.), 0.)


@pytest.mark.parametrize('gpu', [False, pytest.param(True, marks=pytest.mark.skipif(
    not somf._have_gpu(), reason='needs a GPU'))])
def test_direct_and_incore_jk(gpu, monkeypatch):
    mf = reference()
    space = soc_response.multiplet_space(mf.to_gpu() if gpu else mf)
    xp = sp.array_module(space._coeff[0])
    d = np.random.default_rng(95).normal(size=(5, 14, 14))
    opts = dict(states=[1, 2], lower=[2, 3], higher=1, method='1e', energy_model='projected_hf')
    incore = sp._Hamiltonian(space)
    a = space.project(**opts)
    monkeypatch.setattr(sp, '_ERI_BYTES', 0)
    direct = sp._Hamiltonian(space)
    b = space.project(**opts)
    v1, v2 = (sp.host(engine.potential(xp.asarray(d))) for engine in (incore, direct))
    assert a.metadata['jk'] == 'incore' and b.metadata['jk'] == 'direct'
    assert_allclose(v1, v2, atol=2.e-10, rtol=0.)
    assert_allclose(a.projected_h, b.projected_h, atol=2.e-10, rtol=0.)
    assert_allclose(a.energies, b.energies, atol=2.e-10, rtol=0.)


def test_projected_quartet_odd_spin_ladders():
    """Check both neighbours of an M=3/2 reference, including a complete sextet."""
    mol = gto.M(atom='B 0 0 0', basis='sto-3g', spin=3, verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1.e-12)
    space = soc_response.multiplet_space(mf)
    roots = {k: range(1, len(sec.energy)+1) for k, sec in space.sectors.items()}
    out = space.project(roots[0], lower=roots[-1], higher=roots[1], method='exact',
                        somf_device='cpu', energy_model='projected_hf', drop_linear=True)
    assert out.metadata['sectors'][1]['complete']
    assert set(s for _, s, _ in out.labels) == {.5, 1.5, 2.5}
    assert_allclose(out.energies[::2], out.energies[1::2], atol=1.e-13, rtol=0.)
    assert max(compare(space, out).values()) < 5.e-10


def test_projected_polarization_rotation(methylene):
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_rotvec([-.3, 1.1, .5]).as_matrix()
    mol = methylene._mol
    shifted = mol.atom_coords() @ rot.T+[1.1, .1, -.4]
    new = mol.set_geom_(shifted, unit='Bohr', inplace=False)
    rotated = scf.UHF(new).run(conv_tol=1.e-12, conv_tol_grad=1.e-8, max_cycle=120)
    opts = dict(states=[1, 2], lower=[2, 3], higher=1, method='exact', somf_device='cpu',
                energy_model='projected_hf')
    a = methylene.project(**opts)
    b = soc_response.projected_multiplets(rotated, **opts)
    assert_allclose(a.energies, b.energies, atol=2.e-8, rtol=0.)
    assert_allclose(a.socc_cm, b.socc_cm, atol=1.e-5, rtol=0.)
    e = np.array([1., 1j, 1.])/np.sqrt(3.)
    left = a.lines(300., polarization=e, tol=1.e-6)
    right = b.lines(300., polarization=rot @ e, tol=1.e-6)
    assert_allclose(left['f_length'], right['f_length'], atol=1.e-9, rtol=0.)
