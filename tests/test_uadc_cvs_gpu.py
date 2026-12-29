"""GPU core ionization, projected solver and sudden-approximation XPS."""
from copy import copy

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf.data.nist import HARTREE2EV

cp = pytest.importorskip('cupy')
pytest.importorskip('pyscf.adc.uadc_ip_cvs')
from benchmarks.uadc import CH2, reference  # noqa: E402
from benchmarks.uadc_cvs import N2, OH, gpu_errors, spin_orbital  # noqa: E402
from electrolites import uadc_gpu  # noqa: E402
from electrolites.uadc_cvs import CVSIP  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def _device():
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no CUDA device')
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f'CUDA unavailable: {exc}')


@pytest.fixture(scope='module')
def nh2():
    return reference()


def check_observables(a):
    s = a.mol.intor('int1e_ovlp')
    dyson = np.asarray(a.compute_dyson_mo())
    assert_allclose(np.einsum('spn,pq,sqn->n', dyson, s, dyson), a.P, atol=1.e-11, rtol=0.)
    dm = np.asarray(a.make_rdm1(ao_repr=True))
    counts = np.tile(np.asarray(a._scf.nelec)[:, None], (1, len(a.E)))
    for i, label in enumerate(a.spin_channels):
        spin = int(label == 'beta')
        counts[spin, i] -= 1
        assert_allclose(a.X[1-spin][:, i], 0., atol=1.e-12)
    assert_allclose(np.einsum('snpq,pq->sn', dm, s), counts, atol=1.e-10, rtol=0.)
    assert_allclose(a.U.T @ a.U, np.eye(len(a.E)), atol=1.e-11, rtol=0.)


def test_complete_projected_spectrum(nh2):
    data = spin_orbital(nh2, ([0], [0]))
    a = CVSIP(nh2, ncvs=1)
    a.kernel(nroots=len(data.rows))
    assert a.U.shape == (data.dimension, len(data.rows))
    assert max(gpu_errors(data, a).values()) < 1.e-10
    assert_allclose(a.P.sum(), np.sum(np.vstack(data.transition)**2), atol=1.e-11, rtol=0.)
    for weights in a.one_hole_weights():
        assert_allclose(weights.sum(axis=1), 1., atol=1.e-11, rtol=0.)
    assert_allclose(np.delete(a.U, data.rows, axis=0), 0., atol=0., rtol=0.)
    assert a.conv.all() and max(a.residual) < 1.e-10


def test_selected_sites_and_frozen_mos(nh2):
    core = ([1, 3], [2])
    frozen = ([0, 2, 6], [1, 5])
    data = spin_orbital(nh2, core, frozen)
    a = CVSIP(nh2, core_orbitals=core, frozen=frozen)
    a.kernel(nroots=6)
    assert max(gpu_errors(data, a).values()) < 1.e-10
    check_observables(a)
    for d, indices, occ in zip(a.make_rdm1(), frozen, nh2.mo_occ):
        for j in indices:
            assert_allclose(d[:, j, j], occ[j], atol=1.e-12)


def test_spin_flip_and_orbital_permutation(nh2):
    other = copy(nh2)
    other.mol = nh2.mol.copy()
    other.mol.spin *= -1
    other.mo_occ = nh2.mo_occ[::-1].copy()
    other.mo_coeff = nh2.mo_coeff[::-1].copy()
    other.mo_energy = nh2.mo_energy[::-1].copy()
    for spin, k in enumerate((2, 3)):
        other.mo_energy[spin, [0, k]] = other.mo_energy[spin, [k, 0]]
        other.mo_coeff[spin][:, [0, k]] = other.mo_coeff[spin][:, [k, 0]]
    other.mo_coeff[:, :, 1::2] *= -1
    a, b = CVSIP(nh2, ncvs=1), CVSIP(other, core_orbitals=([2], [3]))
    a.kernel(nroots=4)
    b.kernel(nroots=4)
    assert all(x != y for x, y in zip(a.spin_channels, b.spin_channels))
    assert_allclose(b.E, a.E, atol=1.e-10, rtol=0.)
    assert_allclose(b.P, a.P, atol=1.e-10, rtol=0.)
    assert_allclose(b.make_rdm1(ao_repr=True)[::-1], a.make_rdm1(ao_repr=True),
                    atol=1.e-9, rtol=0.)
    check_observables(b)


def test_all_holes_limit_and_property_options(nh2):
    core = ([1, 2, 3, 4], [1, 2, 3])
    a = CVSIP(nh2, core_orbitals=core, frozen=1, approx_trans_moments=True)
    base = uadc_gpu.UADC(nh2, frozen=1, method_type='ip',
                         compute_properties=True, approx_trans_moments=True)
    a.kernel(nroots=3)
    base.kernel(nroots=3)
    assert_allclose(a.E, base.E, atol=1.e-11, rtol=0.)
    assert_allclose(a.P, base.P, atol=1.e-11, rtol=0.)
    data = spin_orbital(nh2, core, ([0], [0]), approximate=True)
    assert max(gpu_errors(data, a).values()) < 1.e-10
    with pytest.raises(ValueError, match='density'):
        a.make_rdm1()
    a.compute_properties = False
    e, _, p, x = a.kernel(nroots=3)
    assert_allclose(e, base.E, atol=1.e-11, rtol=0.)
    assert p is x is None
    with pytest.raises(ValueError, match='compute_properties'):
        a.spectrum([1.], .3)


def test_restarts_and_failures(nh2, monkeypatch):
    a = CVSIP(nh2, ncvs=1)
    e, u, p, _ = a.kernel(nroots=2)
    invalid = u.copy()
    invalid[:, 1] = invalid[:, 0]
    invalid[1, 1] += 1.  # independent only before projection
    with pytest.raises(ValueError, match='independent'):
        a.kernel(nroots=2, guess=invalid)
    assert a.U is a.P is a.spin_channels is None
    monkeypatch.setattr(uadc_gpu, '_DENSE_LIMIT', 0)
    a.max_cycle = 1
    with pytest.raises(RuntimeError, match='converge'):
        a.kernel(nroots=2)
    assert a.E is a.conv is a.X is None
    a.max_cycle = 60
    a.kernel(nroots=2, guess=u.T)
    assert_allclose(a.E, e, atol=1.e-10, rtol=0.)
    assert_allclose(a.P, p, atol=1.e-9, rtol=0.)


def test_spectrum_width_and_spin(nh2):
    a = CVSIP(nh2, ncvs=1)
    a.kernel(nroots=2)
    assert set(a.spin_channels) == {'alpha', 'beta'}
    gamma = .15
    grid = a.E[0]*HARTREE2EV + gamma*np.array([-1., 0., 1.])
    line = a.spectrum(grid, 2*gamma, spin=a.spin_channels[0])
    assert_allclose(line, a.P[0]/(np.pi*gamma)*np.array([.5, 1., .5]), atol=1.e-11)
    grid = np.linspace(395., 429., 4001)
    total = a.spectrum(grid, 2*gamma)
    assert_allclose(total, sum(a.spectrum(grid, 2*gamma, spin=s)
                               for s in ('alpha', 'beta')), atol=1.e-12)
    area = (np.diff(np.arctan((grid[[0, -1], None]-a.E*HARTREE2EV)/gamma), axis=0)
            @ a.P)[0] / np.pi
    assert_allclose((total[:-1]+total[1:]) @ np.diff(grid) * .5,
                    area, atol=1.e-9, rtol=0.)
    for x in ([], [np.nan], [1j], [[1.]], [False]):
        with pytest.raises(ValueError, match='grid'):
            a.spectrum(x, .1)
    for w in (0., -.2, True, .2j, np.inf, [.1]):
        with pytest.raises(ValueError, match='FWHM'):
            a.spectrum(grid, w)
    for spin in ('both', ['alpha'], np.array(['beta'])):
        with pytest.raises(ValueError, match='spin'):
            a.spectrum(grid, .1, spin=spin)


@pytest.mark.parametrize('atom,spin,prefix,energy,poles,r2', [
    (OH, 1, 1, [19.948868979, 20.000652705, 21.159645857],
     [.776739352, .778159191, .000000044], [17.53183687, 17.53446675, 56.81138915]),
    (N2, 0, 2, [15.122810315]*2, [.771314040]*2, [34.77893508]*2),
])
def test_upstream_aug_cc_pvdz(atom, spin, prefix, energy, poles, r2):
    """PySCF v2.13.0 test_ip_cvs_OH.py and test_ip_cvs_N2.py fixed controls."""
    mf = reference(atom, spin, 'aug-cc-pvdz')
    a = CVSIP(mf, ncvs=prefix)
    a.tol_residual = 1.e-9
    a.kernel(nroots=len(energy))
    assert_allclose(a.E, energy, atol=5.e-7, rtol=0.)
    assert_allclose(a.P, poles, atol=5.e-7, rtol=0.)
    radius = sum(np.einsum('pq,npq->n', mf.mol.intor('int1e_r2'), d)
                 for d in a.make_rdm1(ao_repr=True))
    assert_allclose(radius, r2, atol=5.e-7, rtol=0.)
    if spin == 0:
        assert set(a.spin_channels) == {'alpha', 'beta'}
        assert len(a.configuration_indices) == 2734
    check_observables(a)


def test_gpu4pyscf_triplet_without_cpu_cvs(monkeypatch):
    from gpu4pyscf import scf
    from pyscf import gto
    from pyscf.adc import uadc, uadc_ip_cvs

    mf = scf.UHF(gto.M(atom=CH2, spin=2, basis='sto-3g', verbose=0)).run(conv_tol=1.e-11)
    assert mf.converged and isinstance(mf.mo_coeff, cp.ndarray)
    data = spin_orbital(mf.to_cpu(), ([0], [0]))

    def forbidden(*args, **kwargs):
        raise AssertionError('host CVS fallback')

    monkeypatch.setattr(uadc.UADC, 'kernel', forbidden)
    monkeypatch.setattr(uadc_ip_cvs.UADCIPCVS, 'kernel', forbidden)
    a = CVSIP(mf, ncvs=1)
    a.kernel(nroots=5)
    assert isinstance(a.t2[0][0], cp.ndarray)
    assert max(gpu_errors(data, a).values()) < 1.e-9
    check_observables(a)
