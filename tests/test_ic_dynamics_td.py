"""Whole-manifold slopes, labels and gauge covariance at restricted TD crossings."""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto, scf
from pyscf.data import nist

from _esd_backend import spectral_backend_fixture  # noqa: F401
from benchmarks.ic_dynamics_td import check
from benchmarks.ic_subspace import rotate, solve
from electrolites import nonradiative as nr


@pytest.fixture(scope='module')
def td():
    return solve('h3-s')


@pytest.fixture(scope='module')
def hessian(td):
    return td._scf.Hessian().kernel()


def test_crossing_and_merged_slopes(td, hessian):
    with pytest.raises(ValueError, match='not isolated'):
        nr.ic_blocks(td, 1, 2)
    a = nr.ic_lvc_from_td(td, (2, 1), hessian=hessian)
    assert a['separation'] > 0. and a['roots'] == (2, 1)
    assert abs(a['hamiltonian'][0, 0]-a['hamiltonian'][1, 1]) < 1.e-8
    assert np.linalg.norm(a['slopes'][0, 1]) > 1.
    b = nr.ic_lvc_from_td(td, (4, 5, 1, 2), hessian=hessian, modes=[2, 0])
    c = nr.ic_blocks(td, (4, 5), (1, 2))
    assert_allclose(b['gradient_matrix'][2:, :2], c['transition_gradient'], atol=1.e-12)
    assert_allclose(b['gradient_matrix'][:2, :2], c['initial_gradient_matrix'], atol=1.e-12)
    assert_allclose(b['gradient_matrix'][2:, 2:], c['final_gradient_matrix'], atol=1.e-12)
    assert_allclose(b['hamiltonian'].diagonal(),
                    np.r_[c['initial_energies'], c['final_energies']], atol=1.e-9)
    assert_allclose(b['frequency'], a['all_frequencies'][[2, 0]])
    assert_allclose(b['slopes'][2:, 2:], a['slopes'][::-1, ::-1, [2, 0]], atol=1.e-10)
    assert b['curvature_source'] == 'supplied' and b['coupling_model'] == 'tda'


def test_full_manifold_rotations(td, hessian, spectral_backend):
    opts = dict(hessian=hessian, roots=[1, 2], modes=(0, 1), time_fs=[0., .3, 2., 8.],
                levels=8, spectral_backend=spectral_backend)
    u = np.array([[.8, .6], [.6, -.8]])
    other = rotate(td, [1, 2], u)
    rho = np.array([[.7, .1-.2j], [.1+.2j, .3]])
    a = nr.ic_dynamics_from_td(td, initial=rho, **opts)
    b = nr.ic_dynamics_from_td(other, initial=u.T @ rho @ u, **opts)
    assert a['packet_count'] == b['packet_count'] == 2
    assert_allclose(b['slopes'], np.einsum('ia,ijm,jb->abm', u, a['slopes'], u), atol=1.e-8)
    assert_allclose(b['electronic_density'], u.T @ a['electronic_density'] @ u, atol=1.e-10)
    for k in ('purity', 'momentum', 'coordinate', 'autocorrelation'):
        assert_allclose(b[k], a[k], atol=1.e-10)


def test_root_labels_and_run(td, spectral_backend):
    # Integer initial is a TD label, not a position within roots.
    d = nr.run(td._scf, 'ic_dynamics', nroots=6, solver='dense', initial=4,
               roots=(5, 4, 1, 2), levels=6, time_fs=[0., .25, 3.], modes=[0, 1],
               spectral_backend=spectral_backend)
    assert d['backend'] == 'cpu' and d['spectral_backend'] == spectral_backend
    assert d['process'] == 'ic_dynamics' and d['spin'] == 'singlet'
    assert d['response']['solver'] == 'dense' and d['curvature_source'] == 'ground'
    assert_allclose(d['population'][0], [0., 1., 0., 0.], atol=1.e-12)
    assert_allclose(d['initial_energy'], td.e[3]*nist.HARTREE2WAVENUMBER, atol=1.e-6)
    assert d['population'][2, 2:].sum() > 1.e-6
    assert d['response_residual'] < 1.e-7


@pytest.mark.parametrize('name', ['h3-s', 'h3-t'])
def test_transported_energy_differences(name):
    row = check(name, gpu=False, levels=4)
    assert row['coupling_model'] == ('tda' if name == 'h3-s' else 'td_metric')
    a, b, e = row['slope_errors']
    assert a/b == pytest.approx(4., rel=.01)
    assert e < 2.e-5


def test_guarded_boundary_and_modes(td, hessian):
    for roots, message in (([1], 'not isolated'), ([2, 1, 2], 'distinct'),
                           ([6], 'higher root'), ([9], 'one-based')):
        with pytest.raises(ValueError, match=message):
            nr.ic_lvc_from_td(td, roots, hessian=hessian)
    with pytest.raises(ValueError, match='not isolated'):
        nr.ic_lvc_from_td(td, (1, 2), min_gap=300000.)
    for modes in ((), [0, 0], [1.], [True], [-1], [3], [0, 2]):
        with pytest.raises(ValueError, match='modes'):
            nr.ic_lvc_from_td(td, (1, 2), modes=modes, hessian=hessian, cutoff=3000.)
    a = nr.ic_lvc_from_td(td, 3, hessian=hessian, cutoff=3000.)
    assert a['mode_index'].tolist() == [2]
    with pytest.raises(ValueError, match='must belong'):
        nr.ic_dynamics_from_td(td, [4, 5], [0.], hessian=hessian, initial=1, levels=4)


def test_complete_response_space_has_no_external_boundary():
    mol = gto.M(atom='H 0 0 0; H 0 0 .74', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12)
    d = nr.run(mf, 'ic_dynamics', nroots=1, solver='dense', roots=[1],
               initial=1, time_fs=[0., 1.], levels=5)
    assert np.isposinf(d['separation'])
    assert_allclose(d['population'], 1., atol=1.e-12)
