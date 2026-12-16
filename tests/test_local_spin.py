"""Clark–Davidson projectors checked by spin-resolved FCI and ORCA 7."""
import numpy as np
import pytest
from pyscf import fci, gto, mcscf, scf
from scipy.linalg import sqrtm

from benchmarks.population_analysis import CASES, errors, reference
from electrolites.local_spin import from_cas, from_rdms, local_spin


@pytest.fixture(scope='module')
def radical():
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='def2-svp', spin=1, verbose=0)
    return scf.UHF(mol).run(conv_tol=1e-11)


@pytest.mark.parametrize('method', ['lowdin', 'lowdin_star'])
def test_spin_sums_and_order(radical, method):
    x = local_spin(radical, projector=method)
    assert abs(x['total_s2'] - radical.spin_square()[0]) < 1e-10
    assert abs(x['sz'].sum()-.5) < 1e-10
    assert abs(x['population'].sum()-9) < 1e-10
    assert x['backend'] == 'cpu'
    np.testing.assert_allclose(x['effective_spin']*(1 + x['effective_spin']), x['s2'], atol=1e-12)
    y = local_spin(radical, [[1], [0]], projector=method)
    np.testing.assert_allclose(y['correlation'], x['correlation'][::-1, ::-1], atol=1e-12)
    z = local_spin(radical, [[0, 1]], projector=method)
    assert abs(z['s2'][0]-x['total_s2']) < 1e-11


def test_restricted_open_shell():
    mol = gto.M(atom='O 0 0 0; H 0 0 .97', basis='sto-3g', spin=1, verbose=0)
    mf = scf.ROHF(mol).run()
    assert abs(local_spin(mf)['total_s2']-.75) < 1e-10
    with pytest.raises(ValueError, match='alpha and beta'):
        local_spin(mf, dm=mf.make_rdm1().sum(axis=0))


@pytest.mark.parametrize('name', ['h2', 'lih'])
def test_casscf_orca(name):
    mf, groups = reference(name)
    mc = mcscf.CASSCF(mf, 2, 2).run(conv_tol=1e-11)
    assert mc.converged
    assert abs(mc.e_tot-CASES[name]['energy']) < 1e-8
    x = from_cas(mc, groups)
    assert max(errors(x, CASES[name]['local_spin']).values()) < 5.1e-5
    assert abs(x['population'].sum()-2) < 1e-10
    assert abs(x['total_s2']) < 1e-10
    y = from_cas(mc, groups, include_core=True)
    assert abs(y['population'].sum()-mf.mol.nelectron) < 1e-10
    assert abs(y['total_s2']) < 1e-10
    if name == 'lih':
        assert abs(y['s2'][0] - x['s2'][0]) > 1e-3
    with pytest.raises(ValueError, match='root'):
        from_cas(mc, state=1)


def test_state_specific_roots():
    mol = gto.M(atom='H 0 0 0; H 0 0 1.7', basis='sto3g', verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASSCF(mf, 2, 2).state_average_([.5, .5]).run()
    for i, expected in enumerate([0., 2.]):
        assert abs(from_cas(mc, state=i)['total_s2']-expected) < 1e-10


def test_open_shell_orca():
    mf, groups = reference('cucl2')
    x = local_spin(mf, groups)
    assert max(errors(x, CASES['cucl2']['local_spin']).values()) < 5.1e-5
    assert abs(x['total_s2'] - mf.spin_square()[0]) < 1e-10


def test_spin_resolved_fci_with_and_without_core():
    # Compare every pair and diagonal on a nonsymmetric correlated state.
    # An independent spin-resolved contraction uses PySCF's local_spin
    # on sites A, B and their union. A doubly occupied spectator is added
    # explicitly in the full CI vector to test the closed-core terms.
    mol = gto.M(atom='H 0 0 0; H .2 .1 .9; H 0 0 2.4; H .5 0 3.2; H .2 .3 4.1',
                spin=1, basis='sto3g', verbose=0)
    rng = np.random.default_rng(36)
    q = np.linalg.qr(rng.normal(size=(5, 5)))[0]
    c = np.linalg.solve(sqrtm(mol.intor_symmetric('int1e_ovlp')), q)
    ci = rng.normal(size=(6, 4))
    ci /= np.linalg.norm(ci)
    d, g = fci.direct_spin1.make_rdm12(ci, 4, (2, 1))
    a, b = fci.direct_spin1.make_rdm1s(ci, 4, (2, 1))
    full = np.zeros((10, 10))
    occupied = [np.where(fci.cistring.make_strings(range(5), n) & 1)[0] for n in (3, 2)]
    full[np.ix_(*occupied)] = ci
    groups = [[0, 2], [1], [3, 4]]
    for include, vec, mo, ne in [(False, ci, q[:, 1:], (2, 1)), (True, full, q, (3, 2))]:
        x = from_rdms(mol, c, d, g, groups, ncore=1, spin_dm1=a-b,
                      projector='lowdin', include_core=include)
        assert abs(x['sz'].sum()-.5) < 1e-12
        assert abs(x['total_s2']-fci.spin_op.spin_square0(vec, mo.shape[1], ne)[0]) < 1e-11

        def site(indices):
            overlap = np.eye(len(mo))
            return fci.spin_op.local_spin(vec, mo.shape[1], ne, mo, overlap, indices)[0]

        for i, left in enumerate(groups):
            assert abs(x['s2'][i]-site(left)) < 1e-11
            for j, right in enumerate(groups[:i]):
                pair = .5 * (site(left+right)-site(left)-site(right))
                assert abs(x['correlation'][i, j]-pair) < 1e-11


@pytest.mark.parametrize('fragments', [[[0]], [[0], [0, 1]], [[-1], [0]], [[0, 1], []]])
def test_partition_errors(radical, fragments):
    with pytest.raises(ValueError):
        local_spin(radical, fragments)


def test_density_and_projector_errors(radical):
    with pytest.raises(ValueError, match='idempotent'):
        local_spin(radical, dm=.5*radical.make_rdm1())
    with pytest.raises(ValueError, match='projector'):
        local_spin(radical, projector='unknown')
    with pytest.raises(ValueError, match='contraction'):
        from_rdms(radical.mol, radical.mo_coeff[0], np.eye(9), np.zeros((9,)*4))


def test_wrong_electron_count_and_unconverged_cas(radical):
    with pytest.raises(ValueError, match='electron count'):
        local_spin(radical, dm=np.zeros_like(radical.make_rdm1()))
    mf, _ = reference('h2')
    mc = mcscf.CASCI(mf, 2, 2).run()
    mc.converged = False
    with pytest.raises(ValueError, match='converge'):
        from_cas(mc)
