"""Native valence CNDO/INDO/ZINDO checks, including ORCA 7.0.0 discrepancies."""
import json
from math import factorial

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import gto
from scipy.integrate import quad
from scipy.spatial.transform import Rotation
from scipy.special import gammainc, gammaincc

from benchmarks import ndo as archive
from electrolites._ndo_integrals import gamma, one_center, resonance, slater_gamma
from electrolites._ndo_parameters import EV, METHODS, parameters
from electrolites.ndo import NDO
from test_ndo_post import dense

DATA = json.loads(archive.ARCHIVE.read_text())


def make(key, backend='cpu'):
    return archive.reference(DATA['pre/'+key]['deck'], backend)


def input_dm(case):
    row = DATA['pre/'+case]
    return archive.determinant(row)


def _quadrature(a, b, r):
    """Direct radial and polar integration of a normalized spherical STO."""
    n, za, _ = a
    m, zb, _ = b
    alpha, beta = 2*za, 2*zb
    factor = alpha**(2*n+1)/factorial(2*n)

    def radial(x):
        def potential(y):
            return (gammainc(2*m+1, beta*y)/y + beta/(2*m)*gammaincc(2*m, beta*y))*y
        z = quad(potential, abs(x-r), x+r, epsabs=1.e-13, epsrel=1.e-13)[0]
        return z*np.exp(-alpha*x)*factor*x**(2*n-1)/(2*r)
    return sum(quad(radial, lo, hi, epsabs=1.e-12)[0] for lo, hi in ((0., r), (r, np.inf)))


@pytest.mark.parametrize('a,b,r', [('H', 'H', .62), ('C', 'O', 2.1), ('Si', 'Br', 5.3),
                                    ('Zn', 'H', 3.2), ('Na', 'C', 6.)])
def test_slater_coulomb_integral(a, b, r):
    sa, sb = [parameters(z, 'INDO/2').shells[-1] for z in (a, b)]
    value, d = slater_gamma(sa, sb, r)
    step = .0003
    avg = [_quadrature(sa, sb, r+i*step) for i in (-2, -1, 0, 1, 2)]
    assert_allclose(value, avg[2], atol=2.e-12, rtol=0.)
    assert_allclose(d, np.dot(avg, [1, -8, 0, 8, -1])/(12*step), atol=3.e-11, rtol=0.)


@pytest.mark.parametrize('pair', [('Cu', 'Sc'), ('Cu', 'C'), ('Br', 'Zn'), ('H', 'Cl'), ('C', 'O')])
@pytest.mark.parametrize('method', ['ZINDO/S', 'INDO/2'])
def test_rotating_integrals(pair, method):
    a, b = [parameters(z, method) for z in pair]
    scale = (1.267, .585)
    for v in [np.array([.2, -1.9, 1.55]), np.array([0., 0., 2.])]:
        r = np.linalg.norm(v)
        hab, dh = resonance(a, b, v, scale)
        hba, dh2 = resonance(b, a, -v, scale)
        assert_allclose(hab, hba.T, atol=3.e-14)
        assert_allclose(dh, -dh2.transpose(0, 2, 1), atol=3.e-14)
        for axis, vec in enumerate(np.eye(3)):
            step = .0002
            vals = [resonance(a, b, v+step*t*vec, scale, derivative=False)[0] for t in (-2, -1, 1, 2)]
            fd = np.einsum('i,ijk->jk', [1, -8, 8, -1], vals)/(12*step)
            assert_allclose(dh[axis], fd, atol=3.e-11, rtol=0.)
        g, grad = gamma(a, b, r)
        reverse, dr = gamma(b, a, r)
        assert_allclose(g, reverse.T, atol=3.e-14)
        assert_allclose(grad, dr.T, atol=3.e-14)
        vals = [gamma(a, b, r+step*t)[0] for t in (-2, -1, 1, 2)]
        fd = np.einsum('i,ijk->jk', [1, -8, 8, -1], vals)/(12*step)
        assert_allclose(grad, fd, atol=6.e-11, rtol=0.)


def test_slater_condon_angular_factors():
    oxygen = parameters('O', 'INDO/S')
    g, eri = one_center(oxygen)
    g1, f2 = oxygen.multipoles
    assert_allclose(g, 13./EV)
    assert_allclose(eri[0, 2, 0, 2], g1/3)
    assert_allclose(eri[3, 3, 3, 3], 4*f2/25)
    assert_allclose(eri[3, 3, 1, 1], -2*f2/25)
    assert_allclose(eri[2, 1, 1, 2], 3*f2/25)
    assert one_center(parameters('O', 'CNDO/S'))[1] is None
    d = parameters('Fe', 'ZINDO/1')
    g, eri = one_center(d)
    assert_allclose(eri[0, 4, 0, 4], d.multipoles[2]/5)
    assert_allclose(eri, eri.transpose(2, 3, 0, 1), atol=2.e-16)
    assert_allclose(eri, eri.swapaxes(0, 1), atol=2.e-16)


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('key', ['water', 'nh2'])
def test_real_reference_and_full_jk(method, key):
    case = method.replace('/', '_')+'_'+key
    mf = make(case).run()
    assert mf.converged
    assert mf.e_tot == pytest.approx(DATA['pre/'+case]['energy'], abs=3.e-6)
    assert_allclose(mf.charges().sum(), mf.mol.charge, atol=2.e-12)
    assert_allclose(mf.energy_tot(), mf.e_tot)
    d = mf.make_rdm1()
    eri = dense(mf)
    j = np.einsum('pqrs,rs->pq', eri, d.sum(0) if mf.unrestricted else d)
    k = np.einsum('prqs,...rs->...pq', eri, d)
    assert_allclose(mf.get_veff(d), j-k/mf._fac, atol=3.e-14)
    assert_allclose(mf.get_ovlp(), np.eye(mf.nao))
    assert_allclose(mf.gradient().sum(axis=0), 0., atol=1.e-14)
    assert_allclose(mf.kernel(dm0=d), mf.e_tot, atol=3.e-12)


@pytest.mark.parametrize('case', ['CNDO_1_nh2', 'ZINDO_S_water', 'INDO_2_cucl',
                                  'ZINDO_S_scf3', 'INDO_2_tih4', 'ZINDO_1_cuh'])
def test_rotations_and_energy_derivatives(case):
    mf = make(case).run()
    geom = mf.mol.atom_coords()
    grad = mf.gradient()
    d = mf.make_rdm1()
    rot = Rotation.from_rotvec([-.17, .9, .2]).as_matrix()
    moved = mf.mol.set_geom_(geom @ rot+[.7, -.25, 1.3], unit='Bohr', inplace=False)
    other = NDO(moved, mf.method).run()
    assert_allclose(mf.e_tot, other.e_tot, atol=2.e-11, rtol=0.)
    assert_allclose(grad @ rot, other.gradient(), atol=4.e-9, rtol=0.)
    assert_allclose(mf.cis(3).energies, other.cis(3).energies, atol=3.e-9)
    step = .001
    direction = np.random.default_rng(2).normal(size=geom.shape)
    direction /= np.linalg.norm(direction)
    values = []
    for sign in (-2, -1, 1, 2):
        mol = mf.mol.set_geom_(geom+sign*step*direction, unit='Bohr', inplace=False)
        scf = NDO(mol, mf.method)
        values.append([scf.energy_tot(d), scf.kernel(d)])
    fd = np.dot([1, -8, 8, -1], values)/(12*step)
    assert_allclose(fd, np.sum(grad*direction), atol=3.e-9, rtol=0.)


@pytest.mark.parametrize('case', sorted(archive.TRACK))
def test_stationary_point_with_printed_initial_orbitals(case):
    mf = make(case)
    density = input_dm(case)
    e = DATA['pre/'+case]['energy']
    assert_allclose(mf.energy_tot(density), e, rtol=0., atol=6.e-6)
    assert_allclose(mf.kernel(density, mom=True), e, rtol=0., atol=6.e-6)
    assert mf.scf_summary['mom']
    if case == 'CNDO_2_zno':
        assert mf.stability().curvature < -.25


def test_occupations_held_by_overlap():
    h2 = NDO(make('INDO_2_h2').mol, 'INDO/2', parameters={'H': {'betas': 21.}}).run()
    ground = h2.e_tot
    virt = h2.mo_coeff[:, 1:]
    excited = 2*virt @ virt.T
    assert h2.kernel(excited, mom=True) > ground+.1
    assert_allclose(h2.make_rdm1(), excited, atol=1.e-11)
    assert h2.scf_summary['gaps'][0] < 0
    with pytest.raises(ValueError, match='positive'):
        h2.mp2()
    assert not h2.stability().stable
    h2.reset()
    h2.level_shift = .01
    assert_allclose(h2.kernel(), ground, atol=2.e-11)


def test_zero_commutator_does_not_validate_inverted_shells():
    iron = make('ZINDO_1_fe').run()
    assert min(iron.scf_summary['gaps']) > .6
    assert abs(iron.e_tot-DATA['pre/ZINDO_1_fe']['energy']) < 2.e-6
    zinc = make('INDO_2_zn')
    zinc.max_cycle = 7
    with pytest.raises(RuntimeError, match='unconverged'):
        zinc.kernel()
    assert not zinc.converged
    zinc.kernel(input_dm('INDO_2_zn'), mom=True)
    assert zinc.scf_summary['gaps'][0] < -.27
    assert not zinc.stability().stable


def test_total_charge_and_spin_reset():
    mol = gto.M(atom='H 0 0 0; H 0 0 1.4', basis='sto-3g', unit='Bohr', verbose=0)
    mf = NDO(mol).run()
    mol.spin, mol.charge = 1, 1
    for operation in (mf.kernel, mf.charges, mf.gradient, mf.get_hcore, mf.cis):
        with pytest.raises(ValueError, match='reset'):
            operation()
    mf.reset().run()
    assert mf.unrestricted and mf.nelec == (1, 0)
    assert_allclose(mf.charges(), [.5, .5])
    assert_allclose(mf.spin_square(), [.75, 2.])
    mol.set_geom_(np.array([[0., 0., 0.], [0., 0., 1.6]]), unit='Bohr')
    with pytest.raises(ValueError, match='reset'):
        mf.gradient()


def test_parameters_and_guards():
    h2 = make('INDO_S_h2')
    mol = h2.mol
    mf = NDO(mol, 'zindo_s', parameters={'H': {'BetaS': 17., 'GSS': 8.}}, fgamma=.76)
    assert_allclose(mf._atoms[0].beta, [17/EV])
    assert abs(mf.kernel()-h2.kernel()) > .05
    for kw in ({'method': 'bad'}, {'parameters': {'He': {}}}, {'pp_sigma': np.nan},
               {'parameters': {'H': {'gss': 6.}}}, {'parameters': {'H': {'us': np.inf}}},
               {'method': 'CNDO/S', 'parameters': {'H': {'gss': -1}}},
               {'method': 'CNDO/S', 'fgamma': -1},
               {'parameters': {'H': {'up': 0.}}}, {'fgamma': 1.}, {'unrestricted': 1}):
        with pytest.raises(ValueError):
            NDO(mol, **kw)
    with pytest.raises(ValueError, match='requires UHF'):
        NDO(make('INDO_1_nh2').mol, unrestricted=False)
    with pytest.raises(ValueError, match='no NDO parameters'):
        NDO(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0))
    with pytest.raises(ValueError, match='coincident'):
        NDO(mol.set_geom_(np.zeros((2, 3)), unit='Bohr', inplace=False)).kernel()
    with pytest.raises(ValueError, match='determinant'):
        h2.kernel(mom=True)
    with pytest.raises(ValueError, match='determinant'):
        h2.kernel(np.eye(2), mom=True)
    h2.damp = 1.
    with pytest.raises(ValueError, match='controls'):
        h2.kernel()
    h2.reset()
    h2.max_memory = 0.
    with pytest.raises(MemoryError):
        h2.get_hcore()
