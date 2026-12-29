"""Nuclear magnetic operators against independently integrated four-component fields."""
import json

import numpy as np
import pytest
import scipy.linalg as la
from pyscf import gto, lib, scf
from pyscf.data import nist
from pyscf.dft.LebedevGrid import MakeAngularGrid
from scipy.integrate import quad
from scipy.special import erf

from benchmarks import magnetic_pc as benchmark
from electrolites import efg_hfc as eh
from electrolites import magnetic_pc as pc
from electrolites.scalar_rel import ScalarHelper, scalar_relativistic

PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
C = 5.7   # amplify picture change and avoid subtracting rest energies in differences


def bent(finite=False):
    mol = gto.M(atom='He .12 0 -.1; H -.4 .8 .5; H 1 -.3 .4', charge=1,
                spin=1, unit='Bohr', verbose=0,
                basis={'He': [[0, [2.8, .35], [.62, .83]], [1, [.78, 1.]]],
                       'H': [[0, [1.9, .3], [.41, .8]]]})
    if finite:
        mol.set_nuc_mod(0, 3.17)
    return mol


def _powers(s):
    e, u = la.eigh(s)
    return (u * np.sqrt(e)) @ u.T, (u / np.sqrt(e)) @ u.T


def _direct(mol, zeta, direction, zora_charges=None):
    """Integrate (sigma.A)(sigma.p)/2 by radial and angular quadratures.

    Work about the nucleus so r**2 cancels the point-dipole singularity.
    This uses neither Coulomb derivative integrals nor FC/SD identities.
    """
    x, w = np.polynomial.legendre.leggauss(96)
    r = (1 + x) * 6
    w *= 6
    if zeta:
        t = np.sqrt(zeta) * r
        w *= erf(t) - 2 * t * np.exp(-t**2) / np.sqrt(np.pi)
    ang = MakeAngularGrid(302)
    xyz = mol.atom_coord(0) + (r[:, None, None] * ang[:, :3]).reshape(-1, 3)
    ao = mol.eval_gto('GTOval_sph_deriv1', xyz)
    weights = np.outer(w, 4 * np.pi * ang[:, 3])
    if zora_charges is not None:
        v = np.zeros(len(xyz))
        for z, center, exponent in zip(mol.atom_charges(), mol.atom_coords(), zora_charges):
            dr = np.linalg.norm(xyz-center, axis=1)
            v -= z * erf(np.sqrt(exponent)*dr) / dr
        weights /= 1 - v.reshape(weights.shape)/(2*C**2)
    cross = np.cross(direction, ang[:, :3])
    ls = np.zeros((2 * mol.nao,) * 2, dtype=complex)
    for u in range(3):
        a = ao[0] * (weights * cross[:, u]).reshape(-1, 1)
        for v in range(3):
            ls -= .5j * np.kron(PAULI[u] @ PAULI[v], a.T @ ao[1+v])
    return ls


def _four_component(mol, zeta, direction, c):
    """Original RKB basis (phi, sigma.p phi/(2c)), with Pauli spinors."""
    s, t, v, w = (np.kron(np.eye(2), mol.intor(name)) for name in
                  ('int1e_ovlp', 'int1e_kin', 'int1e_nuc', 'int1e_pnucp'))
    ls = _direct(mol, zeta, direction)
    zero = np.zeros_like(s)
    metric = la.block_diag(s, t / (2 * c**2))
    free = np.block([[zero, t], [t, -t]])
    potential = la.block_diag(v, w / (4 * c**2))
    magnetic = np.block([[zero, ls], [ls.conj().T, zero]])
    return metric, free, potential, magnetic


def _finite_field(helper, order, zeta, direction):
    """Build an independent finite-field Hamiltonian before recontraction.

    The polar factor fixes the positive subspace gauge even in degenerate
    spin spaces. DKH uses Hermitian second-order perturbation theory in
    generalized free-Dirac eigenvectors. X2C2 re-solves at each field.
    """
    xmol, contr = helper.get_xmol()
    metric, free, v, mag = _four_component(xmol, zeta, direction, helper.light_speed)
    n = len(free) // 2
    recontract = _powers(metric[:n, :n])[0] @ np.kron(np.eye(2), contr)

    def diagonalize(d):
        e, u = la.eigh(d, metric)
        q = la.polar(_powers(metric[:n, :n])[0] @ u[:n, n:])[0]
        return e, u, q.conj().T @ recontract

    e, u, back = diagonalize(free if helper.method != 'x2c' else free + v)
    pos, neg = u[:, n:], u[:, :n]

    def field(h):
        if helper.method == 'x2c':
            total = free + v + h * mag
            if order == 2:
                evals, _, r = diagonalize(total)
                return r.conj().T @ (evals[n:, None] * r)
            rot = pos @ back
            return rot.conj().T @ total @ rot
        # Explicit sum over negative-energy states, independent of the
        # A, B and odd-block formulas used for the operator.
        perturbation = v + h * mag
        heff = np.diag(e[n:]) + pos.conj().T @ perturbation @ pos
        if order == 2:
            for i in range(n):
                q = pos.conj().T @ perturbation @ neg[:, i]
                denom = 1 / (e[n:] - e[i])
                heff += .5 * np.outer(q, q.conj()) * (denom[:, None] + denom)
        return back.conj().T @ heff @ back

    return field


def _combine(spin, orbital, b):
    total = np.kron(np.eye(2), np.einsum('kij,k->ij', orbital, b))
    for sigma, m in zip(PAULI, np.einsum('akij,k->aij', spin, b)):
        total += .5 * np.kron(sigma, m)
    return total


@pytest.mark.parametrize('finite', [False, True])
@pytest.mark.parametrize('method,order', [('dkh1', 1), ('dkh2', 2), ('x2c', 1), ('x2c', 2)])
def test_pauli_finite_field(method, order, finite):
    helper = ScalarHelper(bent(finite), method, light_speed=C)
    spin, orbital = pc.magnetic_operators(helper, 0, picture_change=order)
    np.testing.assert_allclose(spin, spin.swapaxes(-1, -2), atol=5.e-12)
    np.testing.assert_allclose(orbital, orbital.conj().swapaxes(-1, -2), atol=5.e-12)
    assert np.max(abs(orbital.real)) < 1.e-13
    b = [.81, -.37, .62]
    field = _finite_field(helper, order, 3.17 if finite else 0., b)
    np.testing.assert_allclose(field(0), np.kron(np.eye(2), helper.get_hcore()), atol=2.e-10)
    predicted = _combine(spin, orbital, b)
    for h in (.002, .0005):
        fd = (field(-2*h) - 8*field(-h) + 8*field(h) - field(2*h)) / (12*h)
        np.testing.assert_allclose(predicted, fd, atol=2.e-9, rtol=1.e-9)


def test_nr_against_direct_all_axes_and_contact():
    mol = bent()
    helper = ScalarHelper(mol, 'nr')
    spin, orbital = pc.magnetic_operators(helper, 0)
    for b in np.eye(3):
        ls = _direct(mol, 0., b)
        np.testing.assert_allclose(_combine(spin, orbital, b), ls + ls.conj().T, atol=3.e-10)
    val = mol.eval_gto('GTOval_sph', mol.atom_coords()[:1])
    np.testing.assert_allclose(np.trace(spin), 8*np.pi*val.T@val, atol=2.e-12)
    mf = scf.UHF(mol).run()
    raw = eh.hfc(mf, atoms=[0], g_factors={0: 1.234})[0]
    d = mf.make_rdm1()
    for method in ('nr', 'dkh1', 'dkh2', 'x2c', 'zora'):
        decorated = scalar_relativistic(mf, method, grid=(70, 86))
        a = eh.hfc(decorated, atoms=[0], g_factors={'He': 1.234}, dm=d, picture_change=0)[0]
        for key in ('A', 'A_dip', 'A_iso', 'principal_dip', 'rho_spin'):
            np.testing.assert_allclose(a[key], raw[key], atol=1.e-11)


@pytest.mark.parametrize('method', ['dkh1', 'dkh2', 'x2c', 'zora'])
def test_nonrelativistic_limit(method):
    mol = bent()
    ref = pc.magnetic_operators(ScalarHelper(mol, 'nr'), 0)
    residual = []
    for c in (800, 1600):
        helper = ScalarHelper(mol, method, light_speed=c, potential=(
            'nuclear' if method == 'zora' else None), grid=(85, 110))
        got = pc.magnetic_operators(helper, 0)
        residual.append(np.array([la.norm(x-y)/la.norm(y) for x, y in zip(got, ref)]))
    np.testing.assert_allclose(residual[0] / residual[1], 4., rtol=1.e-3)
    assert residual[1].max() < 3.e-6


@pytest.mark.parametrize('charge_zeta', [0., 18.])
@pytest.mark.parametrize('magnetization', ['charge', 'point', 6.2])
def test_independent_gaussian_models_and_zora_radial(charge_zeta, magnetization):
    a, z = 2.3, 9
    mol = gto.M(atom='F 0 0 0', spin=1, charge=z-1, basis=[[0, [a, 1.]]], verbose=0)
    if charge_zeta:
        mol.set_nuc_mod(0, charge_zeta)
    eta = {'charge': charge_zeta, 'point': 0.}.get(magnetization, magnetization)

    def radial(r):
        phi = np.exp(-2 * a * r**2)
        v = -z/r * (erf(np.sqrt(charge_zeta) * r) if charge_zeta else 1.)
        x = r * np.sqrt(eta)
        magnet = erf(x) - 2/np.sqrt(np.pi) * x * np.exp(-x**2) if eta else 1.
        return r * phi * magnet / (1 - v / (2 * C**2))

    norm = (2*a/np.pi)**1.5
    expected = 32*np.pi*a/3 * norm * quad(radial, 0., np.inf, epsabs=1.e-13)[0]
    helper = ScalarHelper(mol, 'zora', potential='nuclear', grid=(160, 50), light_speed=C)
    spin, orbital = pc.magnetic_operators(helper, 0, magnetization=magnetization)
    np.testing.assert_allclose(spin[:, :, 0, 0], np.eye(3)*expected, atol=5.e-11, rtol=1.e-10)
    np.testing.assert_allclose(orbital, 0, atol=1.e-13)
    spin0, _ = pc.magnetic_operators(helper, 0, picture_change=0, magnetization=magnetization)
    rho = norm * (eta/(eta+2*a))**1.5 if eta else norm
    np.testing.assert_allclose(spin0[:, :, 0, 0], np.eye(3)*rho*8*np.pi/3, atol=1.e-12)


def test_hydrogenic_1s_basis_convergence():
    # Autschbach eqs. (16)-(17), n=1. Spin-free and full Dirac coincide for 1s.
    for z in (10, 20, 40):
        gamma = np.sqrt(1. - (z / lib.param.LIGHT_SPEED)**2)
        exact = (8/3) * z**3 / (gamma * (2*gamma - 1))
        errors = []
        for size in (21, 29, 37):
            mol = gto.M(atom=[[z, (0, 0, 0)]], charge=z-1, spin=1, verbose=0,
                        basis=[[0, [.02 * z**2 * 2.1**j, 1.]] for j in range(size)])
            helper = ScalarHelper(mol, 'x2c')
            c = la.eigh(helper.get_hcore(), mol.intor('int1e_ovlp'))[1][:, 0]
            spin = pc.magnetic_operators(helper, 0)[0]
            errors.append(abs(c @ spin[0, 0] @ c / exact - 1))
        assert errors[2] < 2.5e-5
        assert errors[2] < errors[1]/10 < errors[0]/100


@pytest.mark.parametrize('z,a', [(11, 12.), (31, 120.)])
def test_single_p_primitive(z, a):
    # One normalized p_z gives an analytic, anisotropic result. In the
    # scalar p shell p²=5a, W=6aV. The LS and SL blocks contribute equally.
    mol = gto.M(atom=[[z, (0, 0, 0)]], spin=1, charge=z-1, verbose=0,
                basis=[[1, [a, 1.]]])
    c = lib.param.LIGHT_SPEED
    v = -4*z*np.sqrt(2*a)/(3*np.sqrt(np.pi))
    diff = v/5
    e = c * np.sqrt(c**2 + 5*a)
    scale = {'nr': 1., 'dkh1': c**2/e,
             'dkh2': c**2/e * (1 + diff*c**2/(2*e**2)),
             'x2c': c**2 / np.sqrt((c**2-diff/2)**2 + 5*a*c**2)}
    nr = np.diag([-.5, -.5, 1.]) * 16*(2*a)**1.5/(15*np.sqrt(np.pi))
    for method, ratio in scale.items():
        helper = ScalarHelper(mol, method)
        spin, _ = pc.magnetic_operators(helper, 0)
        np.testing.assert_allclose(spin[:, :, 2, 2], nr*ratio, atol=1.e-10, rtol=1.e-12)
        atomic = ScalarHelper(mol, method, one_centre=True)
        np.testing.assert_allclose(pc.magnetic_operators(atomic, 0)[0], spin, atol=1.e-11)


def test_mhz_projections_spin_and_isotope():
    mol = bent(True)
    mf = scalar_relativistic(scf.ROHF(mol), 'x2c', light_speed=C).run()
    assert mf.converged
    da, db = mf.make_rdm1()
    rec = eh.hfc(mf, atoms=[0], g_factors={0: 2.})[0]
    rev = eh.hfc(mf, atoms=[0], g_factors={'He': -1.})[0]
    np.testing.assert_allclose(rec['A'], -2*rev['A'], atol=1.e-11)
    spin, _ = pc.magnetic_operators(mf.with_x2c, 0)
    factor = (nist.ALPHA**2 * nist.G_ELECTRON / 2 * (nist.E_MASS / nist.PROTON_MASS)
              * nist.HARTREE2J / nist.PLANCK * 1.e-6)
    expected = np.einsum('abij,ji->ab', spin, da-db) * factor
    np.testing.assert_allclose(rec['A'], expected, atol=5.e-12)
    np.testing.assert_allclose(rec['A_dip'] + rec['A_iso']*np.eye(3) + rec['A_antisym'],
                               expected, atol=5.e-12)
    assert la.norm(rec['A_antisym']) > 1.e-6
    assert abs(np.trace(rec['A_dip'])) < 1.e-10
    assert abs(np.trace(rec['A_antisym'])) < 1.e-13
    bare = eh.hfc(mf, atoms=[0], picture_change=0, g_factors={0: 2.})[0]
    assert abs(rec['A_iso'] - bare['A_iso']) > 1.e-4
    assert rec['rho_spin'] == pytest.approx(bare['rho_spin'])
    assert rec['magnetization_zeta'] == pytest.approx(3.17)
    assert rec['picture_change'] == 2


def test_quartet_normalization():
    # Three alpha electrons, one s and two p, in normalized orthogonal AOs.
    a = 1.35
    mol = gto.M(atom='Li 0 0 0', spin=3, verbose=0, basis=[[0, [a, 1.]], [1, [.6, 1.]]])
    dm = np.array([np.diag([1., 1., 1., 0.]), np.zeros((4, 4))])
    mf = scalar_relativistic(scf.UHF(mol), 'dkh2')
    rec = eh.hfc(mf, dm=dm, g_factors={0: 1.}, picture_change=0)[0]
    rho = (2*a/np.pi)**1.5
    pn = (nist.ALPHA**2 * nist.G_ELECTRON / 2 * nist.E_MASS / (2*nist.PROTON_MASS)
          * nist.HARTREE2J / nist.PLANCK * 1.e-6)
    assert rec['rho_spin'] == pytest.approx(rho)
    assert rec['A_iso'] == pytest.approx(pn * 8*np.pi/3 * rho / 3)


def test_scope_and_invalid_options():
    mol = bent()
    atomic = ScalarHelper(mol, 'dkh2', one_centre=True)
    with pytest.raises(NotImplementedError, match='one-centre'):
        pc.magnetic_operators(atomic, 0)
    assert pc.magnetic_operators(atomic, 0, picture_change=0)[0].shape[-1] == mol.nao
    helper = ScalarHelper(mol, 'dkh1')
    for level in (-1, .5, 2, True):
        with pytest.raises(ValueError, match='picture_change'):
            pc.magnetic_operators(helper, 0, picture_change=level)
    for model in (-1., 0., 'gaussian', np.nan, True):
        with pytest.raises(ValueError, match='magnetization'):
            pc.magnetic_operators(helper, 0, magnetization=model)
    with pytest.raises(ValueError, match='real nucleus'):
        pc.magnetic_operators(helper, -1)
    with pytest.raises(NotImplementedError, match='scalar_rel'):
        eh.hfc(scf.UHF(mol).x2c())
    with pytest.raises(ValueError, match='open-shell'):
        eh.hfc(scalar_relativistic(scf.RHF(gto.M(atom='He 0 0 0', verbose=0))))


def test_zora_weak_operator_three_centres():
    # Direct single-origin Lebedev × Gauss integration of both Pauli terms.
    # Production integrates only K-1 on the multicentre SCF partition.
    zetas = [3.17, 1.9, 2.3]
    mol = bent()
    for k, exponent in enumerate(zetas):
        mol.set_nuc_mod(k, exponent)
    b = [.31, -.73, .57]
    ls = _direct(mol, zetas[0], b, zora_charges=zetas)
    errors = []
    for grid in [(65, 86), (120, 302), (180, 590)]:
        helper = ScalarHelper(mol, 'zora', light_speed=C, potential='nuclear', grid=grid)
        spin, orbital = pc.magnetic_operators(helper, 0)
        errors.append(abs(_combine(spin, orbital, b) - ls - ls.conj().T).max())
    assert errors[2] < 5.e-8, errors
    assert errors[2] < errors[0]/20, errors


@pytest.mark.parametrize('method', ['dkh1', 'dkh2', 'x2c'])
def test_rotation_translation_and_independent_magnetization(method):
    from scipy.spatial.transform import Rotation
    rot = Rotation.from_rotvec([1.33, -.37, .53]).as_matrix()
    mol = bent(True)
    moved = mol.set_geom_(mol.atom_coords()@rot.T + [3., 2., 1.], unit='Bohr', inplace=False)
    p = np.eye(mol.nao)
    p[1:4, 1:4] = rot  # He 2p functions
    original = ScalarHelper(mol, method, light_speed=C)
    transformed = ScalarHelper(moved, method, light_speed=C)
    for model in ('point', 1.9):
        spin, noc = pc.magnetic_operators(original, 0, magnetization=model)
        s1, n1 = pc.magnetic_operators(transformed, 0, magnetization=model)
        s0 = np.einsum('ia,jb,abkl->ijkl', rot, rot, p@spin@p.T)
        n0 = np.einsum('ia,akl->ikl', rot, p@noc@p.T)
        np.testing.assert_allclose(s0, s1, atol=2.e-11)
        np.testing.assert_allclose(n0, n1, atol=2.e-11)


def test_orca_radial_controls():
    refs = json.loads(benchmark.DATA.read_text())['pctrl']
    for name, ref in refs.items():
        label, case = name.split('_')
        measured, analytic = benchmark.atomic_values(label, case)
        np.testing.assert_allclose(measured, analytic[:3], atol=1.e-8, rtol=1.e-12)
        np.testing.assert_allclose(measured[:2], ref[:2], atol=1.e-8, rtol=1.e-12)
        if label.endswith('2') and case.startswith('dkh'):
            # Keep the independently integrated operator. Only the diagnostic
            # with the traceless LS integral transposed follows ORCA here.
            assert abs(measured[2] - ref[2]) > .005
            assert abs(analytic[3] - ref[2]) < 1.e-8
        else:
            assert abs(measured[2] - ref[2]) < 1.e-8


@pytest.mark.parametrize('label,case', [('na', 'zora1'), ('nh2', 'x2c1'),
                                        ('nh2', 'x2c2_gauss'), ('ph2', 'dkh22')])
def test_orca_uhf(label, case):
    ref = json.loads(benchmark.DATA.read_text())['examples'][label + '_' + case]
    diff = benchmark.molecular_values(label, case) - ref
    assert abs(diff[0]) < 2.e-8
    iso = diff[[1, 4, 6]].mean()
    assert abs(iso) < 3.e-6
    diff[[1, 4, 6]] -= iso
    if case == 'dkh22':
        assert .0035 < abs(diff[1:]).max() < .0038
    else:
        assert abs(diff[1:]).max() < 1.e-6
