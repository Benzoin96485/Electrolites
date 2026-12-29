"""Analytic VCD, determinant differences, spatial transformations and ORCA 7 controls."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.constants import physical_constants
from scipy.linalg import eigh
from scipy.spatial.transform import Rotation

from benchmarks.vibrations import VCD_DATA, inputs, scf_driver
from electrolites import vibrations as vib

CASES = json.loads(VCD_DATA.read_text())['cases']


def _tiny(name):
    mol, h, mass = inputs(CASES[name])
    mol.basis = 'sto-3g'
    mol.build()
    return mol, h, mass


def _complex_hf(mol, occ, field):
    """Direct tiny-basis HF with explicit complex four-index integrals.

    Terms through first order in the field suffice for the derivative at
    zero. No coupled equations or nuclear gradients enter this calculation.
    """
    def term(name):
        return 1j*np.einsum('x,x...->...', field, mol.intor(name, comp=3))

    h = scf.hf.get_hcore(mol) - .5*term('int1e_giao_irjxp')
    h -= term('int1e_ignuc') + term('int1e_igkin')
    s = mol.intor('int1e_ovlp') - term('int1e_igovlp')
    g = -term('int2e_ig1')
    eri = mol.intor('int2e') + g + g.transpose(2, 3, 0, 1)
    dm = np.array([a @ a.T for a in occ], dtype=complex)
    for _ in range(200):
        j = np.einsum('pqrs,sr->pq', eri, dm.sum(axis=0))
        k = np.einsum('pqrs,tqr->tps', eri, dm)
        c = [eigh(h+j-ex, s)[1][:, :a.shape[1]] for ex, a in zip(k, occ)]
        d = np.array([a @ a.conj().T for a in c])
        if abs(d-dm).max() < 2e-13:
            return c
        dm = .25*dm + .75*d
    raise AssertionError('complex HF did not converge')


def _determinant(mol, left, origin, right, field):
    mat = gto.intor_cross('int1e_ovlp', mol, origin)
    r = gto.intor_cross('int1e_r', mol, origin, comp=3)
    centers = np.array([origin.atom_coord(a[0]) for a in origin.ao_labels(fmt=False)])
    mat = mat - .5j*np.einsum('yj,yij->ij', np.cross(field, centers).T, r)
    return np.prod([np.linalg.det(a.T @ mat @ b) for a, b in zip(left, right)])


@pytest.mark.parametrize('name', ['per-rhf', 'hydion-uhf'])
def test_mixed_determinant_derivative(name):
    mol, _, _ = _tiny(name)
    mf = (scf.UHF if mol.spin else scf.RHF)(mol).run(conv_tol=1e-12, conv_tol_grad=1e-8)
    t = vib.vcd_tensors(mf)
    if mol.spin:
        guess = [c[:, w > 0] for c, w in zip(mf.mo_coeff, mf.mo_occ)]
    else:
        guess = [mf.mo_coeff[:, mf.mo_occ > 0]]*2
    direction = np.random.default_rng(41).normal(size=(mol.natm, 3))*.4
    step = .00004
    u = np.array([.13, -.62, .42])
    zero = np.zeros(3)
    o = _complex_hf(mol, guess, zero)
    b = _complex_hf(mol, guess, step*u)
    ref = _determinant(mol, o, mol, b, step*u)
    s, mu = [], []
    for sign in (1, -1):
        m = mol.set_geom_(mol.atom_coords()+sign*step*direction, unit='Bohr', inplace=False)
        left = _complex_hf(m, guess, zero)
        # Divide out the two single-perturbation overlaps to cancel
        # arbitrary determinant phases. Field reversal conjugates s.
        s.append(_determinant(m, left, mol, b, step*u) / ref
                 / _determinant(m, left, mol, o, zero))
        dm = sum(a @ a.T for a in left).real
        mu.append(scf.hf.dip_moment(m, dm, unit='AU', verbose=0))
    el = np.imag(s[0]-s[1])/(2*step**2)
    nuc = .25*mol.atom_charges() @ np.cross(mol.atom_coords(), direction) @ u
    a = np.einsum('axy,ax,y', t['aat'], direction, u)
    p = np.einsum('axy,ax->y', t['apt'], direction)
    assert abs(a-el-nuc) < 2e-7
    np.testing.assert_allclose(p, (mu[0]-mu[1])/(2*step), atol=2e-7, rtol=0)


@pytest.mark.parametrize('name', ['per-rhf', 'hydion-uhf', 'per-pbe0', 'rad-pbe'])
def test_direct_and_adjoint(name):
    mol, h, mass = _tiny(name)
    mf = scf_driver(CASES[name], mol, level=0)
    before = mf.make_rdm1().copy()
    with mol.with_common_orig([.6, -.31, 1.9]):
        env = mol._env.copy()
        direct = vib.vcd(mf, mass=mass)
        np.testing.assert_array_equal(mol._env, env)
    adjoint = vib.vcd(mf, h, mass=mass)
    for r in [direct, adjoint]:
        assert r['backend'] == 'cpu'
        assert max(r['magnetic_residual'], r['response_residual']) < 1e-8
    for k in ('apt', 'aat'):
        np.testing.assert_allclose(direct[k], adjoint[k], atol=5e-8, rtol=0)
    if not hasattr(mf, 'xc'):
        np.testing.assert_allclose(direct['apt'].sum(axis=0), mol.charge*np.eye(3), atol=1e-9)
    np.testing.assert_array_equal(mf.make_rdm1(), before)


@pytest.mark.parametrize('name', ['per-rhf', 'mirror-rhf', 'hydion-uhf', 'rad-uhf', 'h2o-rhf'])
def test_orca_vcd(name):
    row = CASES[name]
    mol, h, mass = inputs(row)
    result = vib.vcd(scf_driver(row, mol), h, mass=mass)
    np.testing.assert_array_equal(result['mode_index']+6, row['indices'])
    np.testing.assert_allclose(result['all_frequencies'], row['frequency'][6:], atol=3e-4, rtol=0)
    np.testing.assert_allclose(result['apt'].reshape(-1, 3), row['apt'], atol=5e-7, rtol=0)
    np.testing.assert_allclose(result['ir_intensity'], row['ir_intensity'], atol=5e-4, rtol=0)
    # Compare absolute physical strengths. The ORCA 7.0.0 printed scale
    # differs by about 0.62% on these HF cases, plus two-decimal rounding.
    np.testing.assert_allclose(result['rotatory_strength'], row['rotatory_strength'],
                               atol=.0051, rtol=.0064)
    if name == 'h2o-rhf':
        assert abs(result['rotatory_strength']).max() < 1e-7


def test_coordinate_frame_and_origin():
    mol, h, mass = _tiny('per-rhf')
    ref = vib.vcd(scf.RHF(mol).run(conv_tol=1e-12), h, mass=mass)
    shift = np.array([.84, -1.69, .72])
    rotation = Rotation.from_rotvec([.31, -.4, .65]).as_matrix()
    for sign in (1, -1):
        r = rotation*sign
        m = mol.set_geom_(mol.atom_coords() @ r.T+shift, unit='Bohr', inplace=False)
        hr = np.einsum('ixjy,ax,by->ijab', h.reshape(4, 3, 4, 3), r, r)
        rot = vib.vcd(scf.RHF(m).run(conv_tol=1e-12), hr, mass=mass)
        apt = r @ ref['apt'] @ r.T
        aat = sign*r @ ref['aat'] @ r.T + .25*np.cross(shift, apt)
        np.testing.assert_allclose(rot['apt'], apt, atol=1e-7, rtol=0)
        np.testing.assert_allclose(rot['aat'], aat, atol=1e-7, rtol=0)
        np.testing.assert_allclose(rot['rotatory_strength'], sign*ref['rotatory_strength'],
                                   atol=2e-5, rtol=0)
        np.testing.assert_allclose(rot['ir_intensity'], ref['ir_intensity'], atol=2e-5, rtol=0)


@pytest.mark.parametrize('name', ['per-rhf', 'hydion-uhf'])
def test_lda_response(name):
    mol, _, _ = _tiny(name)
    mf = (dft.UKS if mol.spin else dft.RKS)(mol, xc='lda,vwn')
    mf.grids.level = 0
    mf.run(conv_tol=1e-12)
    direct = vib.vcd(mf)
    adjoint = vib.vcd_tensors(mf)
    for k in ('apt', 'aat'):
        np.testing.assert_allclose(direct[k], adjoint[k], atol=5e-8, rtol=0)


def test_linear_one_electron_limit():
    mol = gto.M(atom='H 0 0 0; H 0 0 .88', basis='sto-3g', spin=1, charge=1, verbose=0)
    result = vib.vcd(scf.UHF(mol).run())
    assert len(result['frequency']) == 1
    np.testing.assert_allclose(result['rotatory_strength'], 0., atol=1e-10)


def test_strength_units_and_mode_filter():
    mol, h, mass = inputs(CASES['hydion-uhf'])
    tensor = np.random.default_rng(42).normal(size=(2, mol.natm, 3, 3))
    r = vib.vcd_modes(mol, h, *tensor, mass=mass)
    assert r['all_frequencies'][0] < 0 and r['mode_index'][0] == 1
    # Independent cgs conversion from hbar, statcoulombs, grams and cm/s.
    c = physical_constants['speed of light in vacuum'][0]*100
    a0 = physical_constants['Bohr radius'][0]*100
    e = physical_constants['elementary charge'][0]*c/10
    amu = physical_constants['atomic mass constant'][0]*1000
    hbar = physical_constants['reduced Planck constant'][0]*1e7
    omega = 2*np.pi*r['frequency']*c
    electric = e*np.sqrt(hbar/(2*amu*omega))[:, None]*r['polar']
    magnetic = 2*e*a0/c*np.sqrt(hbar*omega/(2*amu))[:, None]*r['axial']
    np.testing.assert_allclose(r['rotatory_strength'], (electric*magnetic).sum(axis=1)*1e44,
                               atol=1e-10, rtol=1e-7)
    np.testing.assert_allclose(r['dipole_strength'], (electric**2).sum(axis=1)*1e40, rtol=1e-7)
    cut = vib.vcd_modes(mol, h, *tensor, mass=mass, cutoff=r['frequency'][1])
    np.testing.assert_array_equal(cut['mode_index'], r['mode_index'][2:])
    double = vib.vcd_modes(mol, h, *tensor, mass=2*mass)
    np.testing.assert_allclose(double['rotatory_strength'], .5*r['rotatory_strength'], atol=1e-8)
    np.testing.assert_allclose(double['frequency'], r['frequency']/np.sqrt(2))
    assert vib.vcd_modes(mol, h, *tensor, cutoff=1e6)['frequency'].size == 0


def test_reject_invalid_inputs():
    mol, h, _ = _tiny('per-rhf')
    mf = scf.RHF(mol)
    with pytest.raises(ValueError, match='converge'):
        vib.vcd_tensors(mf)
    mf.run()
    with pytest.raises(ValueError, match='positive'):
        vib.vcd_tensors(mf, tol=-1.)
    with pytest.raises(NotImplementedError, match='density fitting'):
        vib.vcd_tensors(mf.density_fit().run())
    for xc in ('m06l', 'cam-b3lyp'):
        m = dft.RKS(mol, xc=xc)
        m.grids.level = 0
        with pytest.raises(NotImplementedError):
            vib.vcd_tensors(m.run())
    bad = np.zeros((3, 3))
    good = np.zeros((mol.natm, 3, 3))
    with pytest.raises(ValueError, match='field'):
        vib.vcd_modes(mol, h, good, bad)
    with pytest.raises(ValueError, match='cutoff'):
        vib.vcd_modes(mol, h, good, good, cutoff=-1.)
    with pytest.raises(ValueError, match='finite'):
        vib.vcd_modes(mol, h, good, good*np.nan)


def test_recovered_and_failed_response_restore_origin(monkeypatch):
    from electrolites import _nuclear_response

    mol, _, _ = _tiny('per-rhf')
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    def stalled(op, b, *args):
        return np.zeros_like(b)

    with mol.with_common_orig([.1, -.2, .5]):
        before = mol._env.copy()
        reference = vib.vcd_tensors(mf)
        monkeypatch.setattr(_nuclear_response, '_solve', stalled)
        recovered = vib.vcd_tensors(mf)
        for key in ('apt', 'aat'):
            np.testing.assert_allclose(recovered[key], reference[key], atol=1e-8, rtol=0)
        np.testing.assert_array_equal(mol._env, before)
        # Force both solves to fail, including the independent normalized retry.
        monkeypatch.setattr(_nuclear_response, '_normalized_solve', stalled)
        with pytest.raises(RuntimeError, match='unconverged'):
            vib.vcd_tensors(mf)
        np.testing.assert_array_equal(mol._env, before)
