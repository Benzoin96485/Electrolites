"""Mixed determinant phases, spin rotation, parity and infinite-c checks."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto, scf
from scipy.spatial.transform import Rotation

from benchmarks import spinor_vcd as check
from electrolites import magnetizability as mg, spinor_vcd as vcd, x2c_spinor as sp
from electrolites import vibrations


def molecule(name, basis='sto-3g'):
    if name in ('HeH', 'HHeH'):
        return check.system(name)
    atoms = {
        'H4': 'H .11 .10 -.3; H .3 .1 .6; H .2 1.25 .8; H 1.2 1.12 1.42',
        'water': 'O 0 .1 .03; H -.71 .07 .64; H .6 .05 .59',
        'HF': 'H .1 .3 -.4; F .5 -.4 .18',
        'HOOH': 'O 0 0 0; O 0 0 1.45; H .97 0 -.1; H -.29 .91 1.56',
    }
    return gto.M(atom=atoms[name], basis=basis, verbose=0)


def solve(mol, c=12., gpu=False):
    return sp.solve(mol, light_speed=c, gpu=gpu, conv_tol=1.e-13, conv_tol_grad=1.e-10)


@pytest.mark.parametrize('gauge', ['common', 'london'])
@pytest.mark.parametrize('balance', ['rkb', 'rmb'])
@pytest.mark.parametrize('label', ['HeH', 'HHeH'])
def test_rectangle(label, gauge, balance):
    out = check.check(label, gauge=gauge, balance=balance)
    assert abs(out['analytic']) > 1.e-3
    assert out['projection'] < 1.e-12
    assert out['error'] < 1.e-8
    assert abs(out['fine']-out['analytic']) < .3*abs(out['coarse']-out['analytic'])+1.e-9


def test_physical_rest_energy_scale():
    out = check.check('HHeH', speed=137.035999084, seed=1834)
    assert out['error'] < 1.e-8


@pytest.mark.parametrize('label', ['HeH', 'HHeH', 'water', 'HF', 'H4'])
def test_rigid_rotation(label):
    # In a fixed common gauge a rotation of the molecule rotates the
    # *whole* Dirac spinor. Thus the axial derivative measures d<L+S>/dB.
    mol = molecule(label)
    state = solve(mol, 137. if label in ('HF', 'water') else 12.)
    rigid = state.rotation(atoms=())
    data = vcd.tensors(state, gauge='common', balance='rkb', origin=rigid.center)
    a = data['aat']-.25*np.cross(rigid.center, data['apt'])
    u = np.cross(np.eye(3)[:, None, :], mol.atom_coords()-rigid.center)
    g = 4*mg.PROTON_MASS*np.einsum('axf,uax->fu', a, u) @ rigid.inverse_inertia
    assert_allclose(g, rigid.rotational_g.total, atol=3.e-9, rtol=0.)
    assert_allclose(data['apt'].sum(axis=0), mol.charge*np.eye(3), atol=2.e-9)


@pytest.mark.parametrize('label', ['HeH', 'HHeH', 'H4', 'HF', 'water'])
def test_rhf_limit(label):
    mol = molecule(label)
    mf = scf.RHF(mol).run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    scalar = vibrations.vcd_tensors(mf)
    # Keep the largest Z/c below 0.1 for the three-point extrapolation.
    data = [vcd.tensors(solve(mol, c)) for c in (100., 200., 400.)]
    for key in ('apt', 'aat'):
        a, b, c = [record[key]-scalar[key] for record in data]
        assert np.max(abs(c)) < .28*np.max(abs(b)) < .28**2*np.max(abs(a))
        assert_allclose((64*c-20*b+a)/45, 0., atol=1.e-8, rtol=0.)


def test_cartesian_directions_and_supplied_hessian(monkeypatch):
    mol = molecule('H4')
    state = solve(mol)
    density = state.rkb_density.copy()
    h = state.hessian()
    from electrolites import spinor_response as sr
    real = sr._jacobian
    count = []

    def counted(*args):
        count.append(1)
        return real(*args)

    monkeypatch.setattr(sr, '_jacobian', counted)
    data = state.vcd()
    assert len(count) == 1
    assert data['backend'] == 'cpu' and data['balance'] == 'rmb'
    assert data['gauge'] == 'london' and data['magnetic_nullity'] == 0
    assert data['response_nullity'] == 0
    assert max(data['magnetic_residual'], data['response_residual']) < 1.e-8
    assert len(data['all_frequencies']) == 6 and len(data['frequency']) == 5
    assert min(data['rotatory_strength']) < -10 < 10 < max(data['rotatory_strength'])

    def reject(*args, **kwargs):
        raise AssertionError('unnecessary second derivatives')

    from electrolites import _spinor_second
    monkeypatch.setattr(_spinor_second, 'two_body', reject)
    other = state.vcd(h.transpose(0, 2, 1, 3).reshape(12, 12))
    for key in ('apt', 'aat', 'frequency', 'rotatory_strength', 'ir_intensity'):
        assert_allclose(other[key], data[key], atol=1.e-9, rtol=0.)
    heavy = state.vcd(h, mass=[2., 1., 1., 1.], cutoff=2000.)
    assert np.all(heavy['frequency'] > 2000.)
    assert len(heavy['frequency']) < len(data['frequency'])
    np.testing.assert_array_equal(density, state.rkb_density)


@pytest.mark.parametrize('label', ['H4', 'water'])
def test_frame_and_mirror(label):
    mol = molecule(label)
    mol.nucmod = 'gauss'
    mol.build(False, False)
    shift = np.array([.31, -.2, .23])
    rot = -Rotation.from_rotvec([.14, .51, -.8]).as_matrix()
    image = mol.set_geom_(mol.atom_coords() @ rot.T+shift, unit='Bohr', inplace=False)
    a, b = [solve(m).vcd() for m in (mol, image)]
    p = rot @ a['apt'] @ rot.T
    assert_allclose(b['apt'], p, atol=2.e-8, rtol=0.)
    assert_allclose(b['aat'], -(rot @ a['aat'] @ rot.T)+.25*np.cross(shift, p),
                    atol=2.e-8, rtol=0.)
    assert_allclose(b['frequency'], a['frequency'], atol=2.e-5, rtol=0.)
    assert_allclose(b['rotatory_strength'], -a['rotatory_strength'], atol=2.e-5, rtol=0.)
    assert_allclose(b['ir_intensity'], a['ir_intensity'], atol=2.e-5, rtol=0.)


def test_validation():
    mol = molecule('HeH')
    state = solve(mol)
    with pytest.raises(TypeError, match='Result'):
        vcd.tensors(mol)
    with pytest.raises(NotImplementedError, match='paired'):
        vcd.tensors(sp.solve(mol, paired=False))
    with pytest.raises(NotImplementedError, match='zero'):
        vcd.tensors(sp.solve(mol, field=(0., 0., .0001)))
    with pytest.raises(ValueError, match='two atoms'):
        vcd.tensors(solve(gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)))
    for kw in (dict(origin=np.zeros(3)), dict(gauge='other'), dict(balance=None),
               dict(gauge='common', origin=[1, 2]), dict(max_memory=0.)):
        with pytest.raises(ValueError):
            state.vcd(**kw)
    with pytest.raises(MemoryError):
        state.vcd(max_memory=.001)
