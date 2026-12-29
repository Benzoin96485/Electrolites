"""Selected physical displacements must agree with the full nuclear response."""
import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.efg_hfc_grad import DIRECTION
from electrolites import _efg_hfc_grad as driver, efg_hfc as eh, mossbauer as mb
from test_efg_hfc_grad import _scf
from test_efg_hfc_pcm import _solvated, _values
from test_mossbauer_grad import _molecule, _small


def compare(full, modes, u, atol=1.e-7):
    keys = ('dV', 'dV_el', 'dV_nuc', 'drho0', 'drho_spin', 'dA', 'dA_dip', 'dA_iso',
            'd_field_t', 'd_isomer_shift_mm_s', 'd_doublet_mm_s', 'd_dEQ_mm_s',
            'd_abs_dEQ_mm_s')
    assert len(modes) == len(full)
    for a, b in zip(full, modes):
        assert a['atom'] == b['atom'] and b['response_residual'] < 1.e-8
        for k in keys:
            if a.get(k) is not None:
                expected = np.tensordot(np.asarray(u).reshape(-1, *a[k].shape[:2]), a[k],
                                        axes=([1, 2], [0, 1]))
                np.testing.assert_allclose(b[k], expected, atol=atol, rtol=1.e-8, err_msg=k)


@pytest.mark.parametrize('spin,xc,fitted', [
    (0, None, False), (1, None, False), (0, 'pbe0', True),
    (1, 'tpss', False), (1, 'cam-b3lyp', True)])
def test_directional_response(monkeypatch, spin, xc, fitted):
    mf = _scf(spin, xc, fitted)
    atoms = [2, 0]
    full = eh.gradients(mf, atoms)
    original = driver._coupled
    counts = []

    def track(mf, orbitals, rhs, *args, **kwargs):
        counts.append(rhs[0].shape[0])
        return original(mf, orbitals, rhs, *args, **kwargs)

    monkeypatch.setattr(driver, '_coupled', track)
    x = DIRECTION
    y = np.roll(x, 1, axis=0)
    u = np.stack([x, -x, .2*y+x, np.zeros_like(x), 2.e-12*y])
    modes = eh.gradients(mf, atoms, directions=u)
    assert counts == [2]
    compare(full, modes, u, 1.e-6)
    for a, b in zip(full, modes):
        key = 'dA' if spin else 'dV'
        val = np.einsum('axij,ax->ij', a[key], y)
        np.testing.assert_allclose(b[key][-1]/2.e-12, val, atol=1.e-6, rtol=0)
        assert not b[key][3].any()
    only = eh.hfc_grad if spin else eh.efg_grad
    compare(only(mf, atoms), only(mf, atoms, directions=x), x, 1.e-6)
    assert counts == [2, 1]


def test_rigid_motion():
    # A rigid rotation carries the tensors in laboratory axes. Isotropic
    # quantities do not change. These references use static operators only.
    mf = _scf()
    w = np.array([[0., -.4, .3], [.4, 0., -.7], [-.3, .7, 0.]])
    rotation = mf.mol.atom_coords() @ w.T
    translation = np.tile([.2, -.3, .8], (mf.mol.natm, 1))
    rows = eh.gradients(mf, directions=[translation, rotation])
    for row, v, a in zip(rows, eh.efg(mf), eh.hfc(mf)):
        for key in ('drho0', 'drho_spin', 'dA_iso'):
            np.testing.assert_allclose(row[key], 0., atol=2.e-7)
        for key, tensor in [('dV', v['V']), ('dA', a['A'])]:
            np.testing.assert_allclose(row[key][0], 0., atol=2.e-7)
            np.testing.assert_allclose(row[key][1], w @ tensor-tensor @ w, atol=2.e-7, rtol=1.e-8)


def test_equilibrium_pcm_displacements():
    mf = _solvated()
    original = mf.with_solvent.surface
    modes = eh.gradients(mf, directions=DIRECTION)
    assert mf.with_solvent.surface is original
    for value in modes:
        assert value['solvent']['equilibrium'] and value['grid_response']
    differences = []
    for h in (.008, .004):
        minus, plus = [_values(_solvated(s*h)) for s in (-1, 1)]
        differences.append({k: (plus[k]-minus[k])/(2*h) for k in plus})
    for key in differences[0]:
        slopes = np.array([row['d'+key][0] for row in modes])
        richardson = (4*differences[1][key]-differences[0][key])/3
        np.testing.assert_allclose(slopes, richardson, atol=4.e-5 if key == 'A' else 2.e-7, rtol=0)


def test_spectral_modes():
    mf = _small(_molecule())
    cal = mb.Calibration(-.35, .44, 11810., mb.protocol(mf, 'model'), 'test', 'test')
    opts = dict(geometry='model', calibration=cal, extrapolate='allow', tol=1.e-11)
    u = np.random.default_rng(813).normal(size=(3, 2, 3))
    grid = np.linspace(-5., 5., 81)
    for spin in (None, [.1, .2, .3]):
        full = mb.gradients(mf, spin=spin, **opts)
        modes = mb.gradients(mf, spin=spin, directions=u, **opts)
        compare(full, modes, u, 1.e-6)
        a, b = [mb.spectrum_gradient(rows[0], grid, direction=[0., 0., 1.])
                for rows in (full, modes)]
        np.testing.assert_allclose(b['derivative'], np.einsum('pax,axv->pv', u, a['derivative']),
                                   atol=2.e-7, rtol=1.e-8)


def test_constant_and_rank_deficient():
    def mol(atom, **kwargs):
        return gto.M(atom=atom, basis='sto-3g', verbose=0, **kwargs)

    u = np.array([[.1, .2, .3], [-.3, .6, .2]])
    he = scf.RHF(mol('He 0 0 0; He 0 0 1.3')).run()
    compare(eh.efg_grad(he), eh.efg_grad(he, directions=u), u)
    h = scf.UHF(mol('H 0 0 0', spin=1)).run()
    a, = eh.gradients(h, directions=u[None, :1])
    assert a['dA'].shape == (1, 3, 3) and not a['dV'].any()
    a, = eh.gradients(he, [0], directions=np.zeros((2, 2, 3)))
    assert a['drho0'].shape == (2,) and not a['dV'].any()
    ion = scf.UHF(mol('H 0 0 0; H 0 0 .8', charge=1, spin=1)).run()
    compare(eh.gradients(ion), eh.gradients(ion, directions=u), u)


def test_blocked_and_invalid_directions():
    a = 'O 0 0 0; H 0 .8 .6; H 0 -.8 .6; He 0 0 3; He 0 0 -3'
    mf = scf.RHF(gto.M(atom=a, basis='sto-3g', verbose=0)).run(conv_tol=1.e-12)
    u = np.random.default_rng(12).normal(size=(16, 5, 3))
    compare(eh.efg_grad(mf, [1]), eh.efg_grad(mf, [1], directions=u), u)
    for bad in (np.nan, True, u[:, :, :2], u[:0], u.astype(bool), u+0.j, u*np.inf, np.zeros(15)):
        with pytest.raises(ValueError, match='directions'):
            eh.efg_grad(mf, [1], directions=bad)
