"""Static Raman tensors measured by independent nuclear displacements."""
import numpy as np
import pytest

from benchmarks.moist_hessian import build
from electrolites import moist_electric as electric, moist_hessian
from test_moist_electric import molecule


@pytest.mark.parametrize('spin,options', [
    (0, dict(model='dpcm', point=True, fit=True)),
    (1, dict(model='slic')),
    (0, dict(model='mix')),
    (1, dict(model='lpb', xc='b3lyp', cavity='ISWIG')),
    (0, dict(model='iefpcm', xc='pbe0', fit=True)),
    (0, dict(model='nle', xc='lda,vwn', point=True)),
    (1, dict(model='slic', xc='pbe', fit=True, point=True, cavity='SWIG')),
    (0, dict(model='ssvpe', xc='tpss', fit=True, cavity='ISWIG')),
    (0, dict(model='cosmo', xc='cam-b3lyp', fit=True)),
])
def test_nuclear_direction(spin, options):
    mol = molecule(spin)
    u = np.random.default_rng(42).normal(size=(3, 3))
    u /= np.linalg.norm(u)
    h = .0003

    def driver(m):
        return build(m, tolerance=2.e-10, **options)

    def response(t):
        m = mol.set_geom_(mol.atom_coords()+t*u, unit='Bohr', inplace=False)
        return electric.polarizability(driver(m))

    mf = driver(mol)
    out = electric.raman_response(mf)
    assert out['field_residual'] < 1.e-8 and out['second_residual'] < 1.e-8
    assert out['stencil_evaluations'] == 0
    assert out['translation'] < 1.e-8
    np.testing.assert_allclose(out['hyperpolarizability'], electric.hyperpolarizability(mf),
                               atol=1.e-7, rtol=0.)
    target = np.einsum('axij,ax->ij', out['derivative'], u)
    np.testing.assert_allclose((response(h)-response(-h))/(2*h), target, atol=2.e-6, rtol=0.)


def test_modes_and_polarizations():
    mf = build(molecule(), model='slic')
    h = moist_hessian.kernel(mf)
    full = electric.raman(mf, laser_nm=532.)
    repeated = electric.raman(mf, h)
    assert full['activity'].shape == (3,)
    assert np.all(full['activity'] > 0.) and np.all(full['stokes'] > 0.)
    assert np.all((full['depolarization'] >= 0.) & (full['depolarization'] <= .75))
    np.testing.assert_allclose(repeated['activity'], full['activity'], atol=1.e-8)
    with pytest.raises(ValueError):
        electric.raman_response(mf, max_cycle=False)


@pytest.mark.parametrize('cavity', ['ISWIG', 'SWIG', None])
def test_independent_field_gradients(cavity):
    """25 vacuum or PySCF PCM gradients, with neither MOIST nor its CPHF kernel."""
    from pyscf import gto, scf
    from electrolites import moist, vibrations

    mol = gto.M(atom='H .1 -.1 .05; F .2 .2 1', basis='sto-3g', verbose=0)
    ref = scf.RHF(mol)
    if cavity:
        ref = ref.PCM()
        pcm = ref.with_solvent
        pcm.method, pcm.eps, pcm.lebedev_order = 'C-PCM', 20., 7
        pcm.surface_discretization_method = cavity
        pcm.equilibrium_solvation = True
    mf = moist.attach(scf.RHF(mol), 'C-PCM', 20. if cavity else 1.,
                      cavity=cavity or 'DROP', lebedev_order=7)
    for obj in (ref, mf):
        obj.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
        assert obj.converged
    assert abs(mf.e_tot-ref.e_tot) < 1.e-10
    ref_da = vibrations.raman_derivative(ref)
    da = electric.raman_response(mf)['derivative']
    np.testing.assert_allclose(da, ref_da, atol=4.e-6, rtol=0.)


def test_reject_hard_cutoff():
    from electrolites import _moist_raman, drop
    obj = build(molecule(), model='slic')
    surface = obj.with_solvent._host
    _moist_raman._regular_surface(surface)
    surface._state['branches']['area'][0] = drop.CUTOFF
    with pytest.raises(ValueError, match='hard cutoff'):
        _moist_raman._regular_surface(surface)
