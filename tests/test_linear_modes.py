"""Rotated linear mode counts, laboratory axes, masses and observable contractions."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto
from pyscf.data import nist
from pyscf.hessian import thermo

from electrolites import vibrations as vib


def _fixture(atoms, end, *, imaginary=False, degenerate=False):
    """Synthetic springs. Distinct bending stiffnesses test each Cartesian axis."""
    n = len(atoms)
    z = end / np.linalg.norm(end)
    x = np.cross([0., 0., 1.], z)
    x /= np.linalg.norm(x)
    rotation = np.column_stack([x, np.cross(z, x), z])
    r = np.zeros((n, 3))
    r[:, 2] = np.arange(2-n, 2)*np.linalg.norm(end)
    mol = gto.M(atom=list(zip(atoms, r)), basis='sto-3g', verbose=0)
    shifted = mol.set_geom_(r @ rotation.T + [.2, -.7, 1.3], unit='Angstrom', inplace=False)
    h = np.zeros((n, n, 3, 3))
    diff = np.diff(np.eye(n), axis=0)
    h[:, :, 2, 2] = (.21 if not imaginary else -.21)*(diff.T @ diff)
    if n == 3:
        bend = np.outer([1., -2., 1.], [1., -2., 1.])
        h[:, :, 0, 0] = .012*bend
        h[:, :, 1, 1] = (.012 if degenerate else .023)*bend
    return mol, shifted, rotation, h


@pytest.mark.parametrize('atoms,end', [(('Li', 'H'), [1., 1., 1.]),
                                        (('O', 'C', 'O'), [.1, .3, 1.7])])
@pytest.mark.parametrize('substitute', [False, True])
def test_laboratory_modes_and_tensors(atoms, end, substitute):
    mol, moved, r, h = _fixture(atoms, np.array(end))
    mass = mol.atom_mass_list(isotope_avg=True)
    if substitute:
        mass[-1] = 2.014101778 if len(atoms) == 2 else 17.99916
    n = mol.natm
    size = 3*n-5
    rng = np.random.default_rng(2013)
    apt, aat = rng.normal(size=(2, n, 3, 3))
    d = rng.normal(size=(n, 3, 3, 3))
    d += d.swapaxes(-1, -2).copy()
    dr = np.einsum('nijk,ai,bj,ck->nabc', d, r, r, r)
    original = moved.atom_coords()
    vcd = vib.vcd_modes(mol, h, apt, aat, mass=mass)
    vcd_r = vib.vcd_modes(moved, r@h@r.T, r@apt@r.T, r@aat@r.T, mass=mass)
    ir = vib.ir_modes(moved, r@h@r.T, r@apt@r.T, mass=mass)
    assert_allclose(ir['frequency'], vcd_r['frequency'])
    assert len(ir['frequency']) == size
    for key in ('frequency', 'ir_intensity', 'dipole_strength', 'rotatory_strength'):
        assert_allclose(vcd_r[key], vcd[key], rtol=1.e-10, atol=1.e-10)
    ra = vib.raman_modes(mol, h, d, mass=mass, laser_nm=532.)
    rb = vib.raman_modes(moved, r@h@r.T, dr, mass=mass, laser_nm=532.)
    for key in ('frequency', 'activity', 'depolarization', 'stokes'):
        assert_allclose(rb[key], ra[key], rtol=1.e-10, atol=1.e-10)
    modes = ir['modes']
    gram = np.einsum('iax,jax,a->ij', modes, modes, mass)
    assert_allclose(gram, np.eye(size), atol=1.e-12)
    assert_allclose(np.einsum('nax,a->nx', modes, mass), 0., atol=1.e-12)
    assert_allclose(np.einsum('nax,a->nx', np.cross(original, modes), mass), 0., atol=1.e-12)
    assert_allclose(moved.atom_coords(), original)
    # Independent full Cartesian diagonalization. Drop the five zero
    # eigenvalues. Convert hartree/(bohr^2 amu) to cm^-1 using SI.
    f = h.transpose(0, 2, 1, 3).reshape(3*n, 3*n)
    m = np.repeat(mass, 3)
    k = np.linalg.eigvalsh(f/np.sqrt(np.outer(m, m)))[5:]
    if n == 2:
        assert_allclose(k, .21*np.sum(1./mass))
    hz = np.sqrt(k*nist.HARTREE2J/(nist.BOHR_SI**2*nist.ATOMIC_MASS))/(2*np.pi)
    assert_allclose(ir['frequency'], hz/(100*nist.LIGHT_SPEED_SI), atol=1.e-9, rtol=0.)


def test_linear_iron_isotope_and_beam():
    mol, moved, r, h = _fixture(('O', 'Fe', 'O'), np.array([.8, .9, .3]))
    beam = np.array([-.2, .1, .6])
    a = vib.nrvs(mol, h, direction=beam)
    b = vib.nrvs(moved, r@h@r.T, direction=r@beam)
    assert b['isotope_frequencies'].shape == (4, 1)
    for key in ('frequency', 'isotope_frequencies', 'pvdos', 'recoilless', 'one_phonon',
                'two_phonon'):
        assert_allclose(b[key], a[key], rtol=1.e-10, atol=1.e-10)


def test_degenerate_bends_and_imaginary_stretches():
    mol, moved, r, h = _fixture(('O', 'C', 'O'), np.array([.1, .3, 1.7]),
                                imaginary=True, degenerate=True)
    apt = np.random.default_rng(98).normal(size=(3, 3, 3))
    a = vib.ir_modes(mol, h, apt)
    b = vib.ir_modes(moved, r@h@r.T, r@apt@r.T)
    assert len(b['all_frequencies']) == 4 and len(b['frequency']) == 2
    assert np.all(b['all_frequencies'][:2] < 0.)
    assert_allclose(b['all_frequencies'], a['all_frequencies'], atol=1.e-9, rtol=0.)
    assert_allclose(b['ir_intensity'].sum(), a['ir_intensity'].sum(), rtol=1.e-11)


def test_linear_correction_is_narrow(monkeypatch):
    """Force the upstream wrong count independently of BLAS rounding."""
    mol, moved, r, h = _fixture(('O', 'C', 'O'), np.array([.1, .3, 1.7]))
    original = thermo.harmonic_analysis
    calls = []

    def drop_rotation(mol, *args, **kwargs):
        result = original(mol, *args, **kwargs)
        calls.append(mol.atom_coords())
        if len(calls) == 1:
            result['freq_wavenumber'] = result['freq_wavenumber'][:3]
            result['norm_mode'] = result['norm_mode'][:3]
        return result

    monkeypatch.setattr(thermo, 'harmonic_analysis', drop_rotation)
    assert len(vib.ir_modes(moved, r@h@r.T, np.zeros((3, 3, 3)))['all_frequencies']) == 4
    assert len(calls) == 2 and not calls[1][:, :2].any()
    # A genuine bend must keep the native projector, even for a tiny angle.
    xyz = mol.atom_coords()
    xyz[1, 0] += .002
    bent = mol.set_geom_(xyz, unit='Bohr', inplace=False)
    expected = original(bent, h, imaginary_freq=False)
    actual = vib.ir_modes(bent, h, np.zeros((3, 3, 3)))
    assert len(calls) == 3 and len(actual['all_frequencies']) == 3
    assert_allclose(actual['all_frequencies'], expected['freq_wavenumber'])
    atom = gto.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
    with pytest.raises(ValueError, match='at least two atoms'):
        vib.ir_modes(atom, np.zeros((3, 3)), np.zeros((1, 3, 3)))
