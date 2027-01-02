"""Analytic SCF IR response without a magnetic calculation."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import scf_ir as bench
from electrolites import _vcd, magnetizability, vibrations as vib


@pytest.mark.parametrize('name', bench.CASES)
def test_independent_displacements(name):
    row = bench.check(name)
    assert row['dipole'] < 1.e-10
    assert row['apt'] < 1.e-7
    assert row['hessian'] < 1.e-7
    assert row['adjoint'] < 1.e-8
    assert row['intensity'] < 1.e-5
    assert row['translation'] < 1.e-7
    if name in ('core', 'uhf1', 'water', 'nh2', 'water-j', 'nh2-jk'):
        assert row['rotation'] < 1.e-7


@pytest.mark.parametrize('name', ['core', 'nh2-jk', 'pbe0-j', 'cosmo', 'tpssh', 'point-cam'])
def test_reuse_and_electric_only(monkeypatch, name):
    mf = bench.solve(name)
    nuclear, adjoint = _vcd._nuclear, _vcd._coupled
    calls = []

    def n(*args, **kwargs):
        calls.append('nuclear')
        return nuclear(*args, **kwargs)

    def a(obj, orbitals, rhs, *args, **kwargs):
        assert all(block.shape[0] == 3 for block in rhs)
        calls.append('electric')
        return adjoint(obj, orbitals, rhs, *args, **kwargs)

    def forbidden(*args, **kwargs):
        pytest.fail('magnetic response entered the IR calculation')

    monkeypatch.setattr(magnetizability, '_first_order', forbidden)
    monkeypatch.setattr(_vcd, '_london', forbidden)
    monkeypatch.setattr(_vcd, '_nuclear', n)
    monkeypatch.setattr(_vcd, '_coupled', a)
    data = vib.ir(mf)
    assert calls == ['nuclear']
    assert 'aat' not in data and 'ir_intensity_pair' not in data
    ref = vib.ir_tensors(mf)
    assert calls == ['nuclear', 'electric']
    assert 'hessian' not in ref
    ext = vib.ir(mf, hessian=data['hessian'])
    assert calls == ['nuclear', 'electric', 'electric']
    assert 'hessian' not in ext
    for key in ('apt', 'apt_charge', 'dipole'):
        assert_allclose(data[key], ref[key], atol=1.e-8, rtol=0.)
        assert_allclose(ext[key], ref[key], atol=1.e-8, rtol=0.)
    assert_allclose(data['apt_charge'].sum(), mf.mol.charge, atol=1.e-8)
    assert data['backend'] == 'cpu' and data['grid_response'] == hasattr(mf, 'xc')


@pytest.mark.parametrize('moving', [True, False])
def test_vcd_and_isotopes(moving):
    mf = bench.solve('cam-cpcm')
    mass = mf.mol.atom_mass_list(isotope_avg=True)
    mass[-1] = 2.0141
    ir = vib.ir(mf, mass=mass, grid_response=moving, atom_pairs=True)
    vcd = vib.vcd(mf, mass=mass, grid_response=moving)
    for key in ('frequency', 'apt', 'polar', 'dipole_strength', 'ir_intensity'):
        assert_allclose(ir[key], vcd[key], atol=1.e-8, rtol=1.e-8)
    assert_allclose(ir['polar_by_atom'].sum(1), ir['polar'], atol=1.e-11)
    pairs = ir['ir_intensity_pair']
    assert_allclose(pairs, pairs.swapaxes(1, 2), atol=1.e-12)
    assert_allclose(pairs.sum(2), ir['ir_intensity_by_atom'], atol=1.e-12)
    assert_allclose(pairs.sum((1, 2)), ir['ir_intensity'], atol=1.e-10)
    empty = vib.ir_modes(mf.mol, ir['hessian'], ir['apt'], cutoff=1.e6, atom_pairs=True)
    assert empty['ir_intensity_pair'].shape == (0, mf.mol.natm, mf.mol.natm)


def test_silent_and_invalid():
    mf = bench.solve('water')
    data = vib.ir(mf)
    empty = np.zeros_like(data['apt'])
    dark = vib.ir_modes(mf.mol, data['hessian'], empty, atom_pairs=True)
    assert np.all(dark['ir_intensity_pair'] == 0.)
    with pytest.raises(ValueError, match='atom_pairs'):
        vib.ir_modes(mf.mol, data['hessian'], empty, atom_pairs=1)
    with pytest.raises(ValueError, match='grid_response'):
        vib.ir_tensors(mf, grid_response=1)
    mf.converged = False
    with pytest.raises(ValueError, match='converge'):
        vib.ir(mf)


@pytest.mark.parametrize('name', ['h2o-rhf', 'hofion-uhf', 'per-RHFpcm110'])
def test_archive(name):
    row = bench.orca(name, native=True)
    assert row['apt'] < 1.e-6
    assert row['frequency'] < .01
    assert row['intensity'] < .001
