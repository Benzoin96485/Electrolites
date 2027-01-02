"""Scalar ECP nuclear motion, APT, isotope masses and IR."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import gto
from pyscf.data import elements

from benchmarks import scf_ir_ecp as bench
from electrolites import _magnetic_ecp, vibrations as vib
from electrolites._nuclear_mass import atom_mass_list


@pytest.mark.parametrize('name', bench.CASES)
def test_energy_and_dipole(name):
    row = bench.check(name)
    assert row['dipole'] < 1.e-10
    assert row['apt'] < 1.e-7
    assert row['curvature'] < 2.e-7
    assert row['adjoint'] < 1.e-8
    assert row['intensity'] < 1.e-5
    assert row['translation'] < 1.e-7
    if name in ('local', 'rhf', 'uhf'):
        assert row['rotation'] < 1.e-7


@pytest.mark.parametrize('name', ['local', 'rhf-pcm', 'pbe', 'cam-pcm'])
def test_no_magnetic_path(name, monkeypatch):
    mf = bench.solve(name)
    mol = mf.mol
    options = dict(grid_response=True)
    ref = [vib.vcd_tensors(mf, ecp_path=path, **options)
           for path in ('center', 'straight')]
    env = mol._env.copy()
    charges = mol.atom_charges().copy()
    grad = type(mf.nuc_grad_method())

    def forbidden(*args, **kwargs):
        pytest.fail('magnetic ECP path entered infrared response')

    monkeypatch.setattr(_magnetic_ecp, 'derivatives', forbidden)
    t = vib.ir_tensors(mf)
    data = vib.ir(mf)
    np.testing.assert_array_equal(mol._env, env)
    np.testing.assert_array_equal(mol.atom_charges(), charges)
    assert type(mf.nuc_grad_method()) is grad
    for out in (t, data):
        assert 'ecp_path' not in out and 'aat' not in out
        assert_allclose(out['apt_charge'].sum(), mol.charge, atol=1.e-8)
        for v in ref:
            assert_allclose(out['apt'], v['apt'], atol=1.e-8, rtol=0.)


def test_partial_masses():
    row = bench.isotope()
    assert row['frequency'][1] < 1.e-8
    assert row['intensity'][1] < 1.e-8
    m = bench.solve('rhf').mol
    atm = m._atm.copy()
    for properties, expected in [
            ({}, [elements.MASSES[11], 1.008, 1.008]),
            ({2: {'mass': 2.0141}}, [elements.MASSES[11], 2.0141, 1.008]),
            ({'Na': {'mass': 23.1}, 'H': {'mass': 2.0141}, 3: {'mass': 3.}},
             [23.1, 2.0141, 3.])]:
        m.nucprop = properties
        assert_allclose(atom_mass_list(m), expected, atol=1.e-10, rtol=0.)
        np.testing.assert_array_equal(m._atm, atm)
    h = np.eye(3*m.natm)
    supplied = [22., 1., 1.]
    assert_allclose(vib._inputs(m, h, supplied)[1], supplied)
    with pytest.raises(ValueError, match='positive mass'):
        vib._inputs(m, h, [0., 1., 1.])


def test_ghost_and_all_electron_masses():
    for ecp in ('lanl2dz', None):
        m = gto.M(atom='Na 0 0 0; H .1 0 1; ghost-H .3 .5 1', verbose=0,
                  ecp={'Na': ecp} if ecp else {},
                  basis={'Na': 'lanl2dz' if ecp else 'sto-3g', 'H': 'sto-3g'})
        m.nucprop = {'Na': {'mass': 23.1}}
        assert_allclose(atom_mass_list(m), m.atom_mass_list(isotope_avg=True))
        h = np.eye(3*m.natm)
        with pytest.raises(ValueError, match='positive mass'):
            vib._inputs(m, h, None)
        m.nucprop[3] = {'mass': 2.}
        assert_allclose(vib._inputs(m, h, None)[1], [23.1, 1.008, 2.])


def test_reject_unsupported():
    mf = bench.solve('rhf')
    with pytest.raises(NotImplementedError, match='ecp_path'):
        vib.vcd_tensors(mf)
    with pytest.raises(NotImplementedError, match='fitting'):
        vib.ir_tensors(mf.density_fit().run())
    pcm = mf.PCM()
    pcm.with_solvent.set(method='COSMO', lebedev_order=9)
    pcm.run()
    with pytest.raises(NotImplementedError, match='all-electron'):
        vib.ir_tensors(pcm)
    mf.mol._ecpbas[0, gto.SO_TYPE_OF] = 1
    with pytest.raises(NotImplementedError, match='spin-orbit'):
        vib.ir(mf)


def test_orca_semi_local():
    row = bench.orca('teoh')
    for mode in ('native', 'external'):
        assert row[mode]['frequency'] < .001
        assert row[mode]['apt'] < 1.e-7
        assert row[mode]['intensity'] < .0001
