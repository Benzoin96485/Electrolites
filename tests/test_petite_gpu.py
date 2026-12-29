"""Contraction on a CUDA device, including spin and range separation."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf
from scipy.spatial.transform import Rotation

from benchmarks import symmetry_orca
from electrolites import _petite, symmetry

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

from gpu4pyscf import dft as gdft, scf as gscf  # noqa: E402


WATER = 'O 0 0 0; H 0 -.757 .587; H 0 .757 .587'


@pytest.mark.parametrize('cart', [False, True])
def test_reference_and_no_host_contraction(cart, monkeypatch):
    raw = gto.M(atom=WATER, basis='cc-pvdz', cart=cart, verbose=0)
    r = Rotation.from_rotvec([-.8, .4, .72]).as_matrix()
    raw.set_geom_(raw.atom_coords() @ r + [1, -.5, 1.5], unit='Bohr')
    mol = symmetry.symmetrize(raw, orient=False).mol
    p = symmetry.PetiteList(mol)
    rng = np.random.default_rng(528)
    d = rng.normal(size=(3, mol.nao, mol.nao)) + 1j*rng.normal(size=(3, mol.nao, mol.nao))
    # Non-contiguous, complex, not invariant under the point group.
    dev = cp.asarray(d.transpose(0, 2, 1).copy()).transpose(0, 2, 1)
    monkeypatch.setattr(_petite, '_cpu', lambda *a: pytest.fail('host contraction'))
    for omega in (.31, -.31, 0.):
        with mol.with_range_coulomb(omega):
            eri = mol.intor('int2e', aosym='s1')
        j0 = np.einsum('ijkl,...lk->...ij', eri, d)
        k0 = np.einsum('ijkl,...jk->...il', eri, d)
        j, k = p.get_jk(dev, omega=omega)
        for actual, ref in ((j, j0), (k, k0)):
            assert isinstance(actual, cp.ndarray)
            np.testing.assert_allclose(actual.get(), ref, rtol=0, atol=4e-12)
    assert p.get_jk(dev[0], with_j=False)[0] is None
    assert p.get_jk(dev[0], with_k=False)[1] is None


@pytest.mark.parametrize('kind,spin,xc', [
    ('RHF', 0, None), ('UHF', 1, None), ('ROHF', 1, None),
    ('RKS', 0, 'pbe0'), ('UKS', 1, 'cam-b3lyp'), ('ROKS', 1, 'pbe')])
def test_scf(kind, spin, xc):
    mol = symmetry.symmetrize(gto.M(atom=WATER, basis='6-31g', spin=spin,
                                   charge=spin, verbose=0)).mol
    ref = getattr(dft if xc else scf, kind)(mol)
    mf = symmetry.adapt(getattr(gdft if xc else gscf, kind)(mol), petite=True)
    for obj in (ref, mf):
        if xc:
            obj.xc, obj.grids.level = xc, 2
        obj.conv_tol = 1e-10
        obj.kernel()
    assert mf.converged and ref.converged
    assert abs(mf.e_tot - ref.e_tot) < 1e-8
    assert mf.get_irrep_nelec() == ref.get_irrep_nelec()
    assert mf.check_symmetry() < 1e-9
    assert mf._eri is None
    assert mf.petite_list._device is not None
    assert isinstance(mf.get_j(dm=mf.make_rdm1()), cp.ndarray)
    assert not hasattr(mf.undo_symmetry(), 'petite_list')
    assert type(mf.to_cpu()) is type(ref)


@pytest.mark.parametrize('name', ['h2o', 'ch4n'])
def test_orca(name):
    ref = json.loads(symmetry_orca.DATA.read_text())[name]
    r, mf = symmetry_orca.run_scf(name, gpu=True, petite=True)
    assert r.point_group == ref['point_group']
    assert abs(mf.e_tot - ref['energy']) < 2e-9
    assert mf.petite_list.multiplicity.sum() == mf.petite_list.nquartets
    assert len(mf.petite_list.quartets) < mf.petite_list.nquartets
