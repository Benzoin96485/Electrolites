"""Check device evaluation of both calibrated and numerical ECP populations."""
import numpy as np
import pytest
from pyscf import scf

from benchmarks.hirshfeld_heavy import converge, molecule
from benchmarks.hirshfeld_valence import HEAVY, probe, product
from electrolites import stockholder

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('no GPU', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('no GPU', allow_module_level=True)


@pytest.mark.parametrize('name', ['lao', 'i2m', 'hgcl2', 'Sg', 'Og'])
def test_grid_and_moments(name):
    if name in HEAVY:
        mf = scf.UHF(probe(name))
        dm = product(mf.mol)
    else:
        mf = converge(molecule(name))
        dm = mf.make_rdm1()
    values = stockholder.hirshfeld(mf, dm=dm, proatoms='valence_hf', level=2)
    gpu = stockholder.hirshfeld(mf, dm=cp.asarray(dm), proatoms='valence_hf',
                                level=2, block_size=12417)
    assert (values['backend'], gpu['backend']) == ('cpu', 'gpu')
    assert values['ngrid'] == gpu['ngrid']
    for key in ('charges', 'population', 'spin', 'dipole', 'quadrupole',
                'octupole', 'radial3', 'proatom_energy', 'proatom_residual'):
        np.testing.assert_allclose(values[key], gpu[key], atol=1.e-10, rtol=1.e-11, err_msg=key)
