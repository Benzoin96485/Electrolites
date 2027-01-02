"""GPU solvent/pressure conversion and fixed-radius ORCA 7 response."""
import numpy as np
import pytest
from pyscf import scf

from electrolites import moist, pressure
from electrolites.moist_radii import RadiiSet
from test_moist_radii import molecule
from test_moist_radii_orca import verify

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


def test_conversion():
    mol = molecule()
    spec = RadiiSet('bondi', elements={8: 1.91}, atoms={1: 1.45})
    wet = moist.attach(scf.RHF(mol), cavity='ISWIG', radii_table=spec, lebedev_order=17)
    pair = pressure.attach(wet, pv=2., gostshyp=10.)
    device = pair.to_gpu()
    assert device.with_solvent._xp is cp
    for obj in (device, device.to_cpu()):
        assert obj.with_solvent.settings() == wet.with_solvent.settings()
        assert obj.with_pressure.radii_table == spec
        obj.with_solvent.build()
        obj.with_pressure.build()
        for surf in (obj.with_solvent._host, obj.with_pressure.surface):
            np.testing.assert_array_equal(surf['R_J'], spec.resolve(mol))
            assert len(surf['area']) == 229


@pytest.mark.parametrize('name', ['both', 'cfc', 'mixed', 'radical', 'contour'])
def test_native(name):
    verify(name, gpu=True)
