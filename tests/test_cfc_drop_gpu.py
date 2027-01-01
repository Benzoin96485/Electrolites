"""A100 checks of ORCA 7 CFC-DROP point, force and response controls."""
import pytest
from pyscf import scf

from electrolites import moist, pressure
from test_cfc_drop import molecule
from test_cfc_drop_orca import verify

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


def test_device_copy():
    wet = moist.attach(scf.RHF(molecule()), 'IEF-PCM', cavity='CFC-DROP', lebedev_order=17,
                       cfc={'a1': -12., 'a2': -8., 'c': 3.})
    pair = pressure.attach(wet, pv=2., gostshyp=3.)
    gpu = pair.to_gpu()
    assert gpu.with_solvent._xp is cp
    for obj in (gpu, gpu.to_cpu()):
        assert obj.with_solvent.settings() == pair.with_solvent.settings()
        assert obj.with_pressure.cfc == (-12., -8., 3.)
        obj.with_solvent.build()
        obj.with_pressure.build()
        assert len(obj.with_solvent.surface['area']) == len(obj.with_pressure.surface['area']) == 248


@pytest.mark.parametrize('name', ['default', 'pv', 'iefpcm', 'mix', 'sharp', 'nh2',
                                  'ssvpe', 'lpb', 'gost', '302'])
def test_native(name):
    verify(name, gpu=True)
