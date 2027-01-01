"""Device checks of complete native iSwiG point sets and response terms."""
import pytest
from pyscf import scf

from benchmarks import moist_ri_orca as ri
from electrolites import moist, pressure
from test_moist_iswig import molecule
from test_moist_iswig_orca import verify
from test_moist_ri_orca import check_case

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


def test_model_conversion():
    mf = moist.attach(scf.RHF(molecule()), 'IEF-PCM', cavity='ISWIG', lebedev_order=17,
                      cut_f=.5, cut_a=.01)
    combo = pressure.attach(mf, pv=2., gostshyp=10.)
    device = combo.to_gpu()
    assert device.with_solvent._xp is cp
    for obj in (device, device.to_cpu()):
        assert obj.with_solvent.settings() == mf.with_solvent.settings()
        assert obj.with_pressure.cut_f == .5 and obj.with_pressure.cut_a == .01
        obj.with_solvent.build()
        assert len(obj.with_solvent.surface['raw_index']) == 199


@pytest.mark.parametrize('name', ['default', 'tiny', 'crossing', 'iefpcm', 'nh2',
                                  'ssvpe', 'lpb', 'pv', 'mix'])
def test_native(name):
    verify(name, gpu=True)


@pytest.mark.parametrize('name', ['cpcm-iswig', 'iefpcm-iswig'])
@pytest.mark.parametrize('mode', list(ri.MODES))
def test_ri_complete_table(name, mode):
    check_case(name, mode, gpu=True)
