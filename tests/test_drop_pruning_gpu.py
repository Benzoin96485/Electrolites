"""Device energies and forces for pruned fixed and moving contours."""
import pytest

from electrolites import moist, pressure
from test_drop_pruning import CONFIG, _molecule
from test_drop_pruning_orca import check_case

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)


def test_conversion():
    from pyscf import scf
    mf = moist.attach(scf.RHF(_molecule()), lebedev_order=17, **CONFIG)
    wet = pressure.attach(mf, pv=2.)
    device = wet.to_gpu()
    assert device.with_solvent._xp is cp
    for obj in (device, device.to_cpu()):
        assert obj.with_solvent.settings() == wet.with_solvent.settings()
        assert obj.with_pressure.wleb_prune == CONFIG['wleb_prune']


@pytest.mark.parametrize('name', ['dense-974', 'fast', 'veryfast', 'mix', 'isodensity-5',
                                  'nh2', 'slic', 'iso-590'])
def test_pruned_gradient(name):
    check_case(name, gpu=True)
