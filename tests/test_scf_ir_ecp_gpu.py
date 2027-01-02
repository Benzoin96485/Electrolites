"""SCF infrared on device scalar-ECP references."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import scf_ir_ecp as bench
from electrolites import vibrations as vib

cp = pytest.importorskip('cupy')
try:
    if not cp.is_available():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('name, moving', [
    ('rhf', True), ('uhf-pcm', True), ('pbe0', True),
    ('cam-pcm', True), ('tpssh-pcm', True), ('tpssh-pcm', False)])
def test_ecp_device(name, moving):
    cpu = bench.solve(name)
    mf = bench.solve(name, gpu=True, seed=cp.asarray(cpu.make_rdm1()))
    grids = getattr(mf, 'cphf_grids', None)
    dm = mf.make_rdm1().copy()
    ref = vib.ir(cpu, atom_pairs=True, grid_response=moving)
    data = vib.ir(mf, atom_pairs=True, grid_response=moving)
    ext = vib.ir(mf, cp.asarray(ref['hessian']), atom_pairs=True, grid_response=moving)
    cp.testing.assert_array_equal(mf.make_rdm1(), dm)
    assert getattr(mf, 'cphf_grids', None) is grids
    assert_allclose(data['hessian'], ref['hessian'], atol=3.e-6, rtol=0.)
    for r in (data, ext):
        assert r['backend'] == 'gpu' and 'ecp_path' not in r
        for key in ('apt', 'dipole'):
            assert_allclose(r[key], ref[key], atol=3.e-6, rtol=0.)
        assert_allclose(r['frequency'], ref['frequency'], atol=.03, rtol=1.e-6)
        assert_allclose(r['ir_intensity'], ref['ir_intensity'], atol=.006, rtol=1.e-5)
    assert_allclose(ext['ir_intensity_pair'], ref['ir_intensity_pair'], atol=.005, rtol=1.e-5)


@pytest.mark.parametrize('deuterium', [True, False])
def test_legacy_mode_masses(deuterium):
    from electrolites import ir_uks

    mf = bench.solve('rhf')
    m = mf.mol
    if deuterium:
        m.nucprop = {2: {'mass': 2.0141}}
    mass = [22.98976928, 2.0141 if deuterium else 1.008, 1.008]
    data = vib.ir(mf, mass=mass)
    w, c = ir_uks._modes(m, data['hessian'])
    assert_allclose(w, data['all_frequencies'], atol=1.e-7, rtol=1.e-6)
    polar = np.einsum('max,axy->my', c.T.reshape(-1, m.natm, 3), data['apt'])
    assert_allclose(abs(polar[data['mode_index']]), abs(data['polar']), atol=1.e-8, rtol=0.)
