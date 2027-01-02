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


def test_fixed_grid_uses_original_molecule(monkeypatch):
    from gpu4pyscf.grad import rhf
    from electrolites import _mgga_h1

    mf = bench.solve('tpssh-pcm', gpu=True)
    m, opt = mf.mol, mf._numint.gdftopt
    ecp = m._ecpbas.copy()
    old_hcore, old_grid = rhf.get_grad_hcore, _mgga_h1.fixed_grid
    copies, calls = [], []

    def core(grad, *args, **kwargs):
        bare = grad.base.mol
        assert bare is not m and not len(bare._ecpbas)
        assert not np.shares_memory(bare._atm, m._atm)
        copies.append(bare)
        return old_hcore(grad, *args, **kwargs)

    def grid(obj, *args, **kwargs):
        assert obj.mol is m and obj._numint.gdftopt is opt
        assert kwargs['h1'] is not None
        calls.append(obj.mol)
        return old_grid(obj, *args, **kwargs)

    monkeypatch.setattr(rhf, 'get_grad_hcore', core)
    monkeypatch.setattr(_mgga_h1, 'fixed_grid', grid)
    a, b = [vib.ir_tensors(mf, grid_response=False) for _ in range(2)]
    assert len(copies) == len(calls) == 2 and copies[0] is not copies[1]
    assert_allclose(a['apt'], b['apt'], atol=1.e-9, rtol=0.)
    np.testing.assert_array_equal(m._ecpbas, ecp)
    assert mf.mol is m and mf._numint.gdftopt is opt


def test_fixed_grid_default_core():
    from gpu4pyscf.grad.rhf import get_grad_hcore
    from benchmarks import raman_rij
    from electrolites import _mgga_h1

    mf = raman_rij.solve('tpssh', gpu=True, only=None).undo_solvent()
    original = _mgga_h1.fixed_grid(mf)
    buf = get_grad_hcore(mf.Gradients())
    supplied = _mgga_h1.fixed_grid(mf, h1=buf)
    assert supplied is buf
    cp.testing.assert_allclose(supplied, original, atol=1.e-10, rtol=0.)
