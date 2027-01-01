"""Four-center Hermite integrals and mixed Rys/Hermite transformations."""
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose
from pyscf import ao2mo, gto
import pytest

from benchmarks.eri_angular import blocks

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def device():
    try:
        if cp.cuda.runtime.getDeviceCount():
            return
    except cp.cuda.runtime.CUDARuntimeError:
        pass
    pytest.skip('requires CUDA')


@pytest.mark.parametrize('lmax,minimum,count', [(3, 0, 55), (4, 8, 68)])
def test_cartesian_classes(lmax, minimum, count):
    r = blocks(lmax, minimum)
    assert r['blocks'] == count
    assert r['maximum'] < 2.e-11


@pytest.mark.parametrize('distance', [.00001, .45, 5.2, 8., 15.])
def test_tile_and_primitive_splitting(distance):
    # Two primitives in each function of a contracted (ff|ff) quartet.
    # This limit forces partial contractions and repeated scatter-add.
    r = blocks(3, 10, limit=768 << 10, distance=distance)
    assert r['maximum'] < 5.e-12


@pytest.mark.parametrize('threshold', ['6', '8'])
@pytest.mark.parametrize('cart,host', [(False, False), (True, True)])
def test_random_transform(monkeypatch, threshold, cart, host):
    from gpu4pyscf.scf import int4c2e
    from electrolites import _eri_md, fastmp2
    m = gto.M(atom='O 0 0 0; H .1 -.4 .87', basis='cc-pvtz', spin=1,
              cart=cart, verbose=0)
    opt = int4c2e._VHFOpt(m, 'int2e').build(1.e-13, group_size=16)
    rng = np.random.default_rng(12332)
    c = [rng.normal(size=(m.nao, k))*.1 for k in (4, 6, 3, 2)]
    ref = ao2mo.general(m, c, compact=False).reshape(4, 6, 3, 2)
    monkeypatch.setenv('FASTMP2_MD_MIN_L', threshold)
    monkeypatch.setenv('FASTMP2_BATCH', '3')
    if host:
        monkeypatch.setenv('FASTMP2_HOST', '1')
    else:
        monkeypatch.delenv('FASTMP2_HOST', raising=False)
    seen = set()
    original = _eri_md.Coulomb.fill

    def checked(self, out, *args):
        seen.add(sum(self.sp.angular[s] for s in args))
        original(self, out, *args)

    monkeypatch.setattr(_eri_md.Coulomb, 'fill', checked)
    runtime = cp.cuda.runtime
    old = runtime.deviceGetLimit(runtime.cudaLimitStackSize)
    val = fastmp2.get_int4c2e_ovpq(m, *c, vhfopt=opt)
    assert isinstance(val, np.ndarray if host else cp.ndarray)
    assert runtime.deviceGetLimit(runtime.cudaLimitStackSize) == old
    assert min(seen) == int(threshold) and max(seen) == 12
    assert_allclose(cp.asnumpy(val), ref, atol=2.e-11, rtol=0.)


def test_g_shell_and_device_output(monkeypatch):
    from electrolites import fastmp2
    m = gto.M(atom='O .2 0 .1', basis='cc-pvqz', spin=2, verbose=0)
    rng = np.random.default_rng(324)
    coeff = [rng.normal(size=(m.nao, k))*.12 for k in (2, 4)]
    ref = ao2mo.general(m, coeff*2, compact=False).reshape(2, 4, 2, 4)
    monkeypatch.delenv('FASTMP2_HOST', raising=False)
    for limit in ['6', '8']:
        monkeypatch.setenv('FASTMP2_MD_MIN_L', limit)
        val = fastmp2.get_int4c2e_ovov(m, *coeff)
        assert isinstance(val, cp.ndarray)
        assert_allclose(val.get(), ref, atol=2.e-11, rtol=0.)


def test_bad_mode_and_legacy(monkeypatch):
    from electrolites import fastmp2
    m = gto.M(atom='He 0 0 0', basis='cc-pvdz', verbose=0)
    u = np.eye(m.nao)
    monkeypatch.setenv('FASTMP2_MD_MIN_L', 'abc')
    with pytest.raises(ValueError, match='FASTMP2_MD_MIN_L'):
        fastmp2.get_int4c2e_ovov(m, u, u)
    ref = m.intor('int2e')
    with patch('electrolites._eri_md.Coulomb.fill', side_effect=AssertionError):
        monkeypatch.setenv('FASTMP2_MD_MIN_L', 'off')
        out = fastmp2.get_int4c2e_ovov(m, u, u)
        assert_allclose(cp.asnumpy(out).reshape(ref.shape), ref, atol=1.e-11)
    # He/cc-pVDZ alone has no d shells. Use a d quartet to exercise
    # both fallback guards, stopping before the expensive stock launch.
    m = gto.M(atom='He 0 0 0', basis={'He': [[2, [1., 1.]]]}, verbose=0)
    u = np.eye(m.nao)
    with patch('gpu4pyscf.scf.int4c2e.loop_int4c2e_general',
               side_effect=RuntimeError('called stock generator')):
        with pytest.raises(RuntimeError, match='called stock generator'):
            fastmp2.get_int4c2e_ovov(m, u, u)
        monkeypatch.setenv('FASTMP2_MD_MIN_L', '6')
        with patch('electrolites.gpu4pyscf_version', return_value='unknown'):
            with pytest.raises(RuntimeError, match='called stock generator'):
                fastmp2.get_int4c2e_ovov(m, u, u)
