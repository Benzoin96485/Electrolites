"""Near-coincident Gaussian products, signed omega and packed MO transforms."""
import numpy as np
import pytest
from pyscf import ao2mo, gto

from benchmarks.eri_sp import pair_case, primitive, transform

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module', autouse=True)
def device():
    try:
        if cp.cuda.runtime.getDeviceCount():
            return
    except cp.cuda.runtime.CUDARuntimeError:
        pass
    pytest.skip('CUDA device required')


@pytest.mark.parametrize('delta', [0., .0001, .0006, .0012, .0014, .002, .2, 2., 8.])
@pytest.mark.parametrize('omega', [0., .4, -.4])
def test_sp_blocks(delta, omega):
    mol = pair_case(delta)[0]
    val = transform(mol, omega)
    with mol.with_range_coulomb(omega):
        ref = mol.intor('int2e')
    np.testing.assert_allclose(val[1:5, 5, 0, 5], primitive(delta, omega), atol=1.e-13, rtol=0.)
    np.testing.assert_allclose(val, ref, atol=2.e-11, rtol=0.)
    for perm in ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)):
        np.testing.assert_allclose(val, val.transpose(*perm), rtol=0., atol=3.e-12)


@pytest.mark.parametrize('cart', [True, False])
def test_contracted_ao(cart):
    from gpu4pyscf.scf import int4c2e
    from electrolites import fastmp2

    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='cc-pvdz', cart=cart, verbose=0)
    unit = cp.eye(mol.nao)
    ref = mol.intor('int2e')
    opt = int4c2e._VHFOpt(mol, 'int2e').build(1.e-13, group_size=6)
    val = fastmp2.get_int4c2e_ovpq(mol, unit, unit, unit, unit, vhfopt=opt)
    np.testing.assert_allclose(cp.asnumpy(val), ref, atol=4.e-12, rtol=0.)


@pytest.mark.parametrize('omega', [0., .35, -.35])
@pytest.mark.parametrize('host', [True, False])
def test_signed_transform_and_nested_context(monkeypatch, omega, host):
    from electrolites import fastmp2

    if host:
        monkeypatch.setenv('FASTMP2_HOST', '1')
    else:
        monkeypatch.delenv('FASTMP2_HOST', raising=False)
    monkeypatch.setenv('FASTMP2_BATCH', '2')
    mol = gto.M(atom='O 0 0 0; H .20 .76 .42; H 0 -.76 .53', basis='6-31g*', verbose=0)
    rng = np.random.default_rng(217)
    c = [rng.normal(size=(mol.nao, n))*.18 for n in (3, 5, 4, 2)]
    with mol.with_range_coulomb(omega):
        ref = ao2mo.general(mol, c, compact=False).reshape(3, 5, 4, 2)
        same = ao2mo.general(mol, c[:2]*2, compact=False).reshape(3, 5, 3, 5)
        val = fastmp2.get_int4c2e_ovpq(mol, *c)
        assert mol.omega == omega
        assert isinstance(val, np.ndarray if host else cp.ndarray)
        np.testing.assert_allclose(cp.asnumpy(val), ref, atol=4.e-11, rtol=0.)
    with mol.with_range_coulomb(.7):
        y = fastmp2.get_int4c2e_ovov(mol, *map(cp.asarray, c[:2]), omega=omega)
        assert mol.omega == .7
        assert y.shape == ((15, 15) if host else (3, 5, 3, 5))
        np.testing.assert_allclose(cp.asnumpy(y).reshape(same.shape), same, atol=4.e-11, rtol=0.)
    assert mol.omega == 0.


def test_blocked_range_and_aborted_call():
    from electrolites import fastmp2

    mol = pair_case()[0]
    rng = np.random.default_rng(9)
    c = [rng.normal(size=(6, n)) for n in (11, 6, 2, 1)]
    with mol.with_range_coulomb(-.8):
        ref = ao2mo.general(mol, c, compact=False).reshape(11, 6, 2, 1)
        out = fastmp2.get_int4c2e_ovpq(mol, *c)
        np.testing.assert_allclose(cp.asnumpy(out), ref, atol=5.e-11, rtol=0.)
        with pytest.raises(ValueError, match='finite'):
            fastmp2.get_int4c2e_ovpq(mol, *c, omega=np.nan)
        assert mol.omega == -.8
