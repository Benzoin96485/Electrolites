"""GPU half transformations must preserve the incoming CUDA stack limit."""
import numpy as np
import pytest
from pyscf import ao2mo, gto

cp = pytest.importorskip('cupy')


@pytest.fixture(scope='module')
def runtime():
    try:
        if cp.cuda.runtime.getDeviceCount():
            return cp.cuda.runtime
    except cp.cuda.runtime.CUDARuntimeError:
        pass
    pytest.skip('CUDA device required')


@pytest.mark.parametrize('host', [False, True])
def test_angular_stack(runtime, monkeypatch, host):
    from electrolites import fastmp2

    mol = gto.M(atom='O 0 0 0', basis='cc-pvtz', spin=2, verbose=0)
    rng = np.random.default_rng(1003)
    coeff = tuple(rng.normal(size=(mol.nao, n))*.1 for n in (3, 5, 4, 2))
    ref = ao2mo.kernel(mol, coeff, compact=False).reshape(3, 5, 4, 2)
    if host:
        monkeypatch.setenv('FASTMP2_HOST', '1')
    else:
        monkeypatch.delenv('FASTMP2_HOST', raising=False)
    size = runtime.cudaLimitStackSize
    old = runtime.deviceGetLimit(size)
    try:
        runtime.deviceSetLimit(size, 2048)
        baseline = runtime.deviceGetLimit(size)
        y = fastmp2.get_int4c2e_ovpq(mol, *(cp.asarray(x) for x in coeff))
        assert runtime.deviceGetLimit(size) == baseline
        assert isinstance(y, np.ndarray if host else cp.ndarray)
        np.testing.assert_allclose(cp.asnumpy(y), ref, atol=5.e-12, rtol=0.)
    finally:
        runtime.deviceSetLimit(size, old)


def test_stack_on_exception(runtime, monkeypatch):
    from electrolites import fastmp2

    size = runtime.cudaLimitStackSize
    original = runtime.deviceGetLimit(size)

    def interrupted(*args):
        runtime.deviceSetLimit(size, original+1024)
        raise ValueError('interrupted transformation')

    monkeypatch.setattr(fastmp2, '_transform', interrupted)
    with pytest.raises(ValueError, match='interrupted'):
        fastmp2.get_int4c2e_ovov(None, None, None)
    assert runtime.deviceGetLimit(size) == original
