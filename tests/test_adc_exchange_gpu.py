"""Exact four-virtual ladders through AO exchange on ordered hole-pair densities."""
import numpy as np
import pytest
from pyscf import ao2mo, gto

cp = pytest.importorskip('cupy')
from benchmarks.adc_ops import reference, solver  # noqa: E402
from electrolites import _adc_df, fastmp2  # noqa: E402
from electrolites._adc_exchange import Exchange  # noqa: E402


@pytest.fixture(scope='module', autouse=True)
def device():
    try:
        if cp.cuda.runtime.getDeviceCount():
            return
    except cp.cuda.runtime.CUDARuntimeError:
        pass
    pytest.skip('CUDA device required')


@pytest.mark.parametrize('basis', ['sto-3g', 'cc-pvdz', 'cc-pvtz'])
@pytest.mark.parametrize('spins', [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_exchange_ordered_pairs(basis, spins):
    mol = gto.M(atom='O 0 0 0; H .1 .7 .6; H .3 -.7 .53', basis=basis, verbose=0)
    rng = np.random.default_rng(152)
    coeff = [np.linalg.qr(rng.normal(size=(mol.nao, n)))[0] for n in (4, 6)]
    a, b = (coeff[s] for s in spins)
    na, nb = a.shape[1], b.shape[1]
    tau = rng.normal(size=(2, 3, na, nb))
    eri = ao2mo.general(mol, (a, a, b, b), compact=False).reshape(na, na, nb, nb)
    exact = np.einsum('acbd,ijcd->ijab', eri, tau)
    exchange = Exchange(mol, *map(cp.asarray, coeff))
    vv = tuple(exchange.spin(s) for s in spins)
    result = _adc_df.contract_ladder(None, cp.asarray(tau), vv)
    assert isinstance(result, cp.ndarray)
    np.testing.assert_allclose(cp.asnumpy(result), exact, rtol=0., atol=1.e-9)
    # A second call reuses only the optimizer and must depend on its own amplitudes.
    opt = exchange.opt
    again = exchange.ladder(-cp.asarray(tau), *spins)
    assert exchange.opt is opt
    np.testing.assert_allclose(cp.asnumpy(again), -exact, rtol=0., atol=1.e-9)


@pytest.mark.parametrize('charge', [0, 1])
@pytest.mark.parametrize('core', [(), (0, 1)])
def test_no_dense_four_virtual(charge, core, monkeypatch):
    mf = reference(charge)
    old, ladder = fastmp2.get_int4c2e_ovpq, Exchange.ladder
    sizes, spins = [], []

    def check(mol, *args, **kwargs):
        sizes.append(tuple(x.shape[1] for x in args[:4]))
        return old(mol, *args, **kwargs)

    def trace(self, tau, left, right):
        spins.append((left, right))
        return ladder(self, tau, left, right)

    monkeypatch.setattr(fastmp2, 'get_int4c2e_ovpq', check)
    monkeypatch.setattr(Exchange, 'ladder', trace)
    a = solver(mf, gpu=True, core=core, frozen=(2, 3))
    assert a._adc_es.t2[1] is not None
    assert len(sizes) == (4 if charge else 3)
    assert sorted(spins) == ([(0, 0), (0, 1), (1, 1)] if charge else [(0, 0)])


def test_no_exchange_for_approximate_or_fitted(monkeypatch):
    def forbidden(*args):
        raise AssertionError('unexpected exact ladder')

    monkeypatch.setattr(Exchange, 'ladder', forbidden)
    for charge in (0, 1):
        mf = reference(charge)
        for opts in ({'approx_trans_moments': True}, {'compute_properties': False}, {'fit': True}):
            solver(mf, gpu=True, **opts)
