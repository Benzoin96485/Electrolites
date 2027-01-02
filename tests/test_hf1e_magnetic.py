"""HF1e is stationary for the core, including on fitted UHF wrappers."""
import numpy as np
import pytest
from numpy.testing import assert_allclose
from pyscf import dft, scf

from benchmarks.hf1e_magnetic import check, epr, nmr, system
from electrolites import mp2_magnetic as mag
from electrolites._hf1e import core_only, stationary_fock
from electrolites.ncs import ncs

METHODS = ('exact', 'ri-j', 'ri-jk')


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('width', [0., 2.5])
def test_finite_fields(method, width):
    r = check(method, width=width)
    if method == 'ri-j':
        assert r['usual_fock_gradient'] > 1.e-4
    assert r['gradient'] < 1.e-10
    assert r['sigma'] < 1.e-8
    assert r['soc'] < 1.e-8
    for key in ('dso', 'pso', 'fc', 'sd', 'fc_sd'):
        assert r[key] < 1.e-6


@pytest.mark.parametrize('method', METHODS)
def test_no_two_body_response(monkeypatch, method):
    from electrolites import _london_df, _vcd

    mf = system(method)
    assert core_only(mf)

    def forbidden(*args, **kwargs):
        pytest.fail('HF1e does not rebuild Coulomb or exchange fields')

    for name in ('get_fock', 'get_k', 'get_jk', 'gen_response'):
        monkeypatch.setattr(mf, name, forbidden)
    monkeypatch.setattr(_london_df, 'potential', forbidden)
    monkeypatch.setattr(_vcd, '_jk', forbidden)
    x = nmr.shielding(mf)['total']
    assert_allclose(x[0, 0, 0], 19.457747668, atol=1.e-7)
    assert_allclose(ncs(mf).total, x, atol=1.e-9, rtol=0.)
    c = nmr.orbital_shielding(mf, origin=np.array([.7, .3, -.1]))
    assert_allclose(c['pairs'].sum(axis=(0, 2, 3)), x, atol=1.e-9, rtol=0.)
    assert np.isfinite(nmr.spin_spin(mf)['K']['total']).all()
    assert np.isfinite(epr.g_tensor(mf, 'giao', soc='1e').shift_ppm).all()
    assert np.isfinite(epr.hyperfine_soc(mf, soc='1e').A).all()


@pytest.mark.parametrize('method', METHODS)
def test_no_second_order_pair(method):
    mf = system(method)
    opts = dict(auxbasis='def2-svp-ri')
    x = mag.shielding(mf, **opts)
    assert abs(x['e_corr']) < 1.e-12
    assert_allclose(x['corr'], 0., atol=1.e-10, rtol=0.)
    assert_allclose(x['total'], nmr.shielding(mf)['total'], atol=1.e-9, rtol=0.)
    a = mag.g_tensor(mf, 'giao', soc='1e', **opts)
    b = epr.g_tensor(mf, 'giao', soc='1e')
    assert_allclose(a.shift_ppm, b.shift_ppm, atol=1.e-9, rtol=0.)


@pytest.mark.parametrize('xc', [None, 'pbe'])
def test_iterative_one_electron_scf(xc):
    ref = system('exact')
    if xc:
        mf = dft.UKS(ref.mol, xc=xc)
        mf.grids.atom_grid = (20, 50)
    else:
        mf = scf.uhf.UHF(ref.mol)
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-10)
    assert mf.converged and not core_only(mf)
    f = stationary_fock(mf)
    assert_allclose(f, mf.get_fock(), atol=1.e-11)
    assert abs(f-stationary_fock(ref)).max() > 1.e-3
    x = nmr.shielding(mf)['total']
    delta = abs(x-nmr.shielding(ref)['total']).max()
    if xc:
        assert delta > 1.e-3
    else:
        # For ordinary iterative UHF the virtual J-K and the induced field
        # cancel. Dropping just one of these terms breaks this equivalence.
        assert delta < 2.e-7
