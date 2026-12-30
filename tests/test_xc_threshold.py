"""The low-density cutoff is fixed before the SCF, without editing Libxc defaults."""
import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.dft import libxc

from electrolites.xc_threshold import density_threshold


def _density(kind, spin):
    n = {'MGGA': 5, 'GGA': 4, 'LDA': 1}[kind]
    rho = np.array([.52, .48])[:, None, None]*np.array([2.e-11, 3.e-9, 1.e-6, 1.e-4, .01])
    rho = rho*np.array([1., .05, .12, .08, .4])[:n, None]
    if n == 1:
        rho = rho[:, 0]
    return rho if spin else rho.sum(axis=0)


@pytest.mark.parametrize('xc', ['tpss', 'tpssh', 'pbe0', 'lda'])
@pytest.mark.parametrize('spin', [0, 1])
def test_consistent_density_threshold(xc, spin):
    mol = gto.M(atom='H 0 0 0; H 0 0 1', verbose=0)
    ref = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
    kind = ref._numint._xc_type(xc)
    rho = _density(kind, spin)
    order = 4 if libxc.test_deriv_order(xc, 4) else 3

    def evaluate(mf):
        return mf._numint.eval_xc_eff(mf.xc, rho, xctype=kind, spin=spin, deriv=order)

    base = evaluate(ref)
    with density_threshold(2.e-5) as prepare:
        mf = prepare(ref)
        assert mf.xc != ref.xc and mf.grids is not ref.grids and mf._numint is not ref._numint
        assert prepare(ref).xc == mf.xc
        assert libxc.hybrid_coeff(mf.xc) == libxc.hybrid_coeff(xc)
        for a, b in zip(evaluate(mf), base):
            np.testing.assert_array_equal(a[..., :3], 0.)
            np.testing.assert_allclose(a[..., 3:], b[..., 3:], rtol=1.e-10, atol=1.e-12)
        assert np.all(base[0] != 0.)
        with pytest.raises(ValueError, match='already'):
            prepare(mf)
        with density_threshold(1.e-10) as second:
            assert np.all(evaluate(second(ref))[0][1:] != 0.)
            np.testing.assert_array_equal(evaluate(mf)[0][:3], 0.)
    np.testing.assert_array_equal(evaluate(ref)[0], base[0])
    with pytest.raises(RuntimeError, match='outside'):
        prepare(ref)
    with pytest.raises(KeyError):
        libxc.xc_type(mf.xc)


def test_invalid_and_unsupported():
    for value in [False, True, np.inf, np.nan, 0., -1.]:
        with pytest.raises(ValueError, match='threshold'), density_threshold(value):
            pass
    mol = gto.M(atom='He 0 0 0', verbose=0)
    with density_threshold(1.e-11) as prepare:
        with pytest.raises(TypeError):
            prepare(scf.RHF(mol))
        with pytest.raises(NotImplementedError):
            prepare(dft.RKS(mol, xc='cam-b3lyp'))
        with pytest.raises(ValueError, match='before SCF'):
            prepare(dft.RKS(mol, xc='lda').run())



def test_threshold_does_not_hide_slater_or_change_backend():
    from electrolites import _tda_grid, tda_response
    mol = gto.M(atom='He 0 0 0; H 0 0 1.', basis='sto-3g', charge=1, verbose=0)
    with density_threshold(1.e-10) as outer:
        mf = outer(dft.RKS(mol, xc='slater'))
        with density_threshold(1.e-9) as inner, pytest.raises(ValueError, match='already'):
            inner(mf)
        assert _tda_grid._slater(mf)
        mf.grids.level = 0
        mf.run(conv_tol=1.e-12)
        td = mf.TDA().set(nstates=1).run()
        beta = tda_response.hyperpolarizability(td)
        assert np.isfinite(beta).all() and abs(beta[2, 2, 2]) > 1.e-3
    with density_threshold(1.e-10) as prepare:
        with pytest.raises(TypeError, match='molecular'):
            prepare(dft.GKS(mol))
