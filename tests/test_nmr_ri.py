"""Fitted London response in vacuum and solution, and orbital conservation."""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import nmr_ri
from benchmarks.nmr_ri import POINT, nmr
from electrolites import mp2_shielding
from electrolites.ncs import ncs
from electrolites._population import host
from tests.test_ump2_ri_shielding import (AXIS, B2PLYP, FittedEnergy, LDA, RSX,
                                          SPIN, TPSS, operators, solve)


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('cavity', ['vacuum', 'gaussian'])
def test_current(only, spin, cavity):
    # Complete unsymmetric tensor from the real-space current, with the
    # surface potential recomputed at every complex SCF iteration.
    result = nmr_ri.check(only, spin, cavity)
    assert result['error'] < 1.5e-5
    x = np.asarray(result['reference'])
    assert abs(x-x.T).max() > 1.e-3


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('spin,xc', [(1, B2PLYP), (0, RSX), (1, TPSS), (0, LDA),
                                     (1, 'camb3lyp'), (1, 'pbe')])
def test_ks_finite_fields(only, spin, xc):
    mf = solve(only, xc, spin)
    ref = FittedEnergy(mf)
    pt = mf.mol.atom_coord(1)
    op = operators(mf.mol, 'giao', AXIS, pt, np.zeros(3), 2.5, 4, False)

    def moment(step):
        d = ref.density(step*AXIS).sum(0)
        return nmr.PPM*np.trace(d @ op(None, step)).real/step**2

    x = nmr.shielding(mf, atoms=[1], magnetization=2.5, tol=1.e-11)
    target = (4*moment(.001)-moment(.002))/3
    assert abs(AXIS @ x['total'][0] @ SPIN-target) < 4.e-5


def parts(mf, spin):
    pcm = getattr(mf, 'with_solvent', None)
    if pcm is not None:
        q = pcm._intermediates['q_sym'].copy()
    opts = dict(atoms=[2, 0, 1], magnetization={0: 'charge', 1: 2.5})
    x = nmr.shielding(mf, **opts)
    assert_allclose(x['magnetization_exponents'], [0., 0., 2.5])
    probe = nmr.nics(mf, range(3), heights=[-.3, 0., .7], magnetization={0: 1., 2: 3.5})
    assert_allclose(probe['magnetization_exponents'], [1., 0., 3.5])
    coords = np.vstack((x['coords'], probe['coords']))
    ref = np.vstack((x['total'], -probe['tensor']))
    origin = np.array([1., 2., 3.])
    opts = dict(points=coords, magnetization={2: 2.5, 3: 1., 5: 3.5})
    direct = nmr.shielding(mf, **opts)
    canonical = nmr.orbital_shielding(mf, **opts, origin=origin)
    natural = ncs(mf, **opts, origin=-origin)
    assert_allclose(direct['total'], ref, atol=1.e-7, rtol=0.)
    assert_allclose(canonical['magnetization_exponents'], natural.magnetization_exponents)
    for key, axes in [('pairs', (-4, -3)), ('total', -3)]:
        total = canonical[key].sum(axis=axes)
        if spin:
            total = total.sum(axis=0)
        assert_allclose(total, ref, atol=2.e-7, rtol=0.)
    for total in (natural.total, natural.induced+natural.unperturbed,
                  natural.lewis()+natural.non_lewis()):
        assert_allclose(total, ref, atol=2.e-7, rtol=0.)
    if pcm is not None:
        assert_allclose(host(pcm._intermediates['q_sym']), host(q), atol=0., rtol=0.)
    return x, probe


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('spin', [0, 1])
@pytest.mark.parametrize('cavity', ['vacuum', 'gaussian'])
def test_orbitals(only, spin, cavity):
    parts(nmr_ri.solve(only, spin, cavity), spin)


@pytest.mark.parametrize('only', [False, True])
@pytest.mark.parametrize('spin,xc', [(0, RSX), (1, 'camb3lyp'), (1, TPSS)])
def test_ks_orbitals(only, spin, xc):
    parts(solve(only, xc, spin), spin)


@pytest.mark.parametrize('only', [False, True])
def test_finite_charge_and_point_limit(only):
    mf = solve(only, spin=0, basis='6-31g', nucmod={1: 'gaussian'})
    kw = dict(atoms=[1, 2, 0], magnetization={0: 'charge', 1: 1.7})
    x = nmr.shielding(mf, **kw)
    ref = mp2_shielding.kernel(mf, auxbasis='def2-svp-ri', **kw)
    assert x['magnetization_exponents'][2] > 0.
    assert_allclose(x['total'], ref['scf'], atol=1.e-6, rtol=0.)
    a, b = (nmr.shielding(mf, magnetization=w) for w in ('point', 1.e16))
    assert_allclose(a['total'], b['total'], atol=1.e-8, rtol=0.)
    with mf.mol.with_rinv_zeta(1.8):
        c = nmr.shielding(mf)
        assert_allclose(a['total'], c['total'], atol=1.e-8, rtol=0.)


@pytest.mark.parametrize('kwargs', [
    dict(atoms=[True]), dict(atoms=[1.3]), dict(magnetization='bad'),
    dict(magnetization=-2.), dict(points=POINT, magnetization={1: 2.}),
    dict(points=POINT, magnetization='charge')])
def test_guards(kwargs):
    mf = solve(True)
    for f in (nmr.shielding, nmr.orbital_shielding, ncs):
        with pytest.raises(ValueError):
            f(mf, **kwargs)
