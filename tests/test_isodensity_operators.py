"""Independent matrix-element and reciprocity checks of Gaussian layers."""
import numpy as np
import pytest

from electrolites import moist
from electrolites._isodensity_operators import Layers


@pytest.mark.parametrize('kappa', [0., .37])
def test_layers(kappa):
    n, m = 23, 5
    rng = np.random.default_rng(893)
    surface = dict(grid_coords=rng.normal(size=(n, 3)), norm_vec=rng.normal(size=(n, 3)),
                   mean_curvature=rng.normal(size=n), area=rng.uniform(.1, 1., n),
                   charge_exp=rng.uniform(.1, 4., n), switch_fun=rng.uniform(.1, 1., n))
    surface['grid_coords'][1] = surface['grid_coords'][0]
    surface['grid_coords'][2] = surface['grid_coords'][0]+1.e-4
    fields = dict(coords='grid_coords', normals='norm_vec', switch='switch_fun',
                  area='area', exponent='charge_exp', curvature='mean_curvature')
    jac = {key: .1*rng.normal(size=surface[name].shape+(m,)) for key, name in fields.items()}
    a, b, c, d, y = rng.normal(size=(5, n))
    terms = {'S': [(a, b)], 'W': [(c, d)], 'D': [(b, d)]} if not kappa else {
        'Y': [(a, b)], 'Wk': [(c, d)]}
    layer = Layers(surface, jac, terms, moist.operators(np, surface, kappa)[1], 100., kappa or None)
    v = rng.normal(size=m)

    def value(t):
        s = {name: surface[name]+t*(jac[key] @ v) for key, name in fields.items()}
        single, double = moist.operators(np, s, kappa)
        w = double*s['area']
        g = [op @ y for op in (single, double, w, single.T, double.T, w.T)]
        e = a @ single @ b+c @ w @ d+(b @ double @ d if not kappa else 0.)
        return np.r_[*g, e]

    exact = np.concatenate([f(y, tr) @ v for tr in (False, True)
                            for f in (layer.S, layer.D, layer.W)])
    step = .0004
    p, q, pp, qq = (value(step*k) for k in (1., -1., 2., -2.))
    d1 = (8.*(p-q)-pp+qq)/(12.*step)
    d2 = (16.*(p+q)-pp-qq-30.*value(0.))/(12.*step**2)
    np.testing.assert_allclose(exact, d1[:-1], rtol=1.e-8, atol=1.e-8)
    assert abs(v @ layer.hessian @ v-d2[-1]) < 1.e-5
