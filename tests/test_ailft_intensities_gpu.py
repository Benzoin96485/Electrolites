"""Device eigensolver and electric-operator transformations."""
import pytest

from benchmarks.ailft_intensities import atom, solve
from electrolites import ailft_intensities as xas
from test_ailft_intensities import close, random_input, D, Q

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        raise RuntimeError
except RuntimeError:
    pytest.skip('no GPU', allow_module_level=True)


@pytest.mark.parametrize('n', [1, 16, 17])
def test_spinors(n):
    h, g, z = random_input()
    limits = dict(core_holes=1) if n == 16 else {}
    x = xas.absorption(h, g, n, D, z=z, quadrupole=Q, **limits)
    y = xas.absorption(cp.asarray(h), cp.asarray(g), n, cp.asarray(D), z=cp.asarray(z),
                       quadrupole=cp.asarray(Q), backend='gpu', **limits)
    close(x['energies'], y['energies'])
    a = xas.group_lines(xas.polarized(x, [1., 0., 0.]))
    b = xas.group_lines(xas.polarized(y, [1., 0., 0.]))
    close(a['f_electric_length'], b['f_electric_length'])
    close(a['f_quadrupole_length'], b['f_quadrupole_length'], 1.e-16)


@pytest.mark.parametrize('so', [True, False])
def test_ni(so):
    f, y, delta = solve(*atom(), 'gpu', spin_orbit=so)
    assert delta[0] < 2.e-7 and delta[1] < 1.e-8 and delta[2] < 1.e-11
    mf, _, _ = atom()
    x = xas.molecular(mf.mol, f, initial=45, temperature=300.)
    for k, t in y.items():
        close(t['energies'], x[k]['energies'])
        g, v = xas.group_lines(t), xas.group_lines(x[k])
        close(g['energy_ev'], v['energy_ev'], 1.e-8)
        close(g['f_electric_length'], v['f_electric_length'], 1.e-9)
