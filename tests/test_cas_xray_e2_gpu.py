"""A100 path, including the photon tensor metric, versus CPU moments and maps."""
import numpy as np
import pytest
from pyscf import gto, scf

cupy = pytest.importorskip('cupy')
try:
    if not cupy.cuda.runtime.getDeviceCount():
        raise RuntimeError
except Exception:
    pytest.skip('no GPU', allow_module_level=True)

from electrolites import cas_xray as cx  # noqa: E402


@pytest.mark.parametrize('space', ['ras', 'cas'])
def test_gpu_electric(space):
    mol = gto.M(atom='P 0 0 0; H .04 1.041 .965; H .07 -1.05 .962', spin=1, basis='6-31g',
                verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1.e-12)
    n = ([0., 0., 1.], [1., 0., 0.])
    pol = (np.array([1., 1j, 0.])/np.sqrt(2.), None)
    x = np.linspace(125., 145., 31)
    out = []
    for device, ref in (('cpu', mf), ('gpu', mf.to_gpu())):
        m = cx.states(ref, (2, 3, 4), (7, 8, 9), 3, {.5: None, 1.5: None}, space=space,
                      mo_coeff=mf.mo_coeff, backend=device)
        r = cx.couple(m, quadrupole=True, velocity=True, temperature=300.,
                      somf_device=device, origin='edge')
        assert r['backend'] == device
        values = []
        for sticks in (r, cx.polarized(r, n[0], pol[0]), cx.emission(r)):
            for gauge in ('length', 'velocity'):
                values.append(cx.spectrum(sticks, x, gauge=gauge, model='quadrupole'))
        for kind, geom in (('E2', {}), (('E2', 'E1'), dict(directions=n)),
                           ('E1+E2', dict(directions=n, polarization=pol, powder=True))):
            maps = cx.rixs(r, x, np.linspace(-1., 16., 16), operators=kind,
                           fwhm_ev=.4, elastic=True, mix_widths=True, **geom)
            assert maps['backend'] == device
            values.extend((maps['total'], maps['direct']))
        out.append(values)
    for a, b in zip(*out):
        assert a.max() > 0.
        assert abs(a-b).max() < 5.e-7*a.max()
