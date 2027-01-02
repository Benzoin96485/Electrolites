"""Compare relaxed EDA stages from host and device SCFs."""
import numpy as np
import pytest

from benchmarks.eda_motion import case, solve
from electrolites import eda_boundary_motion, eda_motion

cp = pytest.importorskip('cupy')
try:
    available = cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:
    available = 0
if not available:
    pytest.skip('CUDA required', allow_module_level=True)
pytest.importorskip('gpu4pyscf')


@pytest.mark.parametrize('label,xc,counterpoise', [
    ('complex', None, True), ('chain', None, False), ('radical', None, True),
    ('lih', None, False), ('complex', 'pbe', False), ('complex', 'pbe', True),
    ('radical', 'pbe', True),
    ('nah', None, True), ('nah', 'pbe', True), ('na2', None, True),
    ('au', None, False), ('au', None, True), ('ag', None, True),
])
def test_device(label, xc, counterpoise):
    mol, frags, kw = case(label)
    v = np.random.default_rng(502).normal(size=(2, mol.natm, 3))

    def run(gpu):
        aux = 'def2-universal-jkfit' if label in ('au', 'ag') else None
        mf, r = solve(mol, frags, counterpoise, kw, xc=xc, gpu=gpu, auxbasis=aux)
        if gpu:
            assert isinstance(mf.mo_coeff, cp.ndarray)
        modes = cp.asarray(v) if gpu else v
        s = eda_motion.response(mf, r, modes)
        f = s.project([.1, .3, .8, .95], bond=(0, 1), fractional=True, channel='spin')
        g = eda_boundary_motion.kernel(mf, r, (0, 1), modes, max_groups=2)
        return f, g

    host, device = run(False), run(True)
    for a, b in zip(host[1].groups, device[1].groups, strict=True):
        assert (a.channel, a.indices) == (b.channel, b.indices)
        np.testing.assert_allclose(a.weight_derivative, b.weight_derivative,
                                   rtol=0., atol=2.e-6 if xc else 2.e-7)
        np.testing.assert_allclose(a.profile.derivative.charge, b.profile.derivative.charge,
                                   rtol=0., atol=2.e-6 if xc else 2.e-7)
    for x, y in zip(host, device, strict=True):
        for stage in (('total', 'pauli', 'orbital') if hasattr(x, 'total')
                      else ('deformation', 'pauli', 'orbital')):
            a, b = getattr(x, stage), getattr(y, stage)
            for key in ('density', 'charge', 'first_moment', 'electrons'):
                np.testing.assert_allclose(getattr(a.derivative, key), getattr(b.derivative, key),
                                           rtol=0., atol=2.e-6 if xc else 2.e-7)
            np.testing.assert_allclose(a.distance_derivative, b.distance_derivative,
                                       rtol=0., atol=2.e-6 if xc else 2.e-7)
