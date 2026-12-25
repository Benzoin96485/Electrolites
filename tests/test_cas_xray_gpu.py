"""GPU path of electrolites.cas_xray against the CPU."""
import numpy as np
import pytest
from pyscf import gto, scf

cupy = pytest.importorskip('cupy')
try:
    if not cupy.cuda.runtime.getDeviceCount():
        raise RuntimeError
except Exception:
    pytest.skip('no GPU', allow_module_level=True)

from electrolites import cas_xray  # noqa: E402


@pytest.mark.parametrize('space', ['cvs', 'cas'])
def test_gpu_matches_cpu(space):
    mol = gto.M(atom='P 0 0 0; H 0 1.041 .965; H .07 -1.05 .962', spin=1, basis='6-31g',
                verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    out = []
    for backend, ref in (('cpu', mf), ('gpu', mf.to_gpu())):
        m = cas_xray.states(ref, (2, 3, 4), (7, 8, 9), 3, {.5: None, 1.5: None}, space=space,
                            mo_coeff=mf.mo_coeff, backend=backend)
        r = cas_xray.couple(m, temperature=300., somf_device=backend)
        assert r['backend'] == backend
        x = np.linspace(130., 145., 31)
        s = cas_xray.rixs(r, x, np.linspace(-1., 20., 22), fwhm_ev=.4, elastic=True)
        assert s['backend'] == backend
        out.append((r['total_energies'], cas_xray.spectrum(r, x), s['total'], s['direct'],
                    cas_xray.spectrum(cas_xray.emission(r), x)))
    for a, b in zip(*out):
        assert abs(a-b).max() < 1e-8*max(1e-12, abs(a).max())
