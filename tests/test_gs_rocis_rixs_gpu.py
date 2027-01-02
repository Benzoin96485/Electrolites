"""A100/CPU check of RIXS from ROCIS on reference CSFs, with SOC at an L edge."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import csf_rohf, gs_rocis_rixs

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('csf,charge,win', [('+-', 0, (2, 4, 5, 8, 7, 11)),
                                            ('++-', 1, (2, 4, 5, 8, 6, 10))])
def test_gpu(csf, charge, win):
    from gpu4pyscf import scf as gpu_scf
    mol = gto.M(atom='Si 0 0 0; H 0 1.1 1.05; H 0 -1.1 1.05', basis='6-31g', charge=charge,
                spin=len(csf), verbose=0)
    out = []
    for module, device in ((scf, 'cpu'), (gpu_scf, 'gpu')):
        mf = module.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
        ref = csf_rohf.scf(mf, csf, conv_tol_grad=1.e-7)
        out.append(gs_rocis_rixs.analyze(mf, ref, win, higher=10, soc_scale=1., somf_device=device,
                                         complete_multiplets=True))
    a, b = out
    assert (a['backend'], b['backend']) == ('cpu', 'gpu')
    assert np.max(abs(a['energies']-b['energies'])) < 2.e-7
    for key in ('intermediate', 'inelastic', 'mo_occ'):
        np.testing.assert_array_equal(a[key], b[key])
    assert a['core_level'] == b['core_level']
    edge = (a['energies'][a['intermediate'][0]]-a['energies'][0])*27.2114
    x, y = np.linspace(edge-1., edge+15., 41), np.linspace(-1., 20., 43)
    opts = dict(gamma_ev={'L2': .6, 'L3': .3}, fwhm_ev=.3, elastic=True, mix_widths=True)
    cpu, gpu = (gs_rocis_rixs.spectrum(r, x, y, **opts) for r in out)
    replay = gs_rocis_rixs.spectrum(b, x, y, device='cpu', **opts)
    assert (gpu['backend'], replay['backend']) == ('gpu', 'cpu')
    peak = cpu['total'].max()
    for key in ('total', 'direct', 'interference'):
        assert type(gpu[key]) is np.ndarray
        assert np.max(abs(gpu[key]-cpu[key])) < 1.e-5*peak
        assert np.max(abs(gpu[key]-replay[key])) < 1.e-11*peak
