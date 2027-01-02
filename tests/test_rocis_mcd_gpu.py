"""A100/CPU check of circular dichroism from spin-orbit ROCIS states."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import csf_rohf, gs_rocis_soc, mcd, rocis_soc

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('kind', ['valence', 'edge'])
def test_gpu(kind):
    from gpu4pyscf import scf as gpu_scf
    if kind == 'valence':
        mol = gto.M(atom='B 0 0 0; H 0 0 1.5; H 0 1.6 .2', basis='6-31g', spin=3, verbose=0)
        grid = np.linspace(1., 20., 401)
    else:
        mol = gto.M(atom='Si 0 0 0; H 0 1.1 1.05; H 0 -1.1 1.05', basis='6-31g', charge=1, spin=1,
                    verbose=0)
        grid = np.linspace(100., 130., 401)
    out = []
    for module in (scf, gpu_scf):
        mf = module.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
        kw = dict(higher=10, magnetic=True, somf_device='gpu' if out else 'cpu')
        if kind == 'valence':
            ref = csf_rohf.scf(mf, '++-', conv_tol_grad=1.e-7)
            r = gs_rocis_soc.analyze(mf, ref, 12, **kw)
        else:
            r = rocis_soc.l_edge(mf, (2, 4), 12, **kw)
        assert r['backend'] == ('gpu' if out else 'cpu')
        lines = mcd.analyze(mcd.from_rocis(r), 5., temperature=5., semiclassical=True)
        out.append([mcd.spectrum(lines, grid, gauge=g) for g in ('length', 'semiclassical')])
    for a, b in zip(*out):
        assert np.max(abs(a['mcd'])) > 1.e-6
        for key in ('absorption', 'mcd'):
            assert np.max(abs(a[key]-b[key])) < 1.e-5*np.max(abs(a[key]))+1.e-9
