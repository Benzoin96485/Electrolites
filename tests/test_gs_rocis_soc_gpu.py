"""A100/CPU check of spin-orbit ROCIS on a doublet of three open shells."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites import csf_rohf, gs_rocis_soc

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)


@pytest.mark.parametrize('csf,spin,edge', [('++-', 3, False), ('+-', 2, True)])
def test_gpu(csf, spin, edge):
    from gpu4pyscf import scf as gpu_scf
    atom = ('Si 0 0 0; H 0 1.1 1.05; H 0 -1.1 1.05' if edge else
            'B 0 0 0; H 0 0 1.5; H 0 1.6 .2')
    mol = gto.M(atom=atom, basis='6-31g', spin=spin, verbose=0)
    out = []
    for module in (scf, gpu_scf):
        mf = module.ROHF(mol).run(conv_tol=1.e-12, conv_tol_grad=1.e-8)
        ref = csf_rohf.scf(mf, csf, conv_tol_grad=1.e-7)
        kw = dict(higher=10, magnetic=True, somf_device='gpu' if out else 'cpu')
        out.append(gs_rocis_soc.l_edge(mf, ref, (2, 4), 12, **kw) if edge else
                   gs_rocis_soc.analyze(mf, ref, 12, **kw))
    a, b = out
    assert (a['backend'], b['backend']) == ('cpu', 'gpu')
    for key in ('energies', 'ground_energy', 'spin_free'):
        assert np.max(abs(a[key]-b[key])) < 2.e-7
    grid = np.linspace(a['energy_ev'].min()-1., a['energy_ev'].max()+1., 401)
    x, y = (gs_rocis_soc.spectrum(r, grid) for r in out)
    assert np.max(abs(x-y)) < 2.e-6
    if edge:
        assert np.max(abs(a['core_hole']-b['core_hole'])) < 1.e-7
    else:
        assert np.max(abs(a['magnetic'].kramers_g()[0]-b['magnetic'].kramers_g()[0])) < 1.e-5
