"""CPU and GPU agreement of the NMR response, with range separation in all GPU routes."""
import numpy as np
import pytest
from pyscf import dft, gto

from electrolites import nmr

cp = pytest.importorskip('cupy')
if not cp.cuda.is_available():
    pytest.skip('requires a GPU', allow_module_level=True)


@pytest.mark.parametrize('spin,xc', [(0, 'camb3lyp'), (1, 'camb3lyp'), (1, 'lc_blyp'),
                                     (0, 'tpssh'), (1, 'tpss')])
def test_gpu(spin, xc, monkeypatch):
    # London two-electron integrals on the device also for small molecules
    monkeypatch.setenv('FASTNMR_GPU2E', '1')
    monkeypatch.delenv('FASTNMR_HOST2E', raising=False)
    mol = gto.M(atom=f'{"N" if spin else "O"} 0 0 0; H 0 -.8 .6; H .1 .8 .6', spin=spin,
                basis='def2-svp', verbose=0)
    mf = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
    mf.grids.atom_grid = (50, 194)
    mf.grids.prune = None
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    g = mf.to_gpu().run(conv_tol=1e-12, conv_tol_grad=1e-8)
    points = np.array([[0., 0, 2]])
    for kwargs in ({}, dict(points=points)):
        a, b = nmr.shielding(mf, **kwargs), nmr.shielding(g, **kwargs)
        assert b['backend'] == 'gpu'
        assert abs(a['total']-b['total']).max() < 1e-4
    q, r = nmr.spin_spin(mf), nmr.spin_spin(g)
    assert all(abs(q['K'][t]-r['K'][t]).max() < 1e-4 for t in q['K'])
    if xc.startswith('tpss'):
        return
    if spin:
        from electrolites.nmr_uks import NMR
        assert abs(NMR(g).kernel()-nmr.shielding(g)['total']).max() < 1e-4
    else:
        from electrolites.ssc_gpu import SSC
        s = SSC(g)
        s.with_fcsd, s.dso = True, 'exact'
        s.kernel()
        for (i, j), x in zip(r['pairs'], r['J_iso']['total']):
            assert abs(s.j_hz[i, j]-x) < 2e-3
