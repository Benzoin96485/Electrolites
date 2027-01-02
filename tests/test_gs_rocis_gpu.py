"""ROCIS on a reference CSF: GPU against CPU."""
import pytest
from pyscf import gto, scf

from electrolites import csf_rohf, gs_rocis

cp = pytest.importorskip('cupy')
gpu_scf = pytest.importorskip('gpu4pyscf.scf')


@pytest.mark.parametrize('fit', [False, True])
def test_gpu(fit):
    mol = gto.M(atom='C 0 0 0; H 0 .3 1.1', spin=3, basis='sto-3g', verbose=0)
    out = []
    start = scf.ROHF(mol).run().mo_coeff
    for module, c in ((scf, start), (gpu_scf, cp.asarray(start))):
        mf = module.ROHF(mol)
        if fit:
            mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        out.append(gs_rocis.analyze(mf, csf_rohf.scf(mf, '++-', mo_coeff=c), higher=3))
    a, b = out
    assert abs(a['energy']-b['energy']).max() < 1.e-7
    assert abs(a['higher']['energy']-b['higher']['energy']).max() < 1.e-7
    assert abs(a['f_length'].sum()-b['f_length'].sum()) < 1.e-6
