"""GPU4PySCF energies, gradients and responses under pressure against PySCF."""
import numpy as np
import pytest

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)

from pyscf import dft, gto, scf  # noqa: E402

from electrolites.pressure import SCFWithPressure, attach  # noqa: E402

WATER = 'O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46'
NH2 = 'N 0 0 .1; H 0.1 .80 -.52; H 0 -.82 -.50'


@pytest.mark.parametrize('kind', ['rhf', 'uhf', 'rks', 'uks', 'df', 'pcm'])
def test_gpu(kind):
    spin = int(kind in ('uhf', 'uks'))
    mol = gto.M(atom=NH2 if spin else WATER, basis='def2-svp', spin=spin, verbose=0)
    if kind in ('rks', 'uks'):
        mf = (dft.UKS if spin else dft.RKS)(mol, xc='pbe0')
        mf.grids.atom_grid = (75, 302)
        mf.grids.prune = None
    else:
        mf = (scf.UHF if spin else scf.RHF)(mol)
    if kind == 'df':
        mf = mf.density_fit()
    mf.conv_tol, mf.conv_tol_grad = 1e-12, 1e-6
    out = []
    settings = dict(lebedev_order=17)
    for m in (mf, mf.to_gpu()):
        if kind == 'pcm':
            m, settings = m.PCM(), {}
            m.with_solvent.lebedev_order = 17
        m = attach(m, 50., 5., **settings)
        m.conv_tol, m.conv_tol_grad = 1e-12, 1e-6
        m.kernel()
        assert m.converged
        g = m.nuc_grad_method().kernel()
        dm = m.make_rdm1()
        total = dm if dm.ndim == 2 else dm[0]+dm[1]
        dm1 = (total @ total)[None]*1e-2
        r = m.with_pressure.response(total, dm1)
        out.append((m.e_tot, g, r))
    assert isinstance(out[1][2], cp.ndarray)
    assert out[1][0] == pytest.approx(out[0][0], abs=1e-8)
    assert abs(cp.asnumpy(out[1][1])-out[0][1]).max() < 1e-6
    assert abs(cp.asnumpy(out[1][2])-out[0][2]).max() < 1e-7


def test_gpu_conversion_and_scanner():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    ref = attach(scf.RHF(mol), 50., lebedev_order=11).run(conv_tol=1e-12)
    gpu = ref.to_gpu()
    assert isinstance(gpu, SCFWithPressure)
    gpu.conv_tol = 1e-12
    e, g = gpu.nuc_grad_method().as_scanner()(mol)
    assert e == pytest.approx(ref.e_tot, abs=1e-8)
    assert abs(cp.asnumpy(g)-ref.nuc_grad_method().kernel()).max() < 1e-5
    assert np.isfinite(gpu.to_cpu().kernel())
