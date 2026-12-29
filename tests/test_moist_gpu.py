"""Continuum models of GPU4PySCF objects against PySCF."""
import pytest

cp = pytest.importorskip('cupy')
try:
    cp.zeros(1)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('needs a GPU', allow_module_level=True)

from pyscf import dft, gto, scf  # noqa: E402

from electrolites import moist, pressure  # noqa: E402

WATER = 'O 0 0 .12; H 0 .77 -.47; H .1 -.75 -.46'
NH2 = 'N 0 0 .1; H 0.1 .80 -.52; H 0 -.82 -.50'
ISO = {'cavity': 'ISODENSITY'}
CASES = [('rhf', 'C-PCM', {}), ('uhf', 'IEF-PCM', {}), ('rks', 'SS(V)PE', {}),
         ('rhf', 'COSMO', {'point_potential': True}), ('df', 'LPB', {'kappa': .3}),
         ('rhf', 'NLE', {'eps_inf': 1.8, 'correlation_length': 8.}), ('uhf', 'DPCM', {}),
         ('rhf', 'SLIC', {'slic': moist.SLIC_WATER}), ('pressure', 'C-PCM', {}),
         ('rhf', 'C-PCM', ISO), ('uhf', 'DPCM', ISO), ('rks', 'IEF-PCM', ISO),
         ('pressure', 'C-PCM', ISO), ('pressure', 'C-PCM', {'nonelectrostatic': 'water'}),
         ('uks', 'C-PCM', ISO | {'point_potential': True})]


@pytest.mark.parametrize('kind, name, kw', CASES)
def test_gpu(kind, name, kw):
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
    out = []
    for m in (mf, mf.to_gpu()):
        m = moist.attach(m, name, 20., lebedev_order=17, **kw)
        if kind in ('pressure', 'uks'):
            m = pressure.attach(m, 20., 5.)
        m.conv_tol, m.conv_tol_grad = 1e-12, 1e-6
        m.kernel()
        assert m.converged
        grad = m.nuc_grad_method()
        if kind in ('rks', 'uks'):
            grad.grid_response = True
        g = grad.kernel()
        dm = m.make_rdm1()
        dm = dm if dm.ndim == 2 else dm[0]+dm[1]
        v = m.with_solvent.kernel(dm)[1]
        if 'cavity' not in kw:
            v = m.with_solvent._B_dot_x((dm @ dm)[None]*1e-2)
        out.append((m.e_tot, g, v))
    assert isinstance(out[1][2], cp.ndarray)
    assert out[1][0] == pytest.approx(out[0][0], abs=1e-8)
    assert abs(cp.asnumpy(out[1][1])-out[0][1]).max() < 1e-6
    assert abs(cp.asnumpy(out[1][2])-out[0][2]).max() < 1e-7


def test_gpu_conversion():
    mol = gto.M(atom=WATER, basis='6-31g', verbose=0)
    ref = moist.attach(scf.RHF(mol), 'IEF-PCM', 20., lebedev_order=11).run(conv_tol=1e-12)
    gpu = ref.to_gpu().run(conv_tol=1e-12)
    back = gpu.to_cpu().run(conv_tol=1e-12)
    assert back.with_solvent.settings().keys() == ref.with_solvent.settings().keys()
    assert gpu.e_tot == pytest.approx(ref.e_tot, abs=1e-9)
    assert back.e_tot == pytest.approx(ref.e_tot, abs=1e-9)
