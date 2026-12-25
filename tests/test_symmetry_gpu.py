"""GPU4PySCF route of electrolites.symmetry against PySCF on the CPU."""
import numpy as np
import pytest
from pyscf import dft, gto, mcscf, scf

from benchmarks import symmetry_orca as orca
from electrolites import symmetry

cp = pytest.importorskip('cupy')
try:
    if not cp.cuda.runtime.getDeviceCount():
        pytest.skip('GPU required', allow_module_level=True)
except cp.cuda.runtime.CUDARuntimeError:
    pytest.skip('GPU required', allow_module_level=True)

from gpu4pyscf import dft as gdft, scf as gscf  # noqa: E402
from electrolites import casscf_gpu, fci_gpu  # noqa: E402
from electrolites.mrpt2_multistate import QDNEVPT2  # noqa: E402

WATER = 'O 0 0 0; H 0 -.757 .587; H 0 .757 .587'


@pytest.mark.parametrize('kind,spin,charge,xc,occ,df', [
    ('RHF', 0, 0, None, None, True), ('RHF', 0, 0, None, {'A2': 2}, False),
    ('UHF', 1, 1, None, {'B2': (1, 0)}, False), ('ROHF', 1, 1, None, {'A1': (3, 2)}, False),
    ('RKS', 0, 0, 'pbe0', None, False), ('UKS', 1, 1, 'b3lyp', {'B1': (1, 1)}, False),
    ('ROKS', 1, 1, 'pbe', None, True)])
def test_scf(kind, spin, charge, xc, occ, df):
    mol = symmetry.symmetrize(gto.M(atom=WATER, basis='cc-pvdz', spin=spin, charge=charge,
                                    verbose=0), frame='standard').mol
    ref = getattr(dft if xc else scf, kind)(mol)
    mf = getattr(gdft if xc else gscf, kind)(mol)
    for m in (ref, mf):
        m.conv_tol = 1e-11
        if xc:
            m.xc, m.grids.level = xc, 3
    if df:
        ref, mf = ref.density_fit(), mf.density_fit()
    ref.irrep_nelec = occ or {}
    ref.kernel()
    mf = symmetry.adapt(mf, occ)
    mf.kernel()
    assert mf.converged and ref.converged
    assert abs(mf.e_tot - ref.e_tot) < 1e-8
    assert mf.get_irrep_nelec() == ref.get_irrep_nelec()
    assert mf.get_wfnsym() == ref.get_wfnsym()
    assert mf.check_symmetry() < 1e-8
    back = symmetry.to_cpu(mf)
    assert type(back).__name__ == type(ref).__name__
    assert symmetry.orbital_labels(mol, back.mo_coeff if spin == 0 or kind[0] == 'R'
                                   else back.mo_coeff[0])


@pytest.fixture(scope='module')
def formaldehyde():
    mol = symmetry.symmetrize(gto.M(atom=orca.H2CO, basis='6-31g*', verbose=0)).mol
    gpu = symmetry.adapt(gscf.RHF(mol))
    gpu.conv_tol = 1e-12
    gpu.kernel()
    return scf.RHF(mol).run(conv_tol=1e-12), gpu


def test_ci_roots(formaldehyde):
    cpu, gpu = formaldehyde
    blocks = [(1, 'A1', 3), (1, 'B1', 2), (3, 'A2', 2), (3, 'A1', 1), (5, 'A1', 1)]
    out = []
    for mc in (mcscf.CASCI(cpu, 7, 6), casscf_gpu.CASCI(gpu, 7, 6, density_fit=False)):
        mc = symmetry.set_roots(mc, blocks)
        for fs in mc.fcisolver.fcisolvers:
            fs.conv_tol, fs.pspace_size = 1e-12, 0
        mc.verbose = 0
        # Same orbitals and integrals for both solvers.
        fci_gpu.STATS['sigma'] = 0
        mc.kernel(cpu.mo_coeff)
        out.append((np.array(mc.e_states), [(round(t['multiplicity']), t['irrep'])
                                            for t in symmetry.ci_labels(mc)]))
    assert fci_gpu.STATS['sigma'] > 0
    np.testing.assert_allclose(out[0][0], out[1][0], rtol=0, atol=1e-9)
    assert out[0][1] == out[1][1]


def test_wfnsym_is_not_ignored(formaldehyde):
    cpu, gpu = formaldehyde
    for irrep in ('A1', 'A2'):
        e = []
        for mc in (mcscf.CASCI(cpu, 5, 6), casscf_gpu.CASCI(gpu.undo_symmetry(), 5, 6,
                                                            density_fit=False)):
            mc.fcisolver.wfnsym, mc.verbose = irrep, 0
            e.append(mc.kernel(cpu.mo_coeff)[0])
        assert abs(e[0] - e[1]) < 1e-9


@pytest.mark.parametrize('df', [False, True])
def test_casscf_and_multistate_labels(formaldehyde, df):
    cpu, gpu = formaldehyde
    blocks = [(1, 'A1', 2), (3, 'A2', 1), (1, 'A2', 1)]
    host = mcscf.CASSCF(cpu, 3, 4)
    if df:
        host = host.density_fit()
    e = []
    for mc in (host, casscf_gpu.CASSCF(gpu, 3, 4, density_fit=df)):
        mc = symmetry.set_roots(mc, blocks)
        mc.conv_tol, mc.conv_tol_grad, mc.verbose = 1e-11, 1e-6, 0
        mc.kernel()
        assert mc.converged
        assert [t['irrep'] for t in symmetry.ci_labels(mc)] == ['A1', 'A1', 'A2', 'A2']
        e.append(mc.e_tot)
    assert abs(e[0] - e[1]) < 1e-8
    if df:
        # QD-NEVPT2 on two irreps: the coupling between them vanishes.
        mc = symmetry.set_roots(casscf_gpu.CASSCF(gpu, 3, 4, density_fit=True),
                                [(1, 'A1', 2), (1, 'A2', 1)])
        mc.conv_tol, mc.verbose = 1e-10, 0
        mc.kernel()
        pt = QDNEVPT2(mc)
        pt.kernel()
        assert max(abs(pt.heff[2, :2])) < 1e-8
        labels = [t['irrep'] for t in symmetry.multistate_labels(pt)]
        assert sorted(labels) == ['A1', 'A1', 'A2']
