"""All-electron pair spaces and fitting domains of the open-shell DLPNO solver."""
import numpy as np
import pytest
from pyscf import gto, scf

from electrolites.dlpno.reference_cpu import CPUDLPNO, CPUUDLPNO

OPTIONS = dict(pno='tight', triples=None, E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9, MAXITER=100)


@pytest.fixture(scope='module')
def water():
    mol = gto.M(atom='O 0 0 0; H .1 .75 .52; H 0 -.78 .6', basis='def2-svp', verbose=0)
    return scf.RHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)


@pytest.fixture(scope='module')
def closed(water):
    s = CPUDLPNO(water, frozen_core=False, **OPTIONS)
    s.kernel()
    return s


def test_closed_shell_limit_with_core(water, closed):
    """The open-shell solver must give the closed-shell core pairs and energy."""
    s = CPUUDLPNO(water, frozen_core=False, c_lmo=closed.orb.C_lmo, **OPTIONS)
    s.kernel()
    assert s.is_core.sum() == 1
    assert abs(s.e['lmp2']-closed.e['lmp2']) < 1e-9
    assert abs(s.e['ccsd']-closed.e['ccsd']) < 2e-8
    # the core factor must be active, which the energies above do not show by themselves
    s = CPUUDLPNO(water, frozen_core=False, c_lmo=closed.orb.C_lmo,
                  T_CUT_PNO_CORE_SCALE=1., **OPTIONS)
    s.stop_after = 'mp2'
    s.kernel()
    assert abs(s.e['lmp2']-closed.e['lmp2']) > 1e-7


def test_closed_shell_limit_gpu(water, closed):
    cp = pytest.importorskip('cupy')
    if not cp.is_available():
        pytest.skip('CUDA device required')
    from electrolites.dlpno.uhf import UDLPNO
    s = UDLPNO(water, frozen_core=False, c_lmo=closed.orb.C_lmo, **OPTIONS)
    s.kernel()
    assert abs(s.e['ccsd']-closed.e['ccsd']) < 2e-8


def test_core_is_found_by_overlap(water):
    c = water.mo_coeff[:, :5]
    s = CPUUDLPNO(water, frozen_core=False, c_lmo=c[:, [3, 1, 0, 2, 4]], **OPTIONS)
    s.setup()
    np.testing.assert_array_equal(s.is_core, [False, False, True, False, False])


@pytest.mark.parametrize('spin', (0, 2))
def test_large_fitting_cut_keeps_pairs(spin):
    """A tenfold T_CUT_MKN must not empty the fitting domains of the prescreening."""
    mol = gto.M(atom='C 0 0 0; H 0 .99 .42; H 0 -.98 .43', spin=spin, basis='6-31g', verbose=0)
    mf = (scf.ROHF if spin else scf.RHF)(mol).run(conv_tol=1e-11)
    solver = CPUUDLPNO if spin else CPUDLPNO
    e = []
    for cut in (1e-3, 1e-2):
        s = solver(mf, T_CUT_MKN=cut, **OPTIONS)
        s.kernel()
        e.append(s.e['ccsd'])
    assert abs(e[1]-e[0]) < 2e-4
