"""DLPNO-UMP2: canonical and closed-shell limits, response, invariances, ORCA 7."""
import json

import numpy as np
import pytest
from pyscf import dft, gto, scf
from pyscf.mp import dfump2_native

from benchmarks.dlpno_ump2 import DATA, setup
from electrolites import multipole
from electrolites.dhdft import PARAMETERS
from electrolites.dlpno.reference_cpu import CPUDLPNO
from electrolites.dlpno_ump2 import DLPNO_UMP2, exact_options, tighten

AUX = 'def2-svp-ri'
BOHR = .529177210903
NH2 = np.array([[0, 0, 0], [0, .8, .62], [.05, -.82, .6]])
TWO = np.vstack((NH2, [[.1, .2, 6.], [.7, .75, 6.4], [-.5, -.6, 6.55]]))
TIGHT = dict(R_CONVERGENCE=1e-10, E_CONVERGENCE=1e-12)


def _reference(x, spin, dm=None, xc=None, fit=False, symbols='NHHNHH'):
    mol = gto.M(atom=list(zip(symbols, x)), spin=spin, basis='6-31g', verbose=0)
    mf = dft.UKS(mol, xc=xc) if xc else scf.UHF(mol)
    if xc:
        mf.grids.level = 4
        mf.grids.prune = None
        mf.small_rho_cutoff = 0
    if fit:
        mf = mf.density_fit()
    mf.set(conv_tol=1e-9, conv_tol_grad=1e-5, max_cycle=200).kernel(dm)
    assert mf.converged
    return tighten(mf)


def _broken(x):
    """Two antiparallel NH2 radicals."""
    dm = np.array(_reference(x, 2).make_rdm1())
    ix = np.ix_(np.arange(13, 26), np.arange(13, 26))
    dm[0][ix], dm[1][ix] = dm[1][ix].copy(), dm[0][ix].copy()
    mf = _reference(x, 0, dm)
    assert mf.spin_square()[0] > .9
    return mf


def _canonical(mf, frozen, c_os=1., c_ss=1.):
    mp = dfump2_native.DFUMP2(mf, frozen=frozen, auxbasis=AUX)
    mp.ps, mp.pt = c_os, c_ss
    mp.kernel()
    return mp


@pytest.fixture(scope='module')
def pair():
    """Broken-symmetry NH2...NH2 at NormalPNO, with distant pairs."""
    mf = _broken(TWO)
    mp = DLPNO_UMP2(mf, auxbasis=AUX, **TIGHT)
    mp.kernel()
    return mp


@pytest.mark.parametrize('core,c_os,c_ss', [(True, 1., 1.), (False, 1.2, 1/3)])
def test_canonical_limit(core, c_os, c_ss):
    mf = _broken(TWO)
    mp = DLPNO_UMP2(mf, auxbasis=AUX, frozen_core=core, c_os=c_os, c_ss=c_ss,
                    **TIGHT, **exact_options())
    mp.kernel()
    assert abs(mp.e_corr-_canonical(mf, 2*core, c_os, c_ss).e_corr) < 1e-9
    assert mp.e['dipole'] == 0 and abs(mp.e['pno_trunc']) < 1e-12


def test_canonical_density_and_gradient():
    mf = _reference(NH2, 1, symbols='NHH')
    mp = DLPNO_UMP2(mf, auxbasis=AUX, **TIGHT, **exact_options())
    mp.kernel()
    exact = _canonical(mf, 1).make_rdm1(relaxed=True, ao_repr=True)
    # PySCF's Z-vector is converged to about 1e-6.
    assert np.max(abs(mp.make_rdm1()-exact)) < 2e-6
    from electrolites import mp2_polar
    reference = mp2_polar.polarizability(mf, frozen=1, auxbasis=AUX)
    np.testing.assert_allclose(mp.dipole(), reference['dipole'], atol=1e-7)
    tensor = (4*mp.polarizability(2e-3)-mp.polarizability(4e-3))/3
    np.testing.assert_allclose(tensor, reference['polarizability'], atol=2e-5)


def test_closed_shell_limit():
    """Equal to the restricted code without PNO truncation, except its dipole sum."""
    water = [[0, 0, 0], [0, .76, .59], [0, -.76, .59]]
    x = np.vstack((water, np.array(water)+[0, .1, 9.]))
    mol = gto.M(atom=list(zip('OHHOHH', x)), basis='6-31g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11, conv_tol_grad=1e-7)
    cut = dict(auxbasis=AUX, T_CUT_DO=1e-2, T_CUT_MKN=1e-3)
    rhf = CPUDLPNO(mf, triples=None, T_CUT_PNO_MP2=0., T_CUT_PAIRS_MP2=0., E_CONVERGENCE=1e-8,
                   R_CONVERGENCE=1e-8, **cut)
    rhf.stop_after = 'mp2'
    rhf.kernel()
    uhf = DLPNO_UMP2(mf, T_CUT_PNO=0., c_lmo=(rhf.orb.C_lmo,)*2, **TIGHT, **cut)
    uhf.kernel()
    assert len(uhf.selection.distant) == 64
    assert abs(uhf.e['pairs']-rhf.e['lmp2_iter']) < 1e-9
    # The distant-pair energy must reproduce the pairs that it replaces.
    every = DLPNO_UMP2(mf, T_CUT_PNO=0., T_CUT_DO_IJ=0., c_lmo=(rhf.orb.C_lmo,)*2, **TIGHT, **cut)
    every.kernel()
    exact = every.e['pairs']-uhf.e['pairs']
    assert exact < -3e-7 and abs(uhf.e['dipole']/exact-1) < .15, (exact, uhf.e['dipole'], rhf.e['dipole'])


def _steps(energy, h):
    """Central differences at h and h/2, and their extrapolation."""
    a, b = ((energy(k)-energy(-k))/(2*k) for k in (h, .5*h))
    return a, b, (4*b-a)/3


def _check_gradient(mp, spin, noise=1e-7, **kw):
    x = mp.mol.atom_coords()*BOHR
    symbols = [mp.mol.atom_pure_symbol(i) for i in range(mp.mol.natm)]
    u = np.random.default_rng(1).normal(size=x.shape)
    dm = mp.mf.make_rdm1()

    def energy(h):
        return mp.copy_for(_reference(x+h*u*BOHR, spin, dm, symbols=symbols, **kw)).kernel()

    g = mp.nuc_grad_method().kernel()
    a, b, limit = _steps(energy, 2e-3)
    slope = (g*u).sum()
    assert abs(b-slope) < .4*abs(a-slope)+noise                    # quadratic in the step
    return g, limit-slope


def test_gradient_broken_symmetry(pair):
    assert len(pair.selection.distant) > 0 and pair.e['dipole'] < 0
    g, error = _check_gradient(pair, 0)
    assert abs(error) < 5e-8
    assert np.max(abs(g.sum(axis=0))) < 1e-9
    np.testing.assert_allclose(pair.nuc_grad_method().kernel([4, 1]), g[[4, 1]], atol=1e-10)


def test_gradient_correlated_core_fitted_scf():
    mf = _reference(TWO, 2, fit=True)
    mp = DLPNO_UMP2(mf, auxbasis=AUX, frozen_core=False, c_os=1.2, c_ss=1/3, **TIGHT)
    mp.kernel()
    assert abs(_check_gradient(mp, 2, fit=True)[1]) < 5e-8


def test_gradient_double_hybrid():
    xc, c_os, c_ss = PARAMETERS['B2PLYP']
    mf = _reference(NH2, 1, xc=xc, symbols='NHH')
    mp = DLPNO_UMP2(mf, auxbasis=AUX, c_os=c_os, c_ss=c_ss, **TIGHT)
    mp.kernel()
    # The missing grid response of the reference limits this one.
    assert abs(_check_gradient(mp, 1, noise=1e-6, xc=xc)[1]) < 1e-6


def test_relaxed_dipole(pair):
    v = np.array([.3, .5, .8])
    dm = pair.mf.make_rdm1()

    def energy(h):
        f = multipole.with_field(pair.mf, efield=h*v)
        f.set(conv_tol=1e-9, conv_tol_grad=1e-5, max_cycle=200).kernel(dm)
        return pair.copy_for(tighten(f)).kernel()

    # Truncated PNO spaces rotate quickly in a field, so the steps are small.
    assert abs(-_steps(energy, 4e-4)[2]-pair.dipole() @ v) < 2e-7


def test_atom_order(pair):
    order = [4, 0, 3, 2, 5, 1]
    ao = np.array([x[0] for x in pair.mol.ao_labels(fmt=False)])
    index = np.concatenate([np.flatnonzero(ao == i) for i in order])
    dm = np.asarray(pair.mf.make_rdm1())[:, index[:, None], index]
    mf = _reference(TWO[order], 0, dm, symbols=np.array(list('NHHNHH'))[order])
    mp = DLPNO_UMP2(mf, auxbasis=AUX, **TIGHT)
    assert abs(mp.kernel()-pair.e_tot) < 1e-9
    np.testing.assert_allclose(mp.nuc_grad_method().kernel(), pair.nuc_grad_method().kernel()[order],
                               atol=1e-7)


@pytest.mark.parametrize('case,level', [('ch3oo', 'NormalPNO'), ('ch3oo', 'TightPNO'),
                                        ('ch3oo-b2plyp', 'NormalPNO')])
def test_orca(case, level):
    data = json.loads(DATA.read_text())[case]
    mf, options = setup(data['input'])
    mp = DLPNO_UMP2(mf, level, FIT_POPULATION='mulliken', **options)
    mp.kernel()
    orca = data['levels'][level]
    assert abs(mp.e_corr-orca['corr']) < 5e-7
    assert abs(mp.e['pno_trunc']/sum(orca['pno_trunc'])-1) < .03


def test_rejected_input():
    mf = _reference(NH2, 1, symbols='NHH')
    with pytest.raises(NotImplementedError, match='ROHF'):
        DLPNO_UMP2(scf.ROHF(mf.mol).run())
    with pytest.raises(KeyError, match='T_CUT_PAIRS'):
        DLPNO_UMP2(mf, T_CUT_PAIRS=1e-4)
    with pytest.raises(ValueError, match='PNO level'):
        DLPNO_UMP2(mf, 'fine')
    with pytest.raises(ValueError, match='core'):
        DLPNO_UMP2(mf, frozen_core=5)
    with pytest.raises(ValueError, match='converge'):
        DLPNO_UMP2(scf.UHF(mf.mol))
    with pytest.raises(ValueError, match='atmlst'):
        DLPNO_UMP2(mf).nuc_grad_method().kernel([7])
