"""Mixed frozen orbitals: detection and repair, CASPT2, MRCI, DCD-CAS(2), AC0.

    python -m pytest tests/test_frozen_core.py
"""
import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import ci, gto, mcscf, scf

from electrolites import ac0, mrci
from electrolites.dcdcas import dcdcas2
from electrolites.fic_mrci import fic_mrci
from electrolites.fic_nevpt import fic_nevpt
from electrolites.frozen_core import check_frozen, core_mixing, separate_core


def _caspt2(mc, nf):
    from electrolites.caspt2_gpu import CASPT2
    pt = CASPT2(mc, nfrozen=nf)
    pt.backend = 'cpu'
    pt.kernel()
    return pt.e_tot


METHODS = {
    'mrci': lambda mc, nf: mrci.kernel(mc, mc.ncas, sum(mc.nelecas), {0: 1}, frozen=nf).e_tot[0],
    'fic_mrci': lambda mc, nf: fic_mrci(mc, nfrozen=nf).e_tot,
    'fic_nevpt': lambda mc, nf: fic_nevpt(mc, 2, nfrozen=nf).e_tot,
    'dcdcas2': lambda mc, nf: dcdcas2(mc, nfrozen=nf).blocks[0].e_tot[0],
    'ac0': lambda mc, nf: ac0.analyze(mc, nfrozen=nf)['total'],
    'caspt2': _caspt2}


def _rotate(mc, i, j, angle):
    mo = mc.mo_coeff.copy()
    c, s = np.cos(angle), np.sin(angle)
    mo[:, [i, j]] = mo[:, [i, j]] @ np.array([[c, -s], [s, c]])
    out = mcscf.CASCI(mc._scf, mc.ncas, mc.nelecas)
    out.fix_spin_(ss=0)
    out.canonicalization = False
    out.fcisolver.conv_tol = 1e-12
    out.kernel(mo)
    return out


@pytest.fixture(scope='module')
def references():
    """Stretched HF: 2s and two 2p orbitals are doubly occupied and active."""
    mol = gto.M(atom='F 0 0 0; H 0 0 4', basis='sto-3g', verbose=0)
    mc = mcscf.CASSCF(scf.RHF(mol).run(), 5, 8)
    mc.fix_spin_(ss=0)
    mc.conv_tol = 1e-10
    mc.kernel()
    clean = separate_core(mc, 1)
    occ, u = np.linalg.eigh(-clean.fcisolver.make_rdm1(clean.ci, 5, (4, 4)))
    mo = clean.mo_coeff.copy()
    mo[:, 1:6] = mo[:, 1:6] @ u
    s = mol.intor('int1e_ovlp')
    k = 1 + np.argmax(abs((s @ mo)[1, 1:4]))            # the 2s orbital
    clean.mo_coeff = mo
    clean = _rotate(clean, 0, k, 0.)
    return clean, _rotate(clean, 0, k, .5)


@pytest.mark.parametrize('method', METHODS)
def test_detection_and_repair(references, method):
    if method == 'caspt2':
        pytest.importorskip('cupy')
    clean, mixed = references
    f = METHODS[method]
    assert abs(clean.e_tot - mixed.e_tot) < 1e-7      # invisible in the CASCI energy
    e = f(clean, 1)
    with pytest.raises(ValueError, match='separate_core'):
        f(mixed, 1)
    f(mixed, 0)                                        # nothing frozen: allowed
    assert_allclose(f(separate_core(mixed, 1), 1), e, atol=1e-7)
    assert_allclose(f(separate_core(mixed, 1, core=clean.mo_coeff[:, :1]), 1), e, atol=1e-7)


def test_mixing_measure():
    """Two levels rotated by an angle; levels within 1 Eh are not counted."""
    for gap, factor in ((20., 1.), (.5, 0.)):
        for angle in (.0, .1, .5):
            c, s = np.cos(angle), np.sin(angle)
            r = np.array([[c, -s], [s, c]])
            f = r.T @ np.diag([-gap - 1, -1.]) @ r
            assert_allclose(core_mixing(f, 1, 1, 1, np.array([[2.]])), factor * (c * s) ** 2,
                            atol=1e-14)
            assert core_mixing(f, 1, 1, 1, np.array([[1.5]])) == 0
    with pytest.raises(ValueError, match='mix core'):
        check_frozen(np.array([[-20., 5], [5, -1]]), 1, 1, 1)
    with pytest.warns(RuntimeWarning, match='mix core'):
        check_frozen(np.array([[-20., 1], [1, -1]]), 1, 1, 1)


def test_dissociation_limit():
    """MRCI of stretched HF with frozen core: at most the CISD energy of the
    atoms, which the mixed 1s orbital of the plain CASSCF misses."""
    mol = None
    f = scf.ROHF(gto.M(atom='F', spin=1, basis='6-31g', verbose=0)).run()
    h = scf.ROHF(gto.M(atom='H', spin=1, basis='6-31g', verbose=0)).run()
    atoms = ci.CISD(f, frozen=1).run(conv_tol=1e-10).e_tot + h.e_tot
    mo = None
    for r in (1., 2., 3., 5., 8.):                     # follow the ground state
        last, mol = mol, gto.M(atom=f'F 0 0 0; H 0 0 {r}', basis='6-31g', verbose=0)
        mc = mcscf.CASSCF(scf.RHF(mol).run(), 5, 8)
        mc.fix_spin_(ss=0)
        mc.max_cycle_macro = 100
        mc.kernel(None if mo is None else mcscf.project_init_guess(mc, mo, prev_mol=last))
        mo = mc.mo_coeff
    ref = separate_core(mc, 1)
    assert abs(ref.e_tot - f.e_tot - h.e_tot) < 1e-6
    e = mrci.kernel(ref, 5, 8, {0: 1}, frozen=1).e_tot[0]
    assert -2e-3 < e - atoms < 1e-6


def test_state_average_and_input(references):
    clean, mixed = references
    mc = mcscf.CASSCF(mixed._scf, 5, 8).state_average_([.6, .4])
    mc.fix_spin_(ss=0)
    mc.kernel()
    r = separate_core(mc, 1)
    assert_allclose(r.e_states, mc.e_states, atol=1e-5)
    for bad in (0, 2):
        with pytest.raises(ValueError, match='nfrozen'):
            separate_core(clean, bad)
    with pytest.raises(ValueError, match='shape'):
        separate_core(clean, 1, core=clean.mo_coeff[:, :2])
    with pytest.raises(ValueError, match='doubly occupied space'):
        separate_core(clean, 1, core=clean.mo_coeff[:, -1:])
