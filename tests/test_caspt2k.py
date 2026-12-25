"""CASPT2-K against determinant sums, NEVPT2 limits, invariances and ORCA 7.0.0
(classes B to H, see docs/M5_CASPT2K.md for class A)."""
import json
import os

import numpy as np
import pytest
from pyscf import df, fci, gto, mcscf, scf

from electrolites import caspt2_gpu as C
from electrolites import mrpt2_ref as R
from electrolites.caspt2k import CASPT2K, koopmans_fock, koopmans_matrices
from electrolites.mrpt2_multistate import MSCASPT2

CH4 = """C 0.02 -0.01 0.03; H 0.63 0.62 0.64; H -0.66 -0.61 0.60
H -0.62 0.65 -0.63; H 0.60 -0.64 -0.69"""
# the linear-dependence convention of the reference
BF = dict(metric='molcas', thresh=1e-10, dthresh=0., spin_project=False, conv_tol=1e-11)
DATA = os.path.join(os.path.dirname(__file__), '../benchmarks/data/caspt2k_orca7.json')


def gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def casci(spin=0, nroots=1):
    mol = gto.M(atom=CH4, basis='sto-3g', spin=spin, verbose=0)
    mf = (scf.ROHF(mol) if spin else scf.RHF(mol)).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, 4, (3, 1) if spin else (2, 2))
    mc.fcisolver.conv_tol = 1e-14
    mc.fcisolver.nroots = nroots
    if nroots > 1:
        mc.fix_spin_(ss=0)
    mc.kernel()     # without the spin penalty by full diagonalization
    return mc


@pytest.fixture(scope='module')
def singlet():
    return casci()


def run(mc, cls=CASPT2K, backend='cpu', **options):
    pt = cls(mc)
    pt.verbose, pt.backend = 0, backend
    for k, v in options.items():
        setattr(pt, k, v)
    pt.kernel()
    return pt


def natural(pt):
    dm = fci.direct_spin1.make_rdm1(pt.ci, pt.mc.ncas, pt.mc.nelecas)
    act = pt.mo_coeff[:, pt.mc.ncore:pt.mc.ncore + pt.mc.ncas]
    return pt._ipea_orbitals(dm, pt._eps[1], act)


def reference(pt):
    mc = pt.mc
    return R.Reference(mc.mol, pt.mo_coeff, pt.ci, mc.ncore - pt.nfrozen, mc.ncas,
                       mc.nelecas, nfrozen=pt.nfrozen)


def check(pt, ref, **shift):
    blocks = ref.build('caspt2k', treg=pt.treg, u=natural(pt))
    fp, fm = ref.koopmans_fock(pt.treg, natural(pt))
    assert abs(fp - pt.fock_plus).max() < 1e-8
    assert abs(fm - pt.fock_minus).max() < 1e-8
    _, cls = R.solve(*blocks, coupled=False, **shift)
    if not shift:
        assert max(abs(pt.e_class_d[k] - cls[k]) for k in cls) < 1e-9
    assert abs(pt.e_corr - R.solve(*blocks, **shift)[0]) < 1e-9


@pytest.mark.parametrize('spin, options', [(0, {}), (2, {}), (2, {'nfrozen': 1}),
                                           (0, {'treg': 1e-1})])
def test_determinant_reference(spin, options):
    pt = run(casci(spin), **BF, **options)
    check(pt, reference(pt))


def test_shifts(singlet):
    pt = run(singlet, shift=.3, **BF)
    blocks = reference(pt).build('caspt2k', u=natural(pt))
    assert abs(pt.e_corr - R.solve(*blocks, shift=.3)[0]) < 1e-9
    pt = run(singlet, imag_shift=.3, coupled=False, **BF)
    assert abs(pt.e_corr - R.solve(*blocks, coupled=False, imag_shift=.3)[0]) < 1e-9


def test_density_fitting(singlet):
    mc = mcscf.CASCI(singlet._scf, 4, (2, 2)).density_fit(auxbasis='weigend')
    mc.kernel(singlet.mo_coeff)
    pt = run(mc, **BF)
    assert pt._use_df() and abs(mc.e_tot - singlet.e_tot) > 1e-7
    ref = reference(pt)
    c3 = np.vstack(list(df.DF(mc.mol, 'weigend').build().loop()))
    from pyscf.lib import unpack_tril
    mo = np.einsum('Pmn,mi,nj->Pij', unpack_tril(c3), pt.mo_coeff, pt.mo_coeff, optimize=True)
    ref.eri = np.einsum('Pij,Pkl->ijkl', mo, mo, optimize=True)
    ref.fock = ref.h1 + np.einsum('rs,pqrs->pq', ref.dm1, ref.eri) \
        - .5 * np.einsum('rs,prsq->pq', ref.dm1, ref.eri)
    ref.e0_fock = np.einsum('pq,pq', ref.fock, ref.dm1)
    check(pt, ref)


def test_koopmans_limit(singlet):
    """treg = 0: F+ and F- reproduce K+ and K-, and the classes E and G are
    those of FIC-NEVPT2. The classes D and H are those of CASPT2."""
    pt = run(singlet, treg=0., coupled=False, **BF)
    ref = reference(pt)
    _, dyall = R.solve(*ref.build('dyall'), coupled=False)
    plain = run(singlet, cls=C.CASPT2, coupled=False, **BF)
    assert pt.min_x > 1e-4
    for k in 'EG':
        assert abs(pt.e_class[k] - dyall[k]) < 1e-10
        assert abs(plain.e_class[k] - dyall[k]) > 1e-6
    for k in 'DH':
        assert abs(pt.e_class[k] - plain.e_class[k]) < 1e-11
    # F = (K+ - K-) / 2, Eq. 20
    f = np.diag(pt._eps[1])
    assert abs(.5 * (pt.koopmans_plus - pt.koopmans_minus) - f).max() < 1e-12


def test_single_determinant():
    """One electron of each spin in different orbitals, coupled to a triplet:
    <a [H, a^+]> of the high-spin determinant from its orbital energies."""
    e, k = np.array([-.5, -.3]), .1
    # H = sum e_t n_t + pair interaction: g_ttuu = j, g_tuut = k
    j, n = .4, 2
    g = np.zeros((n,) * 4)
    for t in range(n):
        g[t, t, t, t] = .7
        g[t, t, 1 - t, 1 - t] = j
        g[t, 1 - t, 1 - t, t] = g[t, 1 - t, t, 1 - t] = k
    one = np.eye(n)
    # <E_tu E_vw> for the determinant with one alpha electron in each orbital
    ee = np.einsum('tu,vw->tuvw', one, one)
    fock = np.diag(e) + np.einsum('uuvw->vw', g) - .5 * np.einsum('vuuw->vw', g)
    kp, km = koopmans_matrices(np.diag(e), g, fock, one, ee)
    assert abs(km - np.diag(-(e + j - k))).max() < 1e-14
    assert abs(kp - np.diag(e + .7 + j)).max() < 1e-14
    fp, fm, _ = koopmans_fock(kp, km, one, ee, 0.)
    assert abs(fp - kp).max() < 1e-13 and abs(fm + km).max() < 1e-13


def test_active_rotation(singlet):
    """The input active orbitals do not matter."""
    u = np.linalg.qr(np.random.default_rng(2).normal(size=(4, 4)))[0]
    mc = mcscf.CASCI(singlet._scf, 4, (2, 2))
    mc.mo_coeff = singlet.mo_coeff.copy()
    mc.mo_coeff[:, 3:7] = mc.mo_coeff[:, 3:7] @ u
    mc.ci = fci.addons.transform_ci_for_orbital_rotation(singlet.ci, 4, (2, 2), u)
    mc.e_tot = singlet.e_tot
    assert mc.ncore == 3
    for basis in ('natural', 'canonical'):
        a, b = (run(x, active_basis=basis, conv_tol=1e-10) for x in (singlet, mc))
        assert abs(a.e_corr - b.e_corr) < 1e-9


def test_multistate():
    """MS-CASPT2-K: <I|H|Psi_J> from the determinant first-order functions."""
    mc = casci(nroots=2)
    ms = MSCASPT2(mc, h0='koopmans', backend='cpu', verbose=0,
                  **BF)
    ms.verbose = 0
    ms.kernel()
    heff = np.diag(mc.e_tot).astype(float)
    for j, pt in enumerate(ms.pts):
        ref = reference(pt)
        blocks = ref.build('caspt2k', u=natural(pt))
        psi = R.first_order(*blocks, ref.vectors())
        for i in range(2):
            ci = fci.addons.transform_ci_for_orbital_rotation(mc.ci[i], 4, (2, 2), pt._uact)
            bra = R.embed_ci(ci, mc.ncore, 4, (2, 2), ref.norb)[0]
            hb = ref.full_space().apply_2e(ref.h1, ref.eri, bra).ravel()
            heff[i, j] += hb @ psi
    assert abs(ms.heff_raw - heff).max() < 1e-8
    assert abs(ms.heff_raw[0, 1]) + abs(ms.heff_raw[1, 0]) > 1e-6
    for bad in ({'xms': True}, {'zeta': 50.}, {'xms': True, 'msmr': True}):
        with pytest.raises(ValueError):
            MSCASPT2(mc, h0='koopmans', backend='cpu', **bad).kernel()


def test_plain_caspt2_on_cpu(singlet):
    """The CPU path of the parent engine, also with the H class in blocks."""
    pt = run(singlet, cls=C.CASPT2, **BF)
    blocks = reference(pt).build('caspt2')
    assert abs(pt.e_corr - R.solve(*blocks)[0]) < 1e-10
    pb = run(singlet, cls=C.CASPT2, h_class='blocks', h_block_size=1, **BF)
    assert abs(pb.e_corr - pt.e_corr) < 1e-10


def test_orca_classes():
    """CASPT2-D class energies of ORCA 7.0.0, all but class A."""
    with open(DATA) as f:
        case = json.load(f)['cases']['CH2 triplet, STO-3G']
    mol = gto.M(atom=case['atom'], basis=case['basis'], spin=case['spin'], verbose=0)
    mc = mcscf.CASSCF(scf.ROHF(mol).run(conv_tol=1e-12), *case['cas'][::-1])
    mc.conv_tol, mc.conv_tol_grad = 1e-12, 1e-7
    mc.fix_spin_(ss=2)
    mc.kernel()
    for r in case['runs']:
        pt = run(mc, coupled=False, treg=r['options'].get('treg', 1e-2))
        state = r['states'][0]
        assert abs(pt.e_ref - state['e_ref']) < 1e-8
        for k in 'BCDEFGH':
            assert abs(pt.e_class[k] - state['class_d'][C.ORCA_NAMES[k]]) < 1e-7


def test_errors(singlet):
    for bad in ({'ipea': .25}, {'fock_dm_ao': np.eye(9)}, {'treg': -1.},
                {'active_basis': 'x'}, {'backend': 'x'}):
        with pytest.raises(ValueError):
            run(singlet, **bad)


@pytest.mark.skipif(not gpu(), reason='needs a GPU')
@pytest.mark.parametrize('options', [
    {}, {'shift': .2, 'imag_shift': .1}, {'density_fit': True, 'auxbasis': 'weigend'},
    {'h_class': 'blocks', 'h_block_size': 1}, {'metric': 'molcas'}])
def test_gpu(options):
    mc = casci(nroots=2)
    for root in (0, 1):
        a, b = (run(mc, backend=x, root=root, conv_tol=1e-11, **options)
                for x in ('cpu', 'gpu'))
        assert max(abs(a.e_class[k] - b.e_class[k]) for k in a.e_class) < 1e-10
    heff = [MSCASPT2(mc, h0='koopmans', backend=x, **options) for x in ('cpu', 'gpu')]
    for h in heff:
        h.verbose = 0
        h.kernel()
    assert abs(heff[0].heff - heff[1].heff).max() < 1e-9
