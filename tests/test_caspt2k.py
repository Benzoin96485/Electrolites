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
    if not spin:
        # Solve the singlet block directly. Penalty Davidson can report an
        # unconverged second state despite apparently stable energies.
        mc.fcisolver = fci.direct_spin0.FCISolver(mol)
    mc.fcisolver.conv_tol = 1e-13
    mc.fcisolver.nroots = nroots
    mc.kernel()
    assert mf.converged and mc.converged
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
    # Reference-frame regularization makes a nontrivial transformation.
    rotated = run(mc, active_basis='reference', **BF)
    np.testing.assert_allclose(rotated.mo_coeff[:, 3:7] @ rotated.fit_rotation,
                               mc.mo_coeff[:, 3:7], atol=1.e-13, rtol=0.)
    assert np.linalg.norm(rotated.fit_rotation - np.eye(4)) > .5
    fp, fm = reference(rotated).koopmans_fock(rotated.treg, rotated.fit_rotation)
    np.testing.assert_allclose(rotated.fock_plus, fp, atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(rotated.fock_minus, fm, atol=1.e-8, rtol=0.)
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
    assert ms.converged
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
                {'treg': np.nan}, {'treg': np.inf}, {'treg': 1j}, {'treg': False},
                {'root': -1}, {'root': 1}, {'nfrozen': 4}, {'nfrozen': -1},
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
    assert all(h.converged for h in heff)
    assert abs(heff[0].heff - heff[1].heff).max() < 1e-9


def test_one_electron_packed_equations():
    """H=hN+g n_alpha n_beta. Attachment costs h+g, removal costs -h."""
    from electrolites.caspt2k import _system
    h, g = -.9, .53
    d, ee = np.ones((1, 1)), np.ones((1,)*4)
    kp, km = koopmans_matrices(h*d, g*ee, (h+g/2)*d, d, ee)
    np.testing.assert_allclose([kp.item(), km.item()], [h+g, -h], atol=1e-14, rtol=0.)
    for sign in (1, -1):
        assert _system(d, ee, sign).item() == 2*sign
    for treg in (0., 1.e-2, .2):
        fp, fm, smallest = koopmans_fock(kp, km, d, ee, treg)
        assert smallest == 2.
        np.testing.assert_allclose([fp.item(), fm.item()],
                                   np.array([h+g, h]) * 4/(4+treg**2), atol=1.e-14, rtol=0.)

    # Removing from the vacuum gives an exactly singular system.
    parts = koopmans_fock(2*h*d, 0*d, 0*d, 0*ee, 0.)
    assert parts[2] == 0. and parts[1].item() == 0. and parts[0].item() == h
    for bad in (np.full_like(d, np.nan), 1j*d, np.ones((2, 1))):
        with pytest.raises(ValueError):
            koopmans_fock(bad, km, d, ee)


def test_convergence_and_reuse(singlet):
    p = CASPT2K(singlet)
    p.verbose, p.backend = 0, 'cpu'
    p.conv_tol, p.h_class = 1.e-12, 'store'
    p.kernel()
    assert p.converged and p.cycles > 0
    p.max_cycle = 0
    p.kernel()
    assert not p.converged and p.cycles == 0 and p.residual_norm > 0
    initial = p.residual_norm
    p.max_cycle = 1
    p.kernel()
    assert p.cycles == 1 and 0 < p.residual_norm < initial
    bnorm = np.sqrt(sum(np.sum(v*v) for v in p._vt))
    assert p.converged == (p.residual_norm < p.conv_tol * bnorm)
    p.coupled = False
    p.kernel()
    assert p.converged and p.cycles == 0 and p.residual_norm is None
    p.coupled = True
    p.treg = np.nan
    with pytest.raises(ValueError, match='treg'):
        p.kernel()
    assert not p.converged and p.min_denominator is None


def test_convergence_exactly_on_last_pcg_step(singlet):
    """Solve 2*x = 1 with unit preconditioner and a unit coupling."""
    p = C.CASPT2(singlet)
    p.backend = 'cpu'
    p.max_cycle = 1
    p._sigma_coupling = lambda subs, c: [a.copy() for a in c]
    one = [np.ones((1, 1))]
    log = C.logger.new_logger(p, 0)
    x = p._pcg(None, [-one[0]], one, [np.zeros((1, 1))], log)
    assert p.converged and p.cycles == 1 and p.residual_norm == 0.
    assert x[0].item() == .5
    p.max_cycle = 0
    p._pcg(None, [-one[0]], one, x, log)
    assert p.converged and p.cycles == 0
    for cycles, tol in ((-1, 1.e-6), (True, 1.e-6), (0, 0.), (2, np.inf), (4, np.nan)):
        p.max_cycle, p.conv_tol = cycles, tol
        with pytest.raises(ValueError, match='max_cycle'):
            p._pcg(None, [-one[0]], one, x, log)


@pytest.mark.skipif(not gpu(), reason='needs a GPU')
def test_gpu_msmr_status():
    mc = casci(nroots=2)
    ms = MSCASPT2(mc, xms=True, msmr=True, backend='gpu', max_cycle=0)
    ms.verbose = 0
    ms.kernel()
    p, = ms.pts
    assert not ms.converged and not p.converged and p.cycles == 0
    assert p.residual_norm.shape == (2,) and np.any(p.residual_norm > 0.)
    ms.options['max_cycle'] = 100
    ms.kernel()
    assert ms.converged and ms.pts[0].cycles > 0


@pytest.mark.parametrize('backend', ['cpu', pytest.param(
    'gpu', marks=pytest.mark.skipif(not gpu(), reason='needs a GPU'))])
def test_fixed_orbitals(backend):
    from benchmarks.caspt2k_reference import ARCHIVE, cases, compare, reference as fixed

    data = json.loads(ARCHIVE.read_text())
    rows = []
    for key, label, case, states in cases():
        archive = data[key]
        assert archive['name'] == label
        mc = fixed(case, archive['columns'])
        for i, (state, spectrum) in enumerate(zip(states, archive['spectra'], strict=True)):
            row = compare(mc, i, spectrum, state, backend)
            rows.append(row)
            if key == 'n2_1.12':
                assert row['bound'] > 1.03 and row['orca'] < -750.
                assert abs(row['A']) > 4.e-4
    assert len(rows) == 12
    assert sum(r['orca'] < r['bound'] - 1.e-4 for r in rows) == 10
