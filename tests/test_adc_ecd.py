"""ADC(2) transition properties and basic ECD on the GPU
(``electrolites.adc_gpu`` with ``compute_properties=True``, ``ecd``;
roadmap M1 first-queue item 7):

1. ADC(2) EE oscillator strengths and transition densities, IP/EA
   spectroscopic factors and amplitudes against PySCF's host ``RADC``
   (energies 1e-8 Eh, strengths/factors 1e-8): water/cc-pVDZ and
   glycine/def2-SVP, with the full second-order ISR moments
   (``approx_trans_moments=False``, the GPU default when the vvvv block fits)
   and PySCF's approximation (``True``);
2. internal checks: the EE oscillator strengths rebuilt from the returned
   MO transition densities and dipole integrals; IP/EA spectroscopic
   factors in (0, 1] and equal to ``2 |X|^2``; the size of the moment
   approximation;
3. larger cases (GPU only): alanine dipeptide/def2-SVP EE (full moments)
   and IP, ferrocene/def2-SVP IP (closed-shell TM: the Fe 3d and Cp
   ionisations with their pole strengths); timings;
4. ECD rotatory strengths: GPU against PySCF's host TDA/TDDFT objects with
   the same formulas (1e-10), velocity gauge invariant under a shift of the
   gauge origin, length gauge not; against ORCA 6.1.1 CIS (``%tddft tda
   true docd true``, HF/def2-SVP): excitation energies, f(length),
   f(velocity), R(length), R(velocity) for (R)-methyloxirane, alanine
   dipeptide and a D5 ferrocene (one ring turned 12 degrees from eclipsed:
   chiral, closed-shell TM).

    python tests/test_adc_ecd.py
"""
import os
import sys
import time
import warnings

import numpy as np

import electrolites
electrolites.enable('adc', 'ecd')

from pyscf import gto, scf as cscf, adc as cadc, tdscf as ctd   # noqa: E402
from pyscf.data import nist                                     # noqa: E402
from gpu4pyscf import scf, dft                                  # noqa: E402
from electrolites import adc_gpu, ecd                           # noqa: E402

warnings.filterwarnings('ignore')
MOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..',
                    'benchmarks', 'molecules', '')
WATER = 'O 0 0 0.1173; H 0 0.7572 -0.4692; H 0 -0.7572 -0.4692'
MOX = ('C -1.2029 -0.1678 0.2482; C 0.0232 0.4248 -0.3479; '
       'C 1.3837 -0.1598 -0.0810; O 0.9181 1.0160 0.6001; '
       'H -0.9998 -0.6562 1.2070; H -1.6277 -0.9136 -0.4305; '
       'H -1.9548 0.6096 0.4148; H -0.1556 0.9488 -1.2767; '
       'H 1.4603 -1.0733 0.4948; H 2.1555 -0.0284 -0.8288')
fails = []


def report(label, ok, detail=''):
    if not ok:
        fails.append(label)
    print(f'  {"ok  " if ok else "FAIL"} {label:60s} {detail}', flush=True)


def ferrocene_twisted(deg=12.):
    lines = open(MOLS + 'tmc_ferrocene.xyz').readlines()[2:]
    th = np.radians(deg)
    rot = np.array([[np.cos(th), -np.sin(th), 0],
                    [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    out = []
    for line in lines:
        s, x, y, z = line.split()
        r = np.array([float(x), float(y), float(z)])
        if r[2] > .1:
            r = rot @ r
        out.append(f'{s} {r[0]:.8f} {r[1]:.8f} {r[2]:.8f}')
    return '; '.join(out)


def rhf(mol, xc=None, tight=True):
    mf = scf.RHF(mol) if xc is None else dft.RKS(mol, xc=xc)
    mf.conv_tol = 1e-12 if tight else 1e-10
    mf.direct_scf = False
    mf.kernel()
    assert mf.converged
    return mf


# ------------------------------------------------------------------ ADC
def adc_pair(mf, kind, nroots, approx):
    t = time.perf_counter()
    g = adc_gpu.RADC(mf, method_type=kind, compute_properties=True,
                     approx_trans_moments=approx)
    g.conv_tol = 1e-12
    g.tol_residual = 1e-9
    g.max_cycle = 200
    eg, _, pg, xg = g.kernel(nroots)
    tg = time.perf_counter() - t
    t = time.perf_counter()
    c = cadc.RADC(mf.to_cpu())
    c.method_type = kind
    c.approx_trans_moments = approx
    c.conv_tol = 1e-12
    c.tol_residual = 1e-9
    c.max_cycle = 200
    c.verbose = 0
    c.if_heri_eris = True
    ec, _, pc, xc, eris_c = c.kernel(nroots)
    tc = time.perf_counter() - t
    return (np.asarray(eg), np.asarray(pg), np.asarray(xg), g, tg,
            np.asarray(ec), np.asarray(pc), np.asarray(xc), tc, c, eris_c)


def check_adc(label, mf, kind, nroots, approx):
    eg, pg, xg, g, tg, ec, pc, xc, tc, c, eris_c = adc_pair(mf, kind, nroots,
                                                            approx)
    what = 'osc. strengths' if kind == 'ee' else 'spec. factors'
    tag = 'approx' if approx else 'full'
    # (0) the GPU eigenpairs against PySCF's host ADC(2) matrix: the residual
    # |M_host x - E x| of the raw Davidson vectors.  The matrix is not
    # symmetric in PySCF's spin-adapted doubles basis, so an eigenvalue error
    # is first order in the residual: both Davidsons get max_cycle 200 here
    # (PySCF's default 50 leaves glycine EE root 4 at |r| ~ 5e-6 on the
    # host, a 8e-8 Eh error)
    if not approx:
        g0 = adc_gpu.RADC(mf, method_type=kind)
        g0.conv_tol, g0.tol_residual, g0.max_cycle = 1e-12, 1e-9, 200
        e0 = np.asarray(g0.kernel(nroots)[0])
        es = c._adc_es
        mv = es.matvec(es.get_imds(eris_c), eris_c)
        u0 = np.asarray(g0._adc_es.U)
        u0 = u0 if u0.shape[0] == nroots else u0.T
        rg = max(np.linalg.norm(mv(u.copy()) - e * u) / np.linalg.norm(u)
                 for u, e in zip(u0, e0))
        report(f'{label} {kind.upper()}: GPU eigenpairs solve the host '
               'ADC(2) matrix', rg < 1e-8 and abs(e0 - eg).max() < 1e-10,
               f'max |M_host x - E x| {rg:.1e} (GPU Davidson converged '
               f'{bool(np.all(g0._adc_es.conv))})')
    # (a) the property step alone: PySCF's host get_properties (host
    # amplitudes and integrals) on the GPU eigenvectors
    hes = c._adc_es
    hes.U = np.array(g._adc_es.U)
    hes.E = np.asarray(eg)
    ph, xh = hes.get_properties(len(eg))
    dph = abs(np.asarray(ph).real - pg).max()
    report(f'{label} {kind.upper()} ({tag}): {what} = host get_properties '
           'on the GPU vectors', dph < 1e-8, f'{dph:.1e}')
    # (b) end to end: GPU ADC(2) against host ADC(2)
    de = abs(eg - ec).max()
    dp = abs(pg - pc).max()
    report(f'{label} {kind.upper()} ({tag}): energies, {what} vs PySCF',
           de < 1e-8 and dp < 5e-8,
           f'dE {de:.1e} dP {dp:.1e}; P {np.round(pg, 5)} '
           f'(GPU {tg:.1f} s, host {tc:.1f} s)')
    if kind == 'ee':
        dm = np.asarray(g.dip_mom)
        dx = np.einsum('xqp,nqp->nx', dm, xg)
        f = 4. / 3 * eg * (dx**2).sum(axis=1)
        report(f'{label} EE ({tag}): f rebuilt from the transition densities',
               abs(f - pg).max() < 1e-12, f'{abs(f - pg).max():.1e}')
    else:
        p2 = 2 * (xg**2).sum(axis=0)
        # P sums the two spin components (PySCF): pole strength P/2
        report(f'{label} {kind.upper()} ({tag}): P = 2|X|^2, 0 < P/2 <= 1',
               abs(p2 - pg).max() < 1e-12 and (pg > 0).all()
               and (pg <= 2 + 1e-12).all(), f'{abs(p2 - pg).max():.1e}')
    return pg


def section_adc():
    print('1-2. ADC(2) properties vs PySCF')
    for label, atom, basis in (('water', WATER, 'cc-pvdz'),
                               ('glycine', MOLS + 'glycine.xyz', 'def2-svp')):
        mol = gto.M(atom=atom, basis=basis, verbose=0)
        mf = rhf(mol)
        full = check_adc(label, mf, 'ee', 4, False)
        appr = check_adc(label, mf, 'ee', 4, True)
        report(f'{label} EE: size of the moment approximation (info)', True,
               f'max |f_full - f_approx| {abs(full - appr).max():.1e}')
        check_adc(label, mf, 'ip', 4, False)
        check_adc(label, mf, 'ea', 4, False)
    print('3. larger cases (GPU)')
    mol = gto.M(atom=MOLS + 'alanine_dipeptide.xyz', basis='def2-svp',
                verbose=0)
    mf = rhf(mol, tight=False)
    for kind in ('ee', 'ip'):
        t = time.perf_counter()
        g = adc_gpu.RADC(mf, method_type=kind, compute_properties=True)
        e, _, p, x = g.kernel(4)
        dt = time.perf_counter() - t
        ok = np.isfinite(p).all() and (p >= 0).all()
        if kind == 'ip':
            ok = ok and (p <= 2).all()
        report(f'alanine dipeptide {kind.upper()} with properties',
               ok, f'E {np.round(np.asarray(e) * nist.HARTREE2EV, 3)} eV, P '
               f'{np.round(p, 4)}, approx {g.approx_trans_moments} ({dt:.1f} s)')
    mol = gto.M(atom=MOLS + 'tmc_ferrocene.xyz', basis='def2-svp', verbose=0)
    mf = rhf(mol, tight=False)
    t = time.perf_counter()
    g = adc_gpu.RADC(mf, method_type='ip', compute_properties=True)
    e, _, p, x = g.kernel(6)
    dt = time.perf_counter() - t
    # HF-based ADC(2) puts the Fe 3d ionisations of ferrocene far too low
    # (strong orbital relaxation); the check is on the numbers, not the
    # physics
    report('ferrocene IP with pole strengths P/2',
           (p / 2 > .5).all() and (p / 2 <= 1).all(),
           f'IP {np.round(np.asarray(e) * nist.HARTREE2EV, 3)} eV, P/2 '
           f'{np.round(p / 2, 4)} ({dt:.1f} s)')


# ------------------------------------------------------------------ ECD
# ORCA 6.1.1 CIS (HF/def2-SVP NoRI NoCOSX VeryTightSCF NoFrozenCore,
# %tddft tda true nroots 12 docd true dodipolevelocity true): per state
# (E eV, f(D2), f(P2), R(length) 1e-40 cgs, R(velocity) 1e-40 cgs), gauge
# origin (bohr) = ORCA's centre of mass.  ORCA 6 freezes the core in CIS by
# default, and with nroots 6 its roots 3-6 are converged only to ~1e-3 in
# f (R off by up to 0.08); 12 roots, compare the first ones.
ORCA_ECD = {
    'methyloxirane': dict(
        e_scf=-191.76096215921825, origin=(0.520841, 0.530361, 0.228012),
        states=[
            (10.009366, 0.004983180, 0.008782543, 5.44329, 7.21331),
            (10.676629, 0.019326156, 0.011666452, -33.02766, -16.32548),
            (10.792287, 0.006948760, 0.035468398, 2.56833, -5.63555),
            (10.951878, 0.363708211, 0.195473956, -63.89036, -55.84204),
            (11.303104, 0.091050543, 0.069071295, 20.44352, 18.89090),
            (11.465739, 0.152569165, 0.090258679, 1.26633, -13.79885),
            (11.729361, 0.136431290, 0.099664054, -72.05064, -76.35422),
            (11.803751, 0.120851538, 0.088815041, 51.37534, 38.55949),
            (12.266982, 0.013345634, 0.011130301, 32.55023, 27.32237),
            (12.593222, 0.184944308, 0.159794093, 108.43110, 99.91489),
            (12.690994, 0.114378975, 0.091783305, 124.43207, 115.82691),
            (12.760670, 0.119011969, 0.122802721, -46.57917, -25.28385),
        ]),
    'alanine_dipeptide': dict(
        e_scf=-492.49153626095654, origin=(0.291198, 0.142973, -0.088145),
        states=[
            (6.747879, 0.002675944, 0.001211075, 2.88498, 14.86869),
            (6.778513, 0.001823217, 0.000102620, -0.78632, -2.60065),
            (8.586176, 0.050072069, 0.021972715, -5.56921, -23.67218),
            (8.905128, 0.324598980, 0.156794856, -16.84919, -9.59852),
            (8.955956, 0.117540742, 0.026977559, 92.62554, 26.73236),
            (9.729420, 0.005300038, 0.008965537, 5.89780, -3.14693),
            (10.142060, 0.081030885, 0.012648587, -39.51111, -15.75959),
            (10.674564, 0.026239970, 0.026390844, -102.04315, -60.84677),
            (10.703139, 0.135762129, 0.129166296, 39.19577, 41.00415),
            (10.891314, 0.013823289, 0.001376617, 22.52376, 10.60494),
            (11.054750, 0.123020913, 0.145529159, 10.29760, 13.85307),
            (11.137359, 0.013897360, 0.017145692, -16.26232, -20.27113),
        ]),
    'ferrocene_twist12': dict(
        e_scf=-1646.31747722508635, origin=(0.0, -0.0, 0.0),
        states=[
            (1.389455, 0.000000000, 0.000000000, -0.00000, 0.00000),
            (1.389455, 0.000000000, 0.000000000, 0.00000, 0.00000),
            (1.672507, 0.000000013, 0.000000044, 0.29498, 0.53987),
            (1.672507, 0.000000013, 0.000000045, 0.29499, 0.54448),
            (3.933770, 0.000000008, 0.000000063, -0.03207, -0.09030),
            (3.933770, 0.000000008, 0.000000060, -0.03183, -0.08816),
            (8.169202, 0.000019537, 0.000022226, 3.70046, 3.94687),
            (8.169204, 0.000019600, 0.000022310, 3.70641, 3.95427),
            (8.212676, 0.005007518, 0.007457090, -2.74751, -3.35284),
            (8.212677, 0.005007507, 0.007456911, -2.74470, -3.34938),
            (8.245672, 0.000000001, 0.000000001, -0.00000, -0.00000),
            (8.245672, 0.000000000, 0.000000001, -0.00000, -0.00000),
        ]),
}


def host_rotatory(td_cpu, origin):
    """the same quantities from PySCF's own transition-moment functions."""
    mol = td_cpu.mol
    d = td_cpu.transition_dipole()
    v = td_cpu.transition_velocity_dipole()
    with mol.with_common_orig(origin):
        ints = mol.intor('int1e_cg_irxp', comp=3, hermi=2)
    lm = -td_cpu._contract_multipole(ints, hermi=False)
    e = td_cpu.e
    return (-.5 * np.einsum('nx,nx->n', d, lm),
            -.5 * np.einsum('nx,nx->n', v, lm) / e)


def groups(e_ev, tol=1e-3):
    """indices of (near-)degenerate states: per-state R of a degenerate
    level depends on the basis inside it, the sum does not."""
    out, cur = [], [0]
    for n in range(1, len(e_ev)):
        if e_ev[n] - e_ev[cur[-1]] < tol:
            cur.append(n)
        else:
            out.append(cur)
            cur = [n]
    return out + [cur]


def exact_cis(td_cpu, nstates):
    """host CIS by full diagonalisation of A (PySCF get_ab)."""
    a, _ = td_cpu.get_ab()
    no, nv = a.shape[:2]
    w, v = np.linalg.eigh(a.reshape(no * nv, no * nv))
    td_cpu.e = w[:nstates]
    td_cpu.xy = [(v[:, k].reshape(no, nv) * np.sqrt(.5), 0)
                 for k in range(nstates)]
    return td_cpu


def check_ecd(label, atom, xc, nstates, orca=None, exact=False,
              ncmp=6, orca_strict=True):
    mol = gto.M(atom=atom, basis='def2-svp', verbose=0)
    mf = rhf(mol, xc=xc, tight=xc is None)
    td = mf.TDA() if orca is not None or xc is None else mf.TDDFT()
    td.nstates = nstates
    # GPU4PySCF's Davidson drops corrections with |x|^2 < lindep (1e-12),
    # which stalls the residual near 1e-6; lower it to converge to 1e-9
    td.lindep = 1e-20
    td.conv_tol = 1e-9
    t = time.perf_counter()
    td.kernel()
    t_td = time.perf_counter() - t
    t = time.perf_counter()
    r = ecd.rotatory_strengths(td, verbose=0)
    dt = time.perf_counter() - t
    tdc = td.to_cpu()
    rl, rv = host_rotatory(tdc, r['origin'])
    err = max(abs(r['R_length'] - rl).max(), abs(r['R_velocity'] - rv).max())
    report(f'{label}: R(length), R(velocity) vs PySCF host moments',
           err < 1e-10, f'{err:.1e} a.u. (TD {t_td:.1f} s, ECD {dt:.2f} s; '
           f'TD converged {bool(np.all(td.converged))})')
    if exact:
        ex = exact_cis(td.to_cpu(), nstates)
        rl, rv = host_rotatory(ex, r['origin'])
        d = ex.transition_dipole()
        v = ex.transition_velocity_dipole()
        fl = 2. / 3 * ex.e * (d**2).sum(1)
        fv = 2. / 3 / ex.e * (v**2).sum(1)
        de = abs(r['e'] - ex.e).max()
        df = max(abs(r['f_length'] - fl).max(), abs(r['f_velocity'] - fv).max())
        dr = max(abs(r['R_length'] - rl).max(), abs(r['R_velocity'] - rv).max())
        report(f'{label}: vs exact CIS (full diagonalisation on the host)',
               de < 1e-10 and df < 1e-8 and dr < 1e-8,
               f'dE {de:.1e} Eh, df {df:.1e}, dR {dr:.1e} a.u.')
    df = max(abs(r['f_length'] - np.asarray(td.oscillator_strength(
        gauge='length'))).max(), abs(r['f_velocity'] - np.asarray(
            td.oscillator_strength(gauge='velocity'))).max())
    report(f'{label}: f(length), f(velocity) vs td.oscillator_strength',
           df < 1e-12, f'{df:.1e}')
    shifted = ecd.rotatory_strengths(td, origin=r['origin'] + [3., -2., 1.],
                                     verbose=0)
    dv = abs(shifted['R_velocity'] - r['R_velocity']).max()
    dl = abs(shifted['R_length'] - r['R_length']).max()
    report(f'{label}: velocity gauge origin independent',
           dv < 1e-10 * max(1, abs(r['R_velocity']).max()),
           f'shift 3.7 bohr: dR(vel) {dv:.1e}, dR(len) {dl:.1e} a.u.')
    if orca is None:
        report(f'{label}: R (1e-40 cgs) (info)', True,
               'len ' + ' '.join(f'{x:.3f}' for x in r['R_length_cgs'])
               + ' | vel ' + ' '.join(f'{x:.3f}' for x in r['R_velocity_cgs']))
        return r
    # ORCA: electric and magnetic origin at its centre of mass
    o_orca = np.asarray(orca['origin'])
    rm = ecd.rotatory_strengths(td, origin=o_orca, verbose=0)
    dcom = abs(ecd.gauge_origin(mol, 'mass') - o_orca).max()
    report(f'{label}: SCF energy, centre of mass vs ORCA',
           abs(mf.e_tot - orca['e_scf']) < 1e-8 and dcom < 2e-6,
           f'dE {mf.e_tot - orca["e_scf"]:+.1e} Eh, origin {dcom:.1e} bohr')
    ref = np.asarray(orca['states'])
    n = min(len(ref), len(rm['e']), ncmp)
    de = abs(rm['e_ev'][:n] - ref[:n, 0]).max()
    gs = [g for g in groups(ref[:n, 0]) if g[-1] < n]
    ours = np.c_[rm['f_length'], rm['f_velocity'], rm['R_length_cgs'],
                 rm['R_velocity_cgs']]
    dif = np.array([abs(ours[g].sum(axis=0) - ref[g, 1:].sum(axis=0))
                    for g in gs])
    df = dif[:, :2].max()
    dr = dif[:, 2:].max()
    rmax = abs(ref[:n, 3:]).max()
    deg = ('' if len(gs) == n else
           f', {n - len(gs)} degenerate pair(s) summed')
    ok = de < 5e-6
    if orca_strict:
        # ORCA's Davidson (12 roots, first 6 compared) leaves R to about
        # 1e-3 (1e-40 cgs) against the exact CIS; energies at 6 decimals
        # (and ~1e-7 Eh from the two SCF solutions)
        ok = ok and df < 1e-6 + 1e-5 * abs(ref[:n, 1:3]).max() \
            and dr < 2e-3 + 5e-5 * rmax
    else:
        deg += '; f and R info only (ORCA vs the exact CIS, see the doc)'
    report(f'{label}: CIS vs ORCA (E, f len/vel, R len/vel)', ok,
           f'dE {de:.1e} eV, df {df:.1e}, dR {dr:.1e} (max |R| {rmax:.2f}) '
           f'1e-40 cgs{deg}')
    return r


def section_ecd():
    print('4. ECD')
    check_ecd('(R)-methyloxirane CIS', MOX, None, 12,
              ORCA_ECD.get('methyloxirane'), exact=True)
    check_ecd('alanine dipeptide CIS', MOLS + 'alanine_dipeptide.xyz', None,
              12, ORCA_ECD.get('alanine_dipeptide'))
    # D5 ferrocene: the lowest d-d states have f ~ 1e-8, so their R rests
    # on tiny electric moments; the exact CIS is the reference there
    check_ecd('D5 ferrocene CIS', ferrocene_twisted(), None, 12,
              ORCA_ECD.get('ferrocene_twist12'), exact=True, ncmp=10,
              orca_strict=False)
    check_ecd('alanine dipeptide TDDFT B3LYP', MOLS + 'alanine_dipeptide.xyz',
              'b3lyp', 8)


if __name__ == '__main__':
    # python tests/test_adc_ecd.py [ecd] [adc]   (default: both)
    which = set(sys.argv[1:]) or {'ecd', 'adc'}
    if 'ecd' in which:
        section_ecd()
    if 'adc' in which:
        section_adc()
    print('FAILED: ' + ', '.join(fails) if fails else 'all passed')
    sys.exit(1 if fails else 0)
