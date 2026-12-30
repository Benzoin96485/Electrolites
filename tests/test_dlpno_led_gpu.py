"""End-to-end LED checks against ORCA 7 outputs and fresh monomer solves."""
from dataclasses import replace
import json
from pathlib import Path
import re

import numpy as np
import pytest
from pyscf import gto, scf

pytest.importorskip('cupy')
from electrolites.dlpno import led  # noqa: E402
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T  # noqa: E402
from electrolites.dlpno_mp2 import DLPNO_MP2  # noqa: E402

DATA = Path(__file__).parents[1] / 'benchmarks/data/led_orca7.json'
CASES = json.loads(DATA.read_text())['cases']
KW = dict(pno='tight', auxbasis='def2-svp-ri', E_CONVERGENCE=1e-10,
          R_CONVERGENCE=1e-8, MAXITER=100)


def make_case(name):
    case = CASES[name]
    xyz = case['input'].split('* xyz')[1].splitlines()
    spin = int(xyz[0].split()[1])-1
    atoms = xyz[1:-1]
    groups = [[i for i, row in enumerate(atoms) if f'({f+1})' in row]
              for f in range(len(case['intra']))]
    mol = gto.M(atom=re.sub(r'\(\d+\)', '', ';'.join(atoms)), basis='def2-svp', spin=spin, verbose=0)
    mf = (scf.UHF if spin else scf.RHF)(mol)
    dm0 = scf.ROHF(mol).run(conv_tol=1e-11).make_rdm1() if spin else None
    mf.max_cycle, mf.conv_tol, mf.conv_tol_grad = 150, 1e-12, 1e-8
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf, groups


def close(x, y, tol=1e-8):
    np.testing.assert_allclose(x, y, rtol=0., atol=tol)


@pytest.mark.parametrize('name', ['he2', 'hydrogen', 'trimer', 'water', 'nehe', 'oh'])
def test_orca_reference_and_interaction(name):
    mf, groups = make_case(name)
    case = CASES[name]
    d = DLPNO_CCSD_T(mf, fragments=groups, led=True, **KW)
    d.kernel()
    r = d.led
    close(r.e_tot, d.e_tot)
    close(r.e_corr, d.e_corr, 1e-10)
    close(r.reference.energy, case['e0'])
    fit = led.fitted_reference(d)
    close(fit.energy, case['e_led'])
    pairs = np.triu_indices(len(groups), 1)
    # These systems have matching occupied assignments. Localized orbital
    # rotations differ in Ne-He and the QRO doublet. Compare totals there.
    if name not in ('nehe', 'oh'):
        close(fit.intra, case['intra'])
        close(fit.electrostatic[pairs], case['electrostatic'])
        close(fit.exchange[pairs], case['exchange'])
    if name == 'oh':
        assert d.solver.reference == 'qro'
        assert abs(mf.e_tot-r.reference.energy) > 1e-3
        assert abs(r.strong.singles.sum()) > 1e-8
    if name == 'he2':
        close(r.reference.electrons, [[1, 1], [1, 1]])
        close(r.strong.charge_transfer[0, 1], r.strong.charge_transfer[1, 0])
        close(r.strong.intra[0], r.strong.intra[1])
    close(r.strong.pairs.sum(), d.e['lccsd'], 1e-10)
    if name == 'nehe':
        # At this separation the Electrolites prescreen leaves no strong
        # interfragment pair. All dispersion comes from the weak channel.
        close(r.strong.pairs[0, 1], 0.)
        close(r.dispersion, np.triu(r.weak, 1))
    else:
        assert r.strong.dispersion.sum() < 0.
    assert r.dispersion.sum() < 0.
    close(sum(r.triples.values()), d.e['t'], 1e-10)
    x = led.interaction(d, charges=[0]*len(groups))
    close(x.e_int, d.e_tot-sum(m.energy for m in x.monomers))
    close(sum(x.components.values()), x.e_bind, 1e-10)
    close(x.e_bind, x.e_int, 1e-10)
    if name == 'trimer':
        assert abs(x.three_center[0, 1, 2]) > 1e-9
        with pytest.raises(ValueError, match='three_center'):
            x.fp_led()
    for mode in ('absolute', 'signed'):
        fp = x.fp_led(weights=mode, three_center='equal')
        close(fp.total.sum(), x.e_int, 1e-10)
        close(fp.ref_preparation.sum(), np.trace(x.ref), 1e-10)
        close(fp.corr_preparation.sum(), np.trace(x.ccsd+x.triples), 1e-10)


def test_monomer_identity_relaxation_and_relabeling():
    mf, groups = make_case('hydrogen')
    kw = dict(KW, triples=None, led=True, ORCA_COMPAT=True)
    d = DLPNO_CCSD_T(mf, fragments=groups, **kw)
    d.kernel()
    with pytest.raises(ValueError, match='charge'):
        led.interaction(d, charges=[-1, 1])
    x = led.interaction(d, charges=[0, 0])
    a, b = x.monomers
    for change, message in ((dict(nelec=(2, 0)), 'spin'), (dict(method=()), 'matching'),
                            (dict(basis=()), 'basis'), (dict(coords=2*a.coords), 'geometry')):
        with pytest.raises(ValueError, match=message):
            led.interaction(d, [replace(a, **change), b])
    relaxed = gto.M(atom='H 0 0 0; H 0 0 .72', basis='def2-svp', verbose=0)
    m = DLPNO_CCSD_T(scf.RHF(relaxed).run(conv_tol=1e-12), triples=None, ORCA_COMPAT=True, **KW)
    m.kernel()
    y = led.interaction(d, [a, b], relaxed=[m, m])
    close(y.e_bind, d.e_tot-2*m.e_tot)
    close(y.strain, [a.energy-m.e_tot, b.energy-m.e_tot])
    close(y.fp_led().total[0, 1], x.e_int)
    rev = DLPNO_CCSD_T(mf, fragments=groups[::-1], c_lmo=d.solver.orb.C_lmo, **kw)
    rev.kernel()
    close(led.interaction(rev, [b, a]).e_int, x.e_int)
    close(rev.led.strong.charge_transfer, d.led.strong.charge_transfer[::-1, ::-1])


def test_guards_and_uncorrelated_contact():
    mf, groups = make_case('water')
    with pytest.raises(ValueError, match='two fragments'):
        DLPNO_CCSD_T(mf, led=True)
    with pytest.raises(NotImplementedError, match='CCSD'):
        DLPNO_MP2(mf, fragments=groups, led=True)
    with pytest.raises(NotImplementedError, match='uniform'):
        DLPNO_CCSD_T(mf, led=True, fragments=groups, ORCA_COMPAT=True,
                     pair_levels={(0, 1): 'loose'}).kernel()
    d = DLPNO_CCSD_T(mf, led=True, fragments=groups, triples=None, **KW,
                     pair_levels={(0, 1): dict(T_CUT_DO_IJ=1., T_CUT_PRE=1.)})
    with pytest.raises(ValueError, match='first'):
        led.interaction(d, charges=[0, 0])
    d.kernel()
    dipole = d.fragment_energies.pair_terms['dipole'][0, 1]
    assert abs(dipole) > 1e-8
    close(d.led.strong.dispersion, 0.)
    close(d.led.dispersion[0, 1], dipole)
    mf.converged = False
    with pytest.raises(ValueError, match='converged SCF'):
        d.kernel()
    assert d.led is None and d.e_tot is None


@pytest.mark.parametrize('name', ['he2', 'hydrogen', 'water'])
def test_small_cutoffs_against_canonical_ccsd(name):
    from pyscf import cc

    mf, groups = make_case(name)
    data = json.loads(DATA.read_text())
    case = data['small_cutoffs'][name]
    cuts = dict(T_CUT_PNO=1e-14, T_CUT_PNO_MP2=1e-15, T_CUT_PAIRS=0., T_CUT_PAIRS_MP2=0.,
                T_CUT_DO=0., T_CUT_DO_IJ=0., T_CUT_PRE=0., T_CUT_MKN=0., T_CUT_MKN_PRE=0.,
                F_CUT=1e-12, T_CUT_DO_UV=0., T_CUT_CLMO=0., T_CUT_CPAO=0., T_CUT_DO_PRE=0.)
    d = DLPNO_CCSD_T(mf, led=True, fragments=groups, triples=None, pno='tight',
                     auxbasis='def2-svp-ri', E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-10,
                     R_CONVERGENCE_MAX=1e-10, MAXITER=100, **cuts)
    d.kernel()
    nc = d.solver.orb.ncore
    canonical = cc.CCSD(mf, frozen=nc).density_fit(auxbasis='def2-svp-ri')
    canonical.conv_tol, canonical.conv_tol_normt, canonical.max_cycle = 1e-12, 1e-10, 150
    canonical.kernel()
    assert canonical.converged
    close(d.e_corr, canonical.e_corr)
    if name != 'water':
        close(d.e_corr, case['ccsd'])
        close(d.led.strong.dispersion[0, 1], case['strong_disp'])

    # Reuse exactly the same amplitudes. Compare against the original
    # dispersion and independently against a tighter ORCA localization.
    with mf.mol.with_common_orig(mf.mol.atom_coords().mean(axis=0)):
        dipoles = mf.mol.intor_symmetric('int1e_r', comp=3)
    x = led._strong(d.solver, dipoles, led_localizer='boys_scdm')
    close(x.pairs, d.led.strong.pairs, 1e-10)
    close(x.dispersion[0, 1], case['strong_disp'])
    tight = data['localization_controls'][name+'_tight_led']
    close(x.dispersion[0, 1], tight['strong_disp'])
    if name == 'water':
        # ORCA drops a PNO in some pairs at 1e-14. The independent
        # zero-cutoff control has the same virtual ranks as this run.
        full = data['localization_controls']['water_nopno_tight_led']
        assert all(a.shape[1] == full['mean_pnos'] for a in d.solver.X)
        close(d.e_corr, full['ccsd'])
    else:
        close(x.intra, tight['strong_intra'])
        close(x.charge_transfer[[0, 1], [1, 0]], tight['ct'])

    # Independent full-space contraction in one common virtual basis,
    # without pair transformations, pair screens or the LED class reducer.
    nocc = mf.mol.nelec[0]
    co, cv = mf.mo_coeff[:, nc:nocc], mf.mo_coeff[:, nocc:]
    loc = d.solver.orb.C_lmo
    x = co.T @ mf.get_ovlp() @ loc
    y = led._boys(cv.T @ mf.mol.intor_symmetric('int1e_r', comp=3) @ cv)
    vir = cv @ y
    o, v = x.shape[1], y.shape[1]
    eri = canonical.with_df.ao2mo((loc, vir, loc, vir), compact=False).reshape(o, v, o, v)
    tau = canonical.t2 + np.einsum('ia,jb->ijab', canonical.t1, canonical.t1)
    tau = np.einsum('ijab,ix,jy,ap,bq->xpyq', tau, x, x, y, y, optimize=True)
    values = (2*eri-eri.transpose(0, 3, 2, 1))*tau
    close(values.sum(), canonical.e_corr)
    boundary = mf.mol.aoslice_by_atom()[len(groups[0]), 2]
    particles = (vir[:boundary]*(mf.get_ovlp() @ vir)[:boundary]).sum(axis=0) < .5
    holes = d.fragment_energies.lmo_fragments
    count_h = holes[:, None, None, None]+holes[None, None, :, None]
    count_p = particles[:, None].astype(int)+particles[None, :]
    count_p = count_p[None, :, None, :]
    close(d.led.strong.dispersion[0, 1], values[(count_h == 1) & (count_p == 1)].sum())
    close(d.led.strong.charge_transfer[0, 1], values[count_h < count_p].sum())
    close(d.led.strong.charge_transfer[1, 0], values[count_h > count_p].sum())


def test_public_gpu4pyscf_entry_point():
    import electrolites
    from gpu4pyscf import scf as gscf

    electrolites.enable('dlpno')
    ref, groups = make_case('water')
    mf = gscf.RHF(ref.mol).density_fit(auxbasis='def2-universal-jkfit').run(conv_tol=1e-12)
    d = mf.DLPNO_CCSD_T(led=True, fragments=groups, auxbasis='def2-svp-ri', triples=None)
    d.kernel()
    result = led.interaction(d, charges=[0, 0])
    close(d.led.e_tot, d.e_tot)
    close(result.fp_led().total.sum(), result.e_int, 1e-10)


@pytest.mark.parametrize('name, localizer', [('he2', 'pipek_mezey'), ('oh', 'boys_scdm')])
def test_localizer_preserves_interfragment_ledger(name, localizer):
    mf, groups = make_case(name)
    d = DLPNO_CCSD_T(mf, fragments=groups, led=True, triples=None,
                     led_localizer=localizer, **KW)
    d.kernel()
    x = d.led.strong
    assert x.localizer == localizer and x.interfragment
    close(x.local_dipole + x.cross, x.dispersion, 1e-11)
    close(sum(pair.energy for pair in x.interfragment.values()), x.pairs[0, 1], 1e-11)
    close(d.led.e_tot, d.e_tot)


def test_spin_block_monomer_convention_is_carried_and_checked():
    mf, groups = make_case('oh')
    d = DLPNO_CCSD_T(mf, fragments=groups, led=True, triples=None,
                     qro_fock='spin_blocks', **KW)
    d.kernel()
    x = led.interaction(d, charges=[0, 0])
    closed, radical = x.monomers
    close(x.e_int, d.e_tot-closed.energy-radical.energy)
    assert 'qro_fock' not in closed.method[-1]
    assert radical.method[-1]['qro_fock'] == 'spin_blocks'
    cuts = dict(radical.method[-1])
    cuts.pop('qro_fock')
    mismatch = replace(radical, method=(*radical.method[:-1], cuts))
    with pytest.raises(ValueError, match='matching reference'):
        led.interaction(d, [closed, mismatch])
    d.solver.qro_fock = 'average'
    with pytest.raises(RuntimeError, match='QRO Fock convention'):
        led.interaction(d, [closed, mismatch])
