"""End-to-end checks of projected CC, the all-weak limit and HF conventions."""
import json
from pathlib import Path
import re

import numpy as np
from pyscf import cc, gto, scf
import pytest

pytest.importorskip('cupy')
from electrolites.dlpno import led  # noqa: E402
from electrolites.dlpno_ccsd_t import DLPNO_CCSD_T  # noqa: E402
from electrolites.dlpno_mp2 import DLPNO_MP2  # noqa: E402
from electrolites.hfld import HFLD, _qro_energy  # noqa: E402

DATA = Path(__file__).parents[1] / 'benchmarks/data/hfld_orca7.json'
CASES = json.loads(DATA.read_text())['cases']
KW = dict(auxbasis='def2-svp-ri', E_CONVERGENCE=1e-11, R_CONVERGENCE=1e-9,
          MAXITER=100, uhf_stability=None)
FULL = dict(T_CUT_PNO=1e-14, T_CUT_PNO_MP2=1e-15, T_CUT_PAIRS_MP2=0.,
            T_CUT_DO=0., T_CUT_DO_IJ=0., T_CUT_PRE=0., T_CUT_MKN=0., T_CUT_MKN_PRE=0.,
            F_CUT=1e-12, T_CUT_DO_UV=0., T_CUT_CLMO=0., T_CUT_CPAO=0., T_CUT_DO_PRE=0.)


def close(x, y, tol=1e-8):
    np.testing.assert_allclose(x, y, rtol=0., atol=tol)


def make_case(name, rohf=False):
    xyz = CASES[name]['input'].split('* xyz')[1].splitlines()
    spin = int(xyz[0].split()[1])-1
    atoms = re.sub(r'\(\d+\)', '', ';'.join(xyz[1:-1]))
    mol = gto.M(atom=atoms, basis='def2-svp', spin=spin, verbose=0)
    mf = (scf.ROHF if rohf else scf.UHF if spin else scf.RHF)(mol)
    dm0 = scf.ROHF(mol).run(conv_tol=1e-11).make_rdm1() if spin and not rohf else None
    mf.max_cycle, mf.conv_tol, mf.conv_tol_grad = 150, 1e-12, 1e-8
    mf.kernel(dm0=dm0)
    assert mf.converged
    return mf


def check_exclusion(d):
    s = d.solver
    plan = s.fragment_plan
    blocked = plan.subsystem[:, None] == plan.subsystem
    close(d.dispersion[blocked], 0., 1e-14)
    close(d.excitations.intra, 0., 1e-14)
    if hasattr(s, 'T2'):
        for k, t in s.T2.items():
            if not s.doubles_mask[s._sp(k)]:
                close(t, 0., 1e-14)
    else:
        for p in np.flatnonzero(~s.doubles_mask):
            close(s.T[p], 0., 1e-14)


def projected_cc(s):
    """Project canonical DF-CCSD residuals in the full virtual space."""
    mf = s.mf
    nc, no = s.orb.ncore, mf.mol.nelec[0]
    loc = s.orb.C_lmo
    co, cv = mf.mo_coeff[:, nc:no], mf.mo_coeff[:, no:]
    u = co.T @ mf.get_ovlp() @ loc
    plan = s.fragment_plan
    groups = plan.subsystem[plan.lmo_fragments]
    allowed = groups[:, None] != groups
    ref = cc.CCSD(mf, frozen=nc).density_fit(auxbasis='def2-svp-ri')
    ref.conv_tol, ref.conv_tol_normt, ref.max_cycle = 1e-12, 1e-10, 150
    eri = ref.ao2mo()
    e = eri.mo_energy
    o, v = u.shape[1], cv.shape[1]

    def denom(occ):
        d = occ[:, None] - e[None, o:]
        return d[:, None, :, None]+d[None, :, None, :]

    canonical = denom(e[:o])
    local = denom(np.diag(u.T @ eri.fock[:o, :o] @ u))

    def rotate(t, x):
        return np.einsum('ijab,ix,jy->xyab', t, x, x, optimize=True)

    update = ref.update_amps

    def projected(t1, t2, eris):
        t1new, t2new = update(t1, t2, eris)
        # Apply the projector before reintroducing the denominator. A
        # canonical Jacobi step does not commute with occupied rotations.
        residual = rotate((t2new-t2)*canonical, u)
        residual[~allowed] = 0.
        return t1new, t2+rotate(residual/local, u.T)

    ref.update_amps = projected
    ref.kernel(t1=np.zeros((o, v)), t2=np.zeros((o, o, v, v)), eris=eri)
    assert ref.converged
    tau = rotate(ref.t2+np.einsum('ia,jb->ijab', ref.t1, ref.t1), u)
    tau[~allowed] = 0.
    y = led._boys(cv.T @ mf.mol.intor_symmetric('int1e_r', comp=3) @ cv)
    vir = cv @ y
    ij = ref.with_df.ao2mo((loc, vir, loc, vir), compact=False).reshape(o, v, o, v)
    values = (2*ij-ij.transpose(0, 3, 2, 1))*np.einsum(
        'ijab,ap,bq->ipjq', tau, y, y, optimize=True)
    population = vir*(mf.get_ovlp() @ vir)
    atom = np.array([population[a:b].sum(axis=0) for _, _, a, b in mf.mol.aoslice_by_atom()])
    particles = np.argmax([atom[plan.atom_fragment == k].sum(axis=0)
                           for k in range(plan.nfrag)], axis=0)
    pairs = np.zeros((plan.nfrag, plan.nfrag))
    for i, j in zip(*np.nonzero(allowed)):
        a, b = sorted(plan.lmo_fragments[[i, j]])
        pick = (particles[:, None] == a) & (particles == b)
        pairs[a, b] += values[i, :, j, :][pick | pick.T].sum()
    return values.sum(), pairs


@pytest.mark.parametrize('name', ['he2', 'hydrogen', 'water'])
def test_full_space_against_independent_projected_dfccsd(name):
    mf = make_case(name)
    d = HFLD(mf, led=True, T_CUT_PAIRS=0., **KW, **FULL)
    d.kernel()
    check_exclusion(d)
    ref, disp = projected_cc(d.solver)
    close(d.hf_led.energy, CASES[name+'_limit']['determinant'])
    close(d.solver.e['lccsd'], ref)
    close(d.dispersion, disp)
    close(d.e_tot, mf.e_tot+disp.sum())
    assert abs(d.solver.e['tot']-d.e_tot) > 1e-6
    assert np.linalg.norm(np.concatenate(d.solver.T1)) > 1e-6


@pytest.mark.parametrize('name', ['he2', 'hydrogen', 'water'])
def test_semicanonical_weak_only(name):
    mf = make_case(name)
    case = CASES[name+'_scweak']
    d = HFLD(mf, T_CUT_PAIRS=1e-3, ORCA_COMPAT=True, **KW, **FULL)
    d.kernel()
    assert d.solver.fragment_plan.weak_only
    assert 'ccsd' not in d.solver.e and d.hf_led is None
    close(d.e['strong'], 0.)
    close(d.e_corr, d.solver.e['lmp2'])
    close(d.e['ref'], case['hf'])
    # One occupied LMO per fragment fixes the occupied rotation in this
    # limit. The general semicanonical energy depends on the LMOs.
    if name != 'water':
        close(d.e_tot, case['total'])
        close(d.e_corr, case['dispersion'])


def test_grouping_changes_remaining_pairs_and_hf_subtraction():
    mf = make_case('trimer')
    d = HFLD(mf, **KW, **FULL)
    d.kernel()
    assert d.fragments == [[0, 1], [2, 3], [4, 5]]
    assert d.solver.opt['T_CUT_PNO'] == FULL['T_CUT_PNO']
    grouped = HFLD(mf, d.fragments, subsystems=[[0, 1], [2]],
                   c_lmo=d.solver.orb.C_lmo, led=True, **KW, **FULL)
    grouped.kernel()
    check_exclusion(grouped)
    close(grouped.dispersion[0, 1], CASES['two']['strong_pairs'][0])
    assert abs(d.dispersion[0, 1]) > 1e-6
    for calc in (d, grouped):
        ref, disp = projected_cc(calc.solver)
        close(calc.solver.e['lccsd'], ref)
        close(calc.dispersion, disp)
    assert not np.allclose(d.dispersion[:2, 2], grouped.dispersion[:2, 2], atol=1e-8, rtol=0.)
    close(grouped.hf_led.energy, CASES['two']['hf'])
    x = grouped.interaction([0, 0])
    close(x.isolated[0], make_case('hydrogen').e_tot)
    close(x.hf, mf.e_tot-x.isolated.sum())
    close(x.e_int, grouped.e_tot-x.isolated.sum())
    with pytest.raises(ValueError, match='one charge'):
        grouped.interaction([0, 0, 0])
    with pytest.raises(ValueError, match='assigned charge'):
        grouped.interaction([1, -1])


def test_uhf_qro_and_rohf():
    mf = make_case('oh')
    with pytest.raises(NotImplementedError, match='iterative LMP2'):
        HFLD(mf, strong_model='pair_domain', LMP2_MODE='semicanonical', **KW).kernel()
    d = HFLD(mf, led=True, **KW)
    d.kernel()
    check_exclusion(d)
    close(d.e['ref'], CASES['oh']['hf'])
    close(d.hf_led.energy, CASES['oh']['determinant'])
    close(d.e_tot, d.hf_led.energy+d.e['reference_shift']+d.dispersion.sum())
    assert abs(d.excitations.singles.sum()) > 1e-4
    assert abs(d.e['reference_shift']) > 1e-3
    assert d.e['strong'] < 0 and d.e['weak'] < 0
    q = HFLD(mf, reference='qro', c_lmo=d.solver.orb.C_lmo, **KW)
    q.kernel()
    close(q.e_corr, d.e_corr)
    close(q.e_tot, d.hf_led.energy+d.e_corr)
    close(q.e['ref'], _qro_energy(mf))
    x, y = d.interaction([0, 0]), q.interaction([0, 0])
    close(x.isolated[0], y.isolated[0])
    assert abs(x.isolated[1]-y.isolated[1]) > 1e-6
    close(x.e_int, d.e_tot-x.isolated.sum())
    close(y.e_int, q.e_tot-y.isolated.sum())
    ro = HFLD(make_case('oh', rohf=True), led=True, **KW)
    ro.kernel()
    check_exclusion(ro)
    close(ro.e['reference_shift'], 0.)
    close(ro.e_tot, ro.hf_led.energy+ro.dispersion.sum())


def test_guards_and_restart(monkeypatch):
    mf = make_case('he2')
    with pytest.raises(ValueError, match='converged'):
        HFLD(scf.RHF(mf.mol), strong_model='pair_domain').kernel()
    with pytest.raises(ValueError, match='strong_model'):
        HFLD(mf, strong_model='unknown')
    with pytest.raises(ValueError, match='two fragments'):
        HFLD(mf, [[0, 1]])
    with pytest.raises(ValueError, match='triples'):
        HFLD(mf, triples='t0')
    with pytest.raises(ValueError, match='UHF'):
        HFLD(mf, reference='qro').kernel()
    with pytest.raises(ValueError, match='two subsystems'):
        HFLD(mf, subsystems=[[0, 1]]).kernel()
    d = HFLD(mf, pno='normal', **KW)
    with pytest.raises(ValueError, match='first'):
        d.interaction([0, 0])
    d.kernel()
    assert d.solver.opt['T_CUT_PAIRS'] == 1e-4
    with monkeypatch.context() as m:
        m.setenv('DLPNO_CC_AMP', 'amplitudes.npz')
        with pytest.raises(NotImplementedError, match='partition'):
            d.kernel()
    assert d.e_tot is None and d.dispersion is None and d.solver is None
    mf.converged = False
    with pytest.raises(ValueError, match='converged'):
        d.kernel()


@pytest.mark.parametrize('name', ['he2', 'hydrogen', 'trimer', 'two'])
def test_rhf_pair_domain_defaults(name):
    groups = [[0, 1], [2]] if name == 'two' else None
    d = HFLD(make_case(name), subsystems=groups, strong_model='pair_domain', **KW)
    d.kernel()
    check_exclusion(d)
    s = d.solver
    assert s.opt['LMP2_MODE'] == 'semicanonical'
    close(s.e['lccsd'], CASES[name]['cc']['strong'])
    close(d.e_corr, CASES[name]['dispersion'])
    close(d.e_tot, CASES[name]['total'])
    assert s.pair_domains.external.any() == (name == 'trimer')


@pytest.mark.parametrize('name', ['he3_one_weak_limit', 'he3_two_weak_limit', 'water_limit'])
def test_pair_domain_full_guess_and_fixed_weak_energy(name):
    from benchmarks.hfld_pair_domains import inputs, run

    mf, groups, subsystems, options = inputs(name)
    d = HFLD(mf, groups, subsystems=subsystems, strong_model='pair_domain', **options)
    d.kernel()
    check_exclusion(d)
    s = d.solver
    graph = s.pair_domains
    assert not graph.external.any()
    assert graph.edges.sum() == 2*CASES[name]['cc']['pairs']
    for p in np.flatnonzero(~graph.edges):
        close(s.T[p], 0., 1e-14)
    close(s.e['lccsd'], CASES[name]['cc']['strong'])
    close(s.e['weak'], graph.weak.sum(), 1e-12)
    close(d.e['weak'], sum(CASES[name]['weak_pairs']))
    close(d.e_corr, run(name)['ld'])
    if name.startswith('he3'):
        close(d.e_corr, json.loads(DATA.read_text())['localization_control']['cases'][name]['dispersion'])


def test_pair_domain_all_weak_and_projected_reuse():
    mf = make_case('he2')
    d = HFLD(mf, strong_model='pair_domain', T_CUT_PAIRS=1e-3, **KW, **FULL)
    d.kernel()
    assert d.solver.fragment_plan.weak_only and 'ccsd' not in d.solver.e
    close(d.e_corr, CASES['he2_scweak']['dispersion'])
    projected = HFLD(mf, T_CUT_PAIRS=0., **KW, **FULL)
    projected.kernel()
    assert projected.solver.pair_domains is None
    close(projected.solver.e['lccsd'], projected_cc(projected.solver)[0])


@pytest.mark.parametrize('term, cuts', [('dipole', dict(T_CUT_DO_IJ=1., T_CUT_PRE=1.)),
                                         ('sc_lmp2', dict(T_CUT_PAIRS_MP2=1.))])
def test_screened_pair_corrections_respect_subsystems(term, cuts):
    d = HFLD(make_case('trimer'), subsystems=[[0, 1], [2]], **KW, **cuts)
    d.kernel()
    plan = d.solver.fragment_plan
    assert plan.weak_only and 'ccsd' not in d.solver.e
    assert abs(d.e_corr) > 1e-8
    close(d.dispersion[0, 1], 0., 1e-14)
    close(d.dispersion, plan.pair_terms[term], 1e-12)


def test_public_gpu_entry_and_automatic_partition():
    import electrolites
    from gpu4pyscf import scf as gpu_scf

    electrolites.enable('hfld')
    mol = make_case('he2').mol
    mf = gpu_scf.RHF(mol).density_fit(auxbasis='def2-universal-jkfit').run(conv_tol=1e-12)
    d = mf.HFLD(**KW)
    d.kernel()
    assert d.fragments == [[0], [1]]
    assert d.solver.opt['T_CUT_PAIRS'] == 1e-5
    assert d.solver.opt['T_CUT_PNO'] == 3.33e-7
    close(d.e_tot, mf.e_tot+d.e_corr)
    for cls in (DLPNO_MP2, DLPNO_CCSD_T):
        assert cls(mf, fragments='auto').opts['fragments'] == d.fragments


def full_uhf(s):
    """DF-UCCSD in one shared localized spatial basis, projecting each spin block."""
    mol = s.mol
    na, nb = mol.nelec
    nc = s.orb.ncore
    c = s.C_ref[:, na:]
    dipoles = mol.intor_symmetric('int1e_r', comp=3)
    v = c @ led._boys(c.T @ dipoles @ c)
    mo = np.column_stack((s.C_ref[:, :nc], s.orb.C_lmo, v))
    mf = scf.UHF(mol)
    mf.mo_coeff = np.array([mo, mo])
    mf.mo_occ = np.array([np.arange(mol.nao) < n for n in (na, nb)], float)
    mf.e_tot = s.e_ref
    mf.converged = True
    ref = cc.UCCSD(mf, frozen=nc).density_fit(auxbasis='def2-svp-ri')
    ref.conv_tol, ref.conv_tol_normt, ref.max_cycle = 1e-12, 1e-10, 600
    eri = ref.ao2mo()
    first_b = mol.aoslice_by_atom()[2, 2]
    labels = (mo[:first_b]*(mf.get_ovlp() @ mo)[:first_b]).sum(axis=0) < .5
    blocks = [(0, 0), (0, 1), (1, 1)]
    occ = [mo[:, nc:n] for n in (na, nb)]
    vir = [mo[:, n:] for n in (na, nb)]
    h = [labels[nc:n] for n in (na, nb)]
    p = [labels[n:] for n in (na, nb)]
    update = ref.update_amps

    def projected(t1, t2, eris):
        singles, doubles = update(t1, t2, eris)
        for t, (i, j) in zip(doubles, blocks):
            t[h[i][:, None] == h[j]] = 0.
        return singles, doubles

    ref.update_amps = projected
    _, t1, t2 = ref.init_amps(eri)
    ref.kernel(t1=tuple(np.zeros_like(t) for t in t1),
               t2=tuple(np.zeros_like(t) for t in t2), eris=eri)
    assert ref.converged
    e = ld = 0.
    for t, (i, j) in zip(ref.t2, blocks):
        g = ref.with_df.ao2mo((occ[i], vir[i], occ[j], vir[j]), compact=False)
        g = g.reshape(t.shape[0], t.shape[2], t.shape[1], t.shape[3]).transpose(0, 2, 1, 3)
        prod = np.einsum('ia,jb->ijab', ref.t1[i], ref.t1[j])
        tau = t+prod if i != j else .5*(t+prod-prod.swapaxes(2, 3))
        values = (tau*g)[h[i][:, None] != h[j]]
        e += values.sum()
        ld += values[:, p[i][:, None] != p[j]].sum()
    for t, f in zip(ref.t1, (eri.focka, eri.fockb)):
        e += np.sum(t*f[:len(t), len(t):])
    return e, ld


@pytest.mark.parametrize('factory', [scf.ROHF, scf.UHF])
def test_full_open_shell_against_projected_dfuccsd(factory):
    mol = gto.M(atom='H 0 0 0; H 0 0 .74; H .2 0 2.35', spin=1, basis='def2-svp', verbose=0)
    mf = factory(mol).run(conv_tol=1e-12)
    kw = dict(KW, E_CONVERGENCE=1e-12, R_CONVERGENCE=1e-10, MAXITER=150)
    d = HFLD(mf, T_CUT_PAIRS=0., MIN_PNOS=10000, **kw, **FULL)
    d.kernel()
    assert d.fragments == [[0, 1], [2]]
    check_exclusion(d)
    ref, disp = full_uhf(d.solver)
    close(d.solver.e['lccsd'], ref)
    close(d.e_corr, disp)


@pytest.mark.parametrize('name, localizer', [('water', 'boys'), ('water_limit', 'boys_scdm')])
def test_water_interfragment_mechanisms(name, localizer):
    from benchmarks.hfld_pair_domains import inputs

    mf, groups, _, options = inputs(name)
    d = HFLD(mf, groups, strong_model='pair_domain', led_localizer=localizer, **options)
    d.kernel()
    x = d.excitations
    assert len(x.interfragment) == 16
    close(x.local_dipole + x.cross, x.dispersion, 1e-11)
    close(d.e_corr, CASES[name]['dispersion'])
    close(d.solver.e['lccsd'], CASES[name]['cc']['strong'])
    if name == 'water':
        assert sum(map(len, d.solver.T1)) == 162


@pytest.mark.parametrize('rohf', [True, False])
def test_open_shell_interfragment_mechanisms(rohf):
    mf = make_case('oh', rohf=rohf)
    d = HFLD(mf, led_localizer='boys_scdm', **KW)
    d.kernel()
    x = d.excitations
    assert x.interfragment and abs(x.singles.sum()) > 0
    close(x.dispersion, x.local_dipole + x.cross, 1e-11)
    close(x.pairs.sum(), sum(p.energy for p in x.interfragment.values()) + x.singles.sum())
    close(d.e_corr, x.dispersion.sum() + d.weak.sum())


@pytest.mark.parametrize('name', ['heh', 'hehshort', 'heh2', 'water_limit_pm', 'water_pm'])
def test_pair_domain_orca_components(name):
    from benchmarks.hfld_led import run

    row = run(name, gpu=True)
    assert row['components_passed'], row['errors']


@pytest.mark.parametrize('rohf, cut, count', [
    (True, 0., 3), (False, 0., 3), (True, 2e-4, 1), (False, 2e-4, 1), (False, 1., 0),
])
def test_open_shell_pair_graph_against_host(rohf, cut, count):
    from benchmarks.hfld_led import calculate, inputs

    mf, _, opts = inputs('heh2', rohf=rohf)
    opts['T_CUT_PAIRS'] = cut
    groups = [[0], [1], [2]]
    host, ref, energy = calculate(mf, groups, opts, gpu=False, localizer='boys')
    s, x, ld = calculate(mf, groups, opts, gpu=True, localizer='boys')
    close(ld, energy)
    close(x.pairs, ref.pairs)
    close(x.local_dipole, ref.local_dipole)
    close(x.cross, ref.cross)
    close(s.fragment_plan.weak_dispersion, host.fragment_plan.weak_dispersion)
    assert s.fragment_plan.weak_only == (count == 0)
    if count:
        assert s.pair_domains.edges.sum() == 2*count
        assert s.pair_domains.external.sum() == (6 if count == 3 else 0)
        close(s.e['weak'], s.pair_domains.weak.sum(), 1e-12)
        close(s.e['lccsd'], host.e['lccsd'])
    else:
        close(ld, s.e['lmp2'], 1e-12)
