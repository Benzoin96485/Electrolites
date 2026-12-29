"""NEVPT2 on selected-CI references (``electrolites.sci_nevpt2``).

References: dense operator matrices in the active space for the strings,
explicit first-order functions in the full determinant space (``mrpt2_ref``)
for the energies, PySCF's SC-NEVPT2 in the exact limit, and stored ORCA 7.0.0
energies for ORCA's own configurations.
"""
import json
import os

import numpy as np
import pytest

from pyscf import gto, mcscf, mrpt, scf

from electrolites import mrpt2_ref, mrpt2_sym, sci_nevpt2
from electrolites.caspt2_gpu import ORCA_NAMES
from electrolites.sci_nevpt2 import SCINEVPT2, truncate
from electrolites.selected_ci import Dets, SCIvector, SelectedCI, to_fci

DATA = os.path.join(os.path.dirname(__file__), '..', 'benchmarks', 'data',
                    'sci_nevpt2_orca7.json')
CH2 = 'C 0 0 .1; H 0 .98 -.55; H .05 -.98 -.5'
NH2 = 'N 0 0 0; H .1 .98 -.55; H .05 -.98 -.5'


def has_gpu():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def casci(atom, ncas, nelec, tgen, tvar=None, basis='sto-3g', spin=0, **options):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = (scf.ROHF(mol) if spin else scf.RHF(mol)).run(conv_tol=1e-12)
    mc = mcscf.CASCI(mf, ncas, nelec)
    mc.fcisolver = SelectedCI(mol, tgen=tgen, tvar=.1*tgen if tvar is None else tvar, **options)
    mc.fcisolver.conv_tol = 1e-13
    mc.kernel()
    return mc


def run(mc, **options):
    ci = options.pop('ci', None)
    pt = SCINEVPT2(mc, **options)
    pt.verbose = 0
    pt.kernel(ci=ci)
    return pt


def random_vector(norb, nelec, number, seed):
    """A random vector on a random spin-complete list, and symmetric integrals."""
    rng = np.random.default_rng(seed)
    from pyscf.fci import cistring
    a, b = (np.asarray(cistring.make_strings(range(norb), n)) for n in nelec)
    dets = Dets(rng.choice(a, number), rng.choice(b, number)).spin_complete()
    c = rng.normal(size=len(dets))
    h = rng.normal(size=(norb,)*2)
    g = rng.normal(size=(norb,)*4)
    for p in ((1, 0, 2, 3), (0, 1, 3, 2), (2, 3, 0, 1)):
        g = g+g.transpose(p)
    return SCIvector(c/np.linalg.norm(c), dets), h+h.T, .1*g


@pytest.mark.parametrize('norb,nelec', [(4, (2, 2)), (5, (3, 1)), (5, (3, 4))])
@pytest.mark.parametrize('parts', [1, 3])
def test_strings_against_dense_operators(norb, nelec, parts, monkeypatch):
    c, h, g = random_vector(norb, nelec, 4, norb)
    if parts > 1:
        monkeypatch.setattr(sci_nevpt2, '_jobs', lambda work, limit: [
            (i, p, parts) for i in range(len(work)) for p in range(parts)])
    s, e, n = sci_nevpt2.dyall_strings(c, h, g, norb, nelec, reduced=True)
    ref = mrpt2_sym.ActiveData(0, norb, 0, to_fci(c, norb, nelec), nelec, h, h, g)
    assert len(c) < ref.c.size
    assert abs(e-ref.eH) < 1e-11
    for kinds, x in s.items():
        assert np.max(abs(x-ref.string(kinds))) < 1e-10*max(1, np.max(abs(x))), kinds
    plain, _, _ = sci_nevpt2.dyall_strings(c, h, g, norb, nelec)
    for kinds, x in plain.items():
        assert np.max(abs(x-s[kinds])) < 1e-10*max(1, np.max(abs(x))), kinds


def strongly_contracted(ref):
    """SC energies per class without a metric: P_e H|0> is the part of H|0>
    with the external occupation e."""
    from pyscf.fci import cistring
    sp, nc = ref.full_space(), ref.ncore
    ext = [p for p in range(ref.norb) if p < nc or p >= nc+ref.ncas]
    occ = [np.array([[int(s) >> p & 1 for p in ext]
                     for s in cistring.make_strings(range(ref.norb), n)]) for n in ref.nelec]
    occ = (occ[0][:, None]+occ[1][None]).reshape(-1, len(ext))
    keys, label = np.unique(occ, axis=0, return_inverse=True)
    hc = sp.apply_2e(ref.h1, ref.eri, ref.c0).ravel()
    names = {(1, 0): 'A', (2, 0): 'B', (0, 1): 'C', (1, 1): 'D', (2, 1): 'E', (0, 2): 'F',
             (1, 2): 'G', (2, 2): 'H'}
    out = dict.fromkeys('ABCDEFGH', 0.)
    for k, key in enumerate(keys):
        name = names.get((2*nc-key[:nc].sum(), key[nc:].sum()))
        v = np.where(label.ravel() == k, hc, 0.)
        if name and v @ v > 1e-24:
            out[name] -= (v @ v)**2/(v @ ref.h0_dyall(v[None])[0].ravel())
    return out


def commutator(ref, S, B, V):
    """SC energies with <P|[H_D, Q]|0> = <P|H_D - E0|Q> - <P|Q (H_D - E0)|0>."""
    sp, vec = ref.full_space(), ref.vectors()
    r0 = ref.h0_dyall(ref.c0.ravel()[None])[0].reshape(ref.c0.shape)
    ops = mrpt2_ref.class_operators(ref.ncore, ref.ncas, ref.nvir)
    nocc = ref.ncore+ref.ncas
    out = {}
    for k, op in ops.items():
        sets = {}
        for n, o in enumerate(op):
            key = tuple(sorted(p for e in o for p in e if p < ref.ncore or p >= nocc))
            sets.setdefault(key, []).append(n)
        out[k] = 0.
        for idx in sets.values():
            x = np.array([sp.apply(*op[n][0], sp.apply(*op[n][1], r0)).ravel() for n in idx])
            s = S[k][np.ix_(idx, idx)]
            b = B[k, k][np.ix_(idx, idx)]-vec[k][idx] @ x.T
            # the threshold of the module: the residual depends on the coefficients
            x = mrpt2_ref.orthonormal_basis(s, 1e-10, False)
            c = x @ (x.T @ V[k][idx])
            norm = c @ s @ c
            if norm > 1e-20:
                out[k] -= norm**2/(c @ b @ c)
    return out


@pytest.mark.parametrize('atom,spin,ncas,nelec,tgen', [
    (CH2, 0, 4, (2, 2), 3e-2), (CH2, 2, 5, (3, 1), 1e-2), (NH2, 1, 5, (3, 2), 2e-2)])
def test_energies_against_determinants(atom, spin, ncas, nelec, tgen):
    mc = casci(atom, ncas, nelec, tgen, spin=spin)
    c = to_fci(mc.ci, ncas, nelec)
    assert np.count_nonzero(c) < .6*c.size
    full, reduced = run(mc), run(mc, rank='reduced')
    # canonical core and virtual orbitals: SC depends on them
    ref = mrpt2_ref.Reference(mc.mol, full.mo_coeff, c, mc.ncore, ncas, nelec)
    S, B, V = ref.build('dyall')
    assert abs(full.e_ref-ref.energy_ref()) < 1e-10
    assert abs(full.e_ref-mc.e_tot) < 1e-10
    e, classes = mrpt2_ref.solve(S, B, V, coupled=False, thresh=1e-6, scaled=False)
    sc = strongly_contracted(ref)
    com = commutator(ref, S, B, V)
    for k in classes:
        assert abs(full.e_class[k]-classes[k]) < 1e-10, k
        assert abs(full.e_class_sc[k]-sc[k]) < 1e-10, k
        assert abs(reduced.e_class_sc[k]-com[k]) < 1e-8, k
    assert abs(full.e_corr-reduced.e_corr) > 1e-5
    # the full-rank denominators are bounded by the energies of the ions
    assert all(full.lowest[k] > 0 for k in 'ABCF' if k in full.lowest)


def test_exact_limit():
    mc = casci('N 0 0 0; N 0 0 1.4', 6, 6, 0., 0., basis='6-31g')
    full, reduced = run(mc), run(mc, rank='reduced')
    for k in full.e_class:
        assert abs(full.e_class[k]-reduced.e_class[k]) < 1e-8
        assert abs(full.e_class_sc[k]-reduced.e_class_sc[k]) < 1e-8
    ref = mcscf.CASCI(mc._scf, 6, 6)
    ref.fcisolver.conv_tol = 1e-13
    ref.kernel(full.mo_coeff)
    pt = mrpt.NEVPT(ref)
    pt.canonicalized = True
    pt.mo_coeff, pt.mo_energy, pt.ci = full.mo_coeff, full.mo_energy, ref.ci
    assert abs(full.e_corr_sc-pt.kernel()) < 1e-8
    assert abs(full.e_tot-mc.e_tot-full.e_corr) < 1e-10


def test_threshold_convergence():
    e = {}
    for t in (1e-2, 1e-3, 1e-4, 0.):
        mc = casci('O 0 0 0; H 0 .757 .587; H 0 -.757 .587', 8, 8, t, 1e-3*t, basis='6-31g')
        full = run(mc)
        e[t] = np.array([mc.e_tot, full.e_tot, full.e_tot_sc])
    err = {t: abs(x-e[0.]) for t, x in e.items()}
    assert np.all(err[1e-4] < err[1e-3]) and np.all(err[1e-3] < err[1e-2])
    # NEVPT2 recovers part of the energy missing in the reference
    assert err[1e-2][1] < err[1e-2][0]
    assert np.all(err[1e-4] < 1e-4)


def test_size_consistency():
    atoms = ('Be 0 0 0; H 0 .4 1.9; H 0 -.3 -2.0',
             'Be 0 0 1000; H 0 .4 1001.6; H 0 -.3 998.2')
    parts = [casci(x, 5, 4, 1e-2, 1e-4, basis='6-31g', ss=0) for x in atoms]
    nao = parts[0].mol.nao
    mo, col = np.zeros((2*nao,)*2), 0
    for s in (slice(0, 1), slice(1, 6), slice(6, nao)):
        for f in (0, 1):
            x = parts[f].mo_coeff[:, s]
            mo[f*nao:(f+1)*nao, col:col+x.shape[1]] = x
            col += x.shape[1]
    mol = gto.M(atom=';'.join(atoms), basis='6-31g', verbose=0)
    mc = mcscf.CASCI(scf.RHF(mol), 10, 8)
    mc.fcisolver, mc.mo_coeff = SelectedCI(mol), mo
    p, q = (x.ci.dets for x in parts)
    a, b = ((x[:, None] | (y[None] << 5)).ravel() for x, y in ((p.a, q.a), (p.b, q.b)))
    dets = Dets(a, b).spin_complete()
    c = np.zeros(len(dets))
    c[dets.find(a, b)] = np.outer(parts[0].ci, parts[1].ci).ravel()
    c = SCIvector(c, dets)
    defect = {}
    for rank in ('full', 'reduced'):
        x, y, z = run(mc, rank=rank, ci=c), run(parts[0], rank=rank), run(parts[1], rank=rank)
        assert abs(x.e_ref-y.e_ref-z.e_ref) < 1e-9
        defect[rank] = (abs(x.e_corr-y.e_corr-z.e_corr),
                        abs(x.e_corr_sc-y.e_corr_sc-z.e_corr_sc))
    assert defect['full'][1] < 1e-10                    # SC: exactly additive
    assert defect['full'][0] < 3e-6                     # FIC: relaxation of the reference
    assert defect['reduced'][0] > 1e-3 and defect['reduced'][1] > 1e-6


def test_truncated_reference():
    mc = casci('O 0 0 0; H 0 .757 .587; H 0 -.757 .587', 6, 8, 1e-4, 1e-8, basis='6-31g')
    c = truncate(mc.ci, 1e-4)
    assert len(c) < len(mc.ci) and abs(np.linalg.norm(c)-1) < 1e-12
    x, y = run(mc, tcut=1e-4), run(mc, ci=c)
    assert x.ndet == len(c) and x.e_tot == pytest.approx(y.e_tot, abs=1e-12)
    dense = to_fci(c, 6, (4, 4))
    ref = mrpt2_ref.Reference(mc.mol, x.mo_coeff, dense, mc.ncore, 6, (4, 4))
    h1, core = mc.get_h1eff()
    from pyscf.fci import direct_spin1
    e = direct_spin1.energy(h1, mc.get_h2eff(), dense, 6, (4, 4))+core
    assert abs(x.e_ref-e) < 1e-10 and x.e_ref > mc.e_tot
    assert ref.ncas == 6
    # E0 of the longer vector in the denominators instead: a uniform shift
    z = SCINEVPT2(mc, tcut=1e-4)
    z.verbose, z.e0 = 0, mc.e_tot-core
    z.kernel()
    for k in 'ABCF':
        assert abs(z.lowest[k]-x.lowest[k]-(x.e_ref-mc.e_tot)) < 1e-10


def orca_space(data, norb):
    a, b = [], []
    for occ in data['printed']+[data['missing']]:
        d = sum(1 << i for i, o in enumerate(occ) if o == '2')
        s = [i for i, o in enumerate(occ) if o == '1']
        up = sum(1 << i for i in s[:len(s)//2])
        a.append(d | up)
        b.append(d | (sum(1 << i for i in s) ^ up))
    return Dets(a, b).spin_complete()


@pytest.mark.parametrize('t,tol', [('1e-2', 1e-6), ('1e-3', 3e-8)])
def test_orca_wavefunction(t, tol):
    with open(DATA) as f:
        data = json.load(f)[f'h2o_{t}_true_FIC']
    mc = casci('O 0 0 0; H 0 .757 .587; H 0 -.757 .587', 8, 8, 0., basis='6-31g', ss=0,
               fixed=orca_space(data, 8))
    assert len(mc.ci.dets.configurations()[1]) == data['ncfg']
    assert abs(mc.e_tot-data['e0']) < 2e-9
    pt = run(mc)
    for k in 'ABDEGH':
        assert abs(pt.e_class[k]-data['classes'][ORCA_NAMES[k]]) < 1e-9, k
    assert abs(pt.e_corr-data['e2']) < tol


def test_errors():
    mc = casci(CH2, 4, (2, 2), 1e-2)
    with pytest.raises(ValueError, match='rank'):
        run(mc, rank='half')
    with pytest.raises(ValueError, match='selected-CI'):
        run(mc, ci=to_fci(mc.ci, 4, (2, 2)))
    with pytest.raises(ValueError, match='weight'):
        truncate(mc.ci, 1.)
    k = mc.ci.dets.a != mc.ci.dets.b
    if k.any():
        keep = np.ones(len(k), bool)
        keep[np.flatnonzero(k)[0]] = False
        cut = SCIvector(np.asarray(mc.ci)[keep], Dets(mc.ci.dets.a[keep], mc.ci.dets.b[keep]))
        with pytest.raises(ValueError, match='partners'):
            run(mc, ci=cut)


@pytest.mark.skipif(not has_gpu(), reason='no GPU')
@pytest.mark.parametrize('fit', [False, True])
def test_gpu(fit):
    mc = casci('N 0 0 0; N 0 0 1.4', 8, 10, 1e-3, 1e-6, basis='cc-pvdz')
    if fit:
        mc = mcscf.CASCI(mc._scf.density_fit().run(conv_tol=1e-12), 8, 10)
        mc.fcisolver = SelectedCI(mc.mol, tgen=1e-3, tvar=1e-6)
        mc.kernel()
    for rank in ('full', 'reduced'):
        x, y = run(mc, rank=rank), run(mc, rank=rank, gpu=True)
        assert abs(x.e_corr-y.e_corr) < 1e-9 and abs(x.e_corr_sc-y.e_corr_sc) < 1e-9
        assert abs(x.e_ref-y.e_ref) < 1e-10


@pytest.mark.skipif(not has_gpu(), reason='no GPU')
def test_full_ci_on_the_gpu():
    from electrolites.fic_nevpt2_gpu import FICNEVPT2
    mc = casci('N 0 0 0; N 0 0 1.4', 6, 6, 0., 0., basis='cc-pvdz')
    ref = mcscf.CASCI(mc._scf, 6, 6)
    ref.fcisolver.conv_tol = 1e-13
    ref.kernel(mc.mo_coeff)
    pt = FICNEVPT2(ref)
    pt.verbose = 0
    pt.kernel()
    x = run(mc, gpu=True)
    assert abs(x.e_corr-pt.e_corr) < 1e-9 and abs(x.e_corr_sc-pt.e_corr_sc) < 1e-9


def test_reference_and_root_validation():
    mc = casci(CH2, 4, 4, 1.e-2)
    for opts in (dict(root=-1), dict(root=1), dict(root=.1), dict(tcut=np.nan),
                 dict(tcut=-1.), dict(nfrozen=mc.ncore+1), dict(nfrozen=-1)):
        with pytest.raises(ValueError):
            run(mc, **opts)
    with pytest.raises(ValueError, match='nonzero'):
        run(mc, ci=mc.ci*0.)
    with pytest.raises(ValueError, match='finite'):
        truncate(mc.ci, np.nan)
    with pytest.raises(ValueError, match='outside'):
        run(mc, ci=SCIvector([1.], Dets([1 << mc.ncas], [1])))
    a, b = truncate(mc.ci, 1.e-3), truncate(1.e-7*mc.ci, 1.e-3)
    assert a.dets == b.dets and np.linalg.norm(a-b) < 1.e-14
    pt = SCINEVPT2(mc)
    pt.canonical_active = True
    with pytest.raises(ValueError, match='active orbitals'):
        pt.kernel()


def test_override_integrals_consistent_reference():
    """E_ref must use PT's core energy even when its DF differs from MC."""
    from pyscf.fci import direct_spin1
    mc = casci(CH2, 4, 4, 1.e-2, basis='6-31g')
    fitted = mcscf.CASCI(mc._scf, 4, 4).density_fit(auxbasis='weigend')
    fitted.mo_coeff = mc.mo_coeff
    ci = to_fci(mc.ci, 4, (2, 2))
    for ref, other, df in ((mc, fitted, True), (fitted, mc, False)):
        pt = run(ref, ci=mc.ci, density_fit=df, auxbasis='weigend', nfrozen=1)
        h, core = other.get_h1eff()
        assert abs(core-ref.get_h1eff()[1]) > 1.e-7
        e = direct_spin1.energy(h, other.get_h2eff(), ci, 4, (2, 2)) + core
        assert abs(e-pt.e_ref) < 1.e-10
        assert abs(e+pt.e_corr-pt.e_tot) < 1.e-10


def test_selected_excited_state_against_full_determinants():
    mc = casci(CH2, 4, 4, 1.e-4, 1.e-5, nroots=2, ss=0., ss_shift=1.,
               contracted=True, weights=[.7, .3])
    assert abs(mc.e_tot[1]-mc.e_tot[0]) > 1.e-2
    pt = run(mc, root=1)
    exact = mrpt2_ref.Reference(mc.mol, pt.mo_coeff, to_fci(mc.ci[1], 4, (2, 2)),
                                mc.ncore, 4, (2, 2))
    assert abs(pt.e_ref-mc.e_tot[1]) < 1.e-10
    ref = run(mc, ci=mc.ci[1])
    assert abs(ref.e_tot-pt.e_tot) < 1.e-10
    target = SCINEVPT2(mc, root=1)
    target.metric, target.thresh, target.dthresh = 'molcas', 1.e-10, 0.
    target.kernel()
    e, classes = mrpt2_ref.solve(*exact.build('dyall'), coupled=False)
    assert abs(e-target.e_corr) < 1.e-9
    assert max(abs(classes[k]-target.e_class[k]) for k in classes) < 1.e-9


def test_spin_pair_metric_from_full_two_body_density():
    """Water has a D2 eigenvalue just below 1e-6 and an adjacent one above."""
    from pyscf.fci import direct_spin1
    from electrolites import caspt2_gpu as C
    with open(DATA) as f:
        ref = json.load(f)['h2o_1e-2_true_FIC']
    mc = casci('O 0 0 0; H 0 .757 .587; H 0 -.757 .587', 8, 8, 0., ss=0.,
               basis='6-31g', fixed=orca_space(ref, 8))
    ordered, spin = run(mc), run(mc, pair_basis='spin')
    s1 = next(s for s in ordered._subs if s.name == 'F pair')
    s2 = next(s for s in spin._subs if s.name == 'F pair')
    assert s1.rank == 58 and s2.rank == 59
    assert abs(ordered.e_class['F']-spin.e_class['F']) > 5.e-7
    assert abs(spin.e_class['F']-ref['classes']['Vm2_ab']) < 1.e-9
    v = to_fci(mc.ci, 8, (4, 4))
    d2 = direct_spin1.make_rdm12(v, 8, (4, 4))[1].transpose(0, 2, 1, 3)
    matrix = d2.reshape(64, 64)
    model = spin._subcase_list('F', 8, *C._MODEL['F'])
    (p, idx, *_), = model[0].groups
    metric = spin._model_blocks('F')[0][p, p]
    assert abs(metric[np.ix_(idx[:, 0], idx[:, 0])]-matrix).max() < 1.e-12
    # Construct the two sectors directly from the four-index density.
    plus, minus = np.tril_indices(8), np.tril_indices(8, -1)
    tr = spin._raw_transform(model[0], 8)[0]
    m = tr @ matrix @ tr.T
    assert abs(m[:36, 36:]).max() < 1.e-13
    for (t, u), sign, sector in ((plus, 1, m[:36, :36]), (minus, -1, m[36:, 36:])):
        raw = d2[t[:, None], u[:, None], t, u] + sign*d2[t[:, None], u[:, None], u, t]
        assert abs(raw-sector).max() < 1.e-12
    # Full metric range. The transformation is invertible, not orthonormal.
    for pt in (ordered, spin):
        pt.thresh = 1.e-10
        pt.kernel()
    assert abs(ordered.e_corr-spin.e_corr) < 1.e-10
    assert abs(ordered.e_corr_sc-spin.e_corr_sc) < 1.e-10
    with pytest.raises(ValueError, match='pair_basis'):
        run(mc, pair_basis='unknown')


@pytest.mark.skipif(not has_gpu(), reason='requires CUDA for comparison')
def test_spin_pair_gpu():
    mc = casci(CH2, 4, 4, 1.e-4, 1.e-5, basis='6-31g', contracted=True)
    a = run(mc, pair_basis='spin')
    b = run(mc, pair_basis='spin', gpu=True)
    assert abs(a.e_tot-b.e_tot) < 1.e-10 and abs(a.e_tot_sc-b.e_tot_sc) < 1.e-10
    assert {s.name for s in b._subs} >= {'B pair', 'F pair'}
    assert max(abs(a.e_class[k]-b.e_class[k]) for k in a.e_class) < 1.e-10
