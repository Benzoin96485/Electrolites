"""Full and truncated local FIC-NEVPT2 against determinants and ORCA 7."""
import json

import numpy as np
import pytest
from pyscf import ao2mo, gto, mcscf, scf

from benchmarks import dlpno_nevpt2 as orca
from benchmarks.dlpno_nevpt2_scaling import dimers, hydrogen_chain, uncontracted
from electrolites import mrpt2_ref
from electrolites.dlpno_nevpt2 import dlpno_nevpt2

WATER = 'O 0 0 0; H 0 .76 -.5; H 0 -.8 -.45'
NH2 = 'N 0 0 0; H 0 .76 -.5; H .1 -.8 -.45'
BEH2 = 'Be 0 0 0; H 0 .1 1.3; H .05 0 -1.4'
LIH2 = 'Li 0 0 0; H 0 .1 1.3; H .05 0 -1.4'
FULL = dict(t_cut_do=0, t_cut_pno=0, t_cut_mkn=0)


def casci(atom, n, ne, spin=0, roots=1, basis='sto-3g', fit=None):
    mol = gto.M(atom=atom, spin=spin, basis=basis, verbose=0)
    mc = mcscf.CASCI(scf.ROHF(mol).run(conv_tol=1e-12), n, ne)
    if fit:
        mc = mc.density_fit(auxbasis=fit)
    mc.fix_spin_(ss=spin / 2 * (spin / 2 + 1))
    mc.fcisolver.conv_tol = 1e-13
    mc.fcisolver.nroots = roots
    mc.kernel()
    return mc


@pytest.mark.parametrize('atom,spin,n,ne,nf,root', [
    (WATER, 0, 2, 2, 0, 0), (NH2, 1, 2, 3, 1, 0), (BEH2, 0, 2, 2, 0, 0),
    (WATER, 0, 3, 4, 0, 1)])
def test_full_determinants(atom, spin, n, ne, nf, root):
    mc = casci(atom, n, ne, spin, root+1)
    r = dlpno_nevpt2(mc, nfrozen=nf, root=root, **FULL)
    ci = mc.ci[root] if root else mc.ci
    ref = mrpt2_ref.Reference(mc.mol, mc.mo_coeff, ci, mc.ncore-nf, n, mc.nelecas, nfrozen=nf)
    e, terms = mrpt2_ref.solve(*ref.build('dyall'), coupled=False, scaled=False, thresh=1e-6)
    assert abs(r.e_ref - ref.energy_ref()) < 1e-10
    assert max(abs(r.e_class[k] - v) for k, v in terms.items()) < 1e-11
    assert abs(r.e_corr - e) < 1e-11
    assert max(r.residuals.values()) < 1e-10
    assert sum(abs(v) for v in r.pno_tail.values()) == 0
    assert not r.spaces


def test_fitted_determinants():
    mc = casci(BEH2, 2, 2, fit='weigend')
    r = dlpno_nevpt2(mc, **FULL)
    ref = mrpt2_ref.Reference(mc.mol, mc.mo_coeff, mc.ci, mc.ncore, mc.ncas, mc.nelecas)
    g = ref.eri = ao2mo.restore(1, mc.with_df.ao2mo(mc.mo_coeff), ref.norb)
    ref.fock = (ref.h1 + np.einsum('rs,pqrs->pq', ref.dm1, g)
                - .5 * np.einsum('rs,prsq->pq', ref.dm1, g))
    e, terms = mrpt2_ref.solve(*ref.build('dyall'), coupled=False, scaled=False, thresh=1e-6)
    assert abs(r.e_ref - ref.energy_ref()) < 1e-10
    assert max(abs(r.e_class[k] - v) for k, v in terms.items()) < 1e-11
    assert abs(r.e_corr - e) < 1e-11


def _projected_determinants(mc, r):
    """Rebuild the actual truncated basis in full determinant space.

    LiH2 has one active removal channel. Apply each E operator with
    its virtual orbital replaced by the selected local linear combination.
    This check never uses model S, the parity transform or pair residuals.
    """
    mo = mc.mo_coeff.copy()
    mo[:, :mc.ncore] = r.localized
    ref = mrpt2_ref.Reference(mc.mol, mo, mc.ci, mc.ncore, mc.ncas, mc.nelecas)
    sp = ref.full_space()
    hc = sp.apply_2e(ref.h1, ref.eri, ref.c0).ravel()
    occ = mc.ncore + mc.ncas
    terms = {}
    for cls, ops in mrpt2_ref.class_operators(mc.ncore, mc.ncas, ref.nvir).items():
        vectors = []
        for op in ops:
            key = tuple(sorted(q for p, q in op if q < mc.ncore))
            if cls == 'G':
                key += (0,)
            u = r.spaces.get((cls, key))
            psi = ref.c0
            for p, q in reversed(op):
                if p < occ:
                    psi = sp.apply(p, q, psi)
                elif u is None or p - occ >= u.shape[1]:
                    break
                else:
                    psi = sum(z * sp.apply(occ+i, q, psi)
                              for i, z in enumerate(u[:, p-occ]))
            else:
                vectors.append(psi.ravel())
        terms[cls] = 0.
        if vectors:
            x = np.asarray(vectors)
            w, a = np.linalg.eigh(x @ x.T)
            x = (a[:, w > 1e-8] / np.sqrt(w[w > 1e-8])).T @ x
            if len(x):
                d = x @ ref.h0_dyall(x)[0].T
                b = x @ hc
                terms[cls] = -b @ np.linalg.solve(d, b)
    return terms


@pytest.mark.parametrize('cut', [1e-5, 1e-6])
def test_truncated_determinants(cut):
    mc = casci(LIH2, 1, 1, spin=1)
    r = dlpno_nevpt2(mc, t_cut_do=0, t_cut_pno=cut, return_spaces=True,
                     pno_correction=False)
    assert len(r.g_shifts) == 1
    assert len(set(r.ranks['H'].values())) > 1
    assert r.iterations['H'] > 0
    assert r.e_class == r.projected
    terms = _projected_determinants(mc, r)
    assert max(abs(r.e_class[k] - v) for k, v in terms.items()) < 1e-11


@pytest.mark.parametrize("basis", ["sto-3g", "6-31g"])
def test_rotations_and_canonical_limit(basis):
    mc = casci(WATER, 2, 2, basis=basis)
    if basis == "sto-3g":
        # Form every Dyall matrix element independently in determinant space.
        ref = mrpt2_ref.Reference(mc.mol, mc.mo_coeff, mc.ci, mc.ncore,
                                 mc.ncas, mc.nelecas)
        e, _ = mrpt2_ref.solve(*ref.build("dyall"), coupled=False,
                               scaled=False, thresh=1e-6)
    else:
        # Avoid the full 13-orbital determinant matrix. Use the independent
        # untruncated FIC contraction on the original canonical orbitals.
        from electrolites.fic_nevpt import fic_nevpt
        e = fic_nevpt(mc, order=2).e_corr
    mc.canonicalization = False
    mo = mc.mo_coeff.copy()
    rng = np.random.default_rng(4)
    for g in (slice(0, mc.ncore), slice(mc.ncore, mc.ncore + mc.ncas),
              slice(mc.ncore + mc.ncas, None)):
        n = mo[:, g].shape[1]
        mo[:, g] = mo[:, g] @ np.linalg.qr(rng.normal(size=(n, n)))[0]
    mc.kernel(mo)
    r = dlpno_nevpt2(mc, localize=False, **FULL)
    assert r.iterations['H'] > 2
    assert np.max(abs(r.fock_core - np.diag(np.diag(r.fock_core)))) > .1
    assert abs(r.e_corr - e) < 1e-10


def test_gpu_631g_canonical_limit():
    import cupy
    from electrolites.fic_nevpt2_gpu import FICNEVPT2
    try:
        device = cupy.cuda.runtime.getDeviceCount() > 0
    except cupy.cuda.runtime.CUDARuntimeError:
        device = False
    if not device:
        pytest.skip("needs a CUDA device")
    mc = casci(WATER, 2, 2, basis='6-31g')
    canonical = FICNEVPT2(mc, nfrozen=0)
    canonical.kernel()
    local = dlpno_nevpt2(mc, localize=False, **FULL)
    assert abs(local.e_corr - canonical.e_corr) < 1e-10
    for k, ec in canonical.e_class.items():
        assert abs(local.e_class[k] - ec) < 1e-10


def test_local_domains_and_screening():
    mc = dimers(6)
    full = dlpno_nevpt2(mc, **FULL)
    local = dlpno_nevpt2(mc)
    screened = dlpno_nevpt2(mc, t_cut_doij=1e-5)
    assert min(local.fit_sizes) < min(full.fit_sizes)
    assert max(p for p, _ in local.ranks['H'].values()) < full.nvir
    assert any(r < p for p, r in local.ranks['G'].values())
    assert any(r < p for p, r in local.ranks['H'].values())
    assert screened.skipped and not local.skipped
    assert all(i < j for i, j in screened.skipped)
    assert len(screened.ranks['H']) + len(screened.skipped) == len(local.ranks['H'])
    assert screened.dipole_tail['H'] < 0.
    assert abs(screened.e_corr - local.e_corr) < 1e-7
    assert abs(screened.e_corr - full.e_corr) < 3e-5


def test_internal_and_external_errors():
    mc = hydrogen_chain()
    exact = uncontracted(mc)
    full = dlpno_nevpt2(mc, **FULL)
    metric = dlpno_nevpt2(mc, thresh=1e-4, **FULL)
    local = dlpno_nevpt2(mc, t_cut_do=0, t_cut_pno=1e-5)
    # A missed direction in the internal metric and a missed external
    # orbital both raise the uncorrected Hylleraas energy.
    assert 1e-6 < full.e_corr - exact < 4e-6
    assert 5e-7 < metric.e_corr - full.e_corr < 3e-6
    assert 2e-6 < sum(local.projected.values()) - full.e_corr < 6e-6
    assert abs(local.e_corr - full.e_corr) < 1e-7


@pytest.mark.parametrize('label', ['CH2', 'NH2', 'NH3'])
def test_orca_scan(label):
    case = json.loads(orca.DATA.read_text())[label]
    mc = orca.reference(case)
    results = []
    for cut in ('1e-5', '1e-6', '1e-8', '1e-13', '0'):
        r = dlpno_nevpt2(mc, nfrozen=1, auxbasis=orca.AUX, t_cut_do=0, t_cut_mkn=0,
                         t_cut_pno=float(cut))
        row = case['results'][cut]
        assert abs(r.e_ref - case['e0']) < 2e-9
        assert abs(r.e_corr - row['e2']) < 2e-10
        assert max(abs(r.e_class[k] - v) for k, v in row['terms'].items()) < 2e-10
        results.append(r)
    projected = np.array([sum(r.projected.values()) for r in results])
    assert (np.diff(projected) <= 1e-11).all()
    assert projected[0] > projected[-1] + 1e-6
    assert abs(results[-1].e_corr - case['results']['FIC']['e2']) < 2e-10
    if label == 'CH2':
        assert results[-2].ranks['G'][0, 1] == (19, 15)
        assert results[-1].ranks['G'][0, 1] == (19, 19)
        assert results[-2].e_class['G'] - results[-1].e_class['G'] > 2e-7


def test_guards():
    mc = casci(WATER, 2, 2)
    for kw in [dict(t_cut_pno=-1), dict(t_cut_do=np.nan), dict(thresh=0),
               dict(root=1), dict(nfrozen=5), dict(max_cas=1), dict(active_backend='bad')]:
        with pytest.raises(ValueError):
            dlpno_nevpt2(mc, **kw)
    with pytest.raises(RuntimeError, match='failed to converge'):
        dlpno_nevpt2(mc, max_cycle=0, **FULL)


@pytest.mark.parametrize('atom,spin,n,nf', [
    ('N 0 0 .1; H .1 .96 -.5; H -.22 -.97 -.54', 1, 3, 1),
    ('N 0 0 0; N 0 0 1.1', 0, 6, 2),
    ('Mg 0 0 0; H 0 0 1.75; H .1 0 -1.73', 0, 2, 5)])
def test_gpu_active(atom, spin, n, nf):
    import cupy
    from electrolites.fic_nevpt2_gpu import FICNEVPT2
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        count = 0
    if not count:
        pytest.skip('needs a CUDA device')
    mc = casci(atom, n, n, spin, basis='cc-pvdz')
    canonical = FICNEVPT2(mc, nfrozen=nf)
    canonical.kernel()
    for cutoff in (0., 1e-5):
        opts = dict(t_cut_do=0, t_cut_pno=cutoff, nfrozen=nf)
        cpu = dlpno_nevpt2(mc, **opts)
        gpu = dlpno_nevpt2(mc, active_backend='gpu', **opts)
        assert gpu.active_backend == 'gpu'
        assert max(abs(cpu.e_class[k] - gpu.e_class[k]) for k in cpu.e_class) < 1e-10
        if not cutoff:
            assert abs(gpu.e_corr - canonical.e_corr) < 1e-9
