"""NEVPT2 on RAS and ORMAS references, on excited roots, and QD-NEVPT2 on these
references (``electrolites.sci_nevpt2``, ``docs/M4_ORMAS_NEVPT2.md``).

References: explicit first-order functions in the full determinant space
(``mrpt2_ref``), P_e H|0> as vectors for the strongly contracted form, the
complete active space with the full-CI engine, and stored ORCA 7.0.0 energies.
"""

import numpy as np
import pytest

from pyscf import fci, gto, mcscf, scf

from electrolites import mrpt2_ref, ormas, sci_nevpt2
from electrolites.caspt2_gpu import host_transition_strings
from electrolites.fic_nevpt2_gpu import FICNEVPT2
from electrolites.mrpt2_multistate import QDNEVPT2
from electrolites.sci_nevpt2 import SCINEVPT2, SCIQDNEVPT2, determinant_vector
from electrolites.selected_ci import SCIvector, SelectedCI, to_fci

CH2 = 'C 0 0 .1; H 0 .98 -.55; H .05 -.98 -.5'
H2O = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'
HOH = 'O 0 0 0; H 0 .757 .587; H .2 -1.1 .75'           # low symmetry

# Remove null functions *before* scaling (the normal Molcas norm cutoff).
# CH2 has symmetry-forbidden functions. Scaling roundoff to one adds
# spurious directions with a thread-dependent rank in a selected root.
TIGHT = dict(metric='molcas', thresh=1e-10, dthresh=1e-10)


def field(atom, basis='sto-3g', spin=0):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    return (scf.ROHF(mol) if spin else scf.RHF(mol)).run(conv_tol=1e-12)


def tight_vectors(mc):
    # A converged energy can mask a residual in the second excited
    # vector, which enters the NEVPT2 corrections to first order.
    s = mc.fcisolver
    s.conv_tol, s.conv_tol_residual = 1.e-13, 1.e-10
    s.max_space, s.max_cycle, s.lindep = 32, 200, 1.e-20


def restricted(mf, ncas, nelec, spaces, nroots=1, ss=None, tight=False):
    mc = mcscf.CASCI(mf, ncas, nelec)
    mc.fcisolver.nroots = nroots
    mc = ormas.restrict(mc, spaces)
    mc.fcisolver.conv_tol = 1e-13
    if tight:
        tight_vectors(mc)
    if ss is not None:
        fci.addons.fix_spin_(mc.fcisolver, ss=ss, shift=1.)
    mc.kernel()
    return mc


def run(mc, cls=SCINEVPT2, **options):
    ci, mo = options.pop('ci', None), options.pop('mo', None)
    tight = {} if cls is SCIQDNEVPT2 or cls is QDNEVPT2 else {
        k: options.pop(k) for k in TIGHT if k in options}
    pt = cls(mc, **options)
    pt.verbose = 0
    for k, v in tight.items():
        setattr(pt, k, v)
    pt.kernel(mo, ci) if cls is SCINEVPT2 else pt.kernel()
    return pt


def external(ref):
    """{class: [mask]}: determinants grouped by their external occupation."""
    from pyscf.fci import cistring
    nc = ref.ncore
    ext = [p for p in range(ref.norb) if p < nc or p >= nc+ref.ncas]
    occ = [np.array([[int(s) >> p & 1 for p in ext]
                     for s in cistring.make_strings(range(ref.norb), n)]) for n in ref.nelec]
    occ = (occ[0][:, None]+occ[1][None]).reshape(-1, len(ext))
    keys, label = np.unique(occ, axis=0, return_inverse=True)
    names = {(1, 0): 'A', (2, 0): 'B', (0, 1): 'C', (1, 1): 'D', (2, 1): 'E', (0, 2): 'F',
             (1, 2): 'G', (2, 2): 'H'}
    out = {}
    for k, key in enumerate(keys):
        name = names.get((2*nc-key[:nc].sum(), key[nc:].sum()))
        if name:
            out.setdefault(name, []).append(label.ravel() == k)
    return out


def coupling(refs):
    """({class: B}, B): B[I, J] = <I|H|Psi_J^(1)> with the functions P_e H|J>
    (SC, by class) and with all internally contracted functions (FIC)."""
    m = len(refs)
    sc = {k: np.zeros((m, m)) for k in 'ABCDEFGH'}
    fic = np.zeros((m, m))
    groups = external(refs[0])
    for j, ref in enumerate(refs):
        # all states in the canonical orbitals of state j
        sp = ref.full_space()
        hc = [sp.apply_2e(ref.h1, ref.eri, r.c0).ravel() for r in refs]
        for name, masks in groups.items():
            for mask in masks:
                v = np.where(mask, hc[j], 0.)
                if v @ v < 1e-24:
                    continue
                f = (v @ v)/(v @ ref.h0_dyall(v[None])[0].ravel())
                for i in range(m):
                    sc[name][i, j] -= (hc[i] @ v)*f
        S, B, V = ref.build('dyall')
        vec = ref.vectors()
        # Use explicit determinant norms, independent of the string metric.
        keep = {k: np.einsum('ij,ij->i', v, v) > TIGHT['dthresh'] for k, v in vec.items()}
        psi = mrpt2_ref.first_order(
            {k: s[np.ix_(keep[k], keep[k])] for k, s in S.items()},
            {(k, col): b[np.ix_(keep[k], keep[col])] for (k, col), b in B.items()},
            {k: v[keep[k]] for k, v in V.items()},
            {k: v[keep[k]] for k, v in vec.items()}, coupled=False)
        fic[:, j] = [h @ psi for h in hc]
    return sc, fic


def references(mc, pts):
    """One ``mrpt2_ref.Reference`` per state in the canonical orbitals of it."""
    return [mrpt2_ref.Reference(mc.mol, p.mo_coeff, to_fci(p.ci, mc.ncas, mc.nelecas), mc.ncore,
                                mc.ncas, mc.nelecas) for p in pts]


@pytest.mark.parametrize('spin,ncas,nelec,spaces', [
    (0, 4, (2, 2), [(1, 1, 2), (2, 0, 4), (1, 0, 1)]),
    (0, 4, (2, 2), [(2, 3, 3), (2, 1, 1)]),
    (2, 5, (3, 1), [(1, 2, 2), (3, 1, 2), (1, 0, 1)])])
def test_energies_against_determinants(spin, ncas, nelec, spaces):
    mc = restricted(field(CH2, spin=spin), ncas, nelec, spaces)
    pt = run(mc)
    sp = mc.fcisolver.space(ncas, nelec)
    assert pt.ndet == sp.ndet < to_fci(pt.ci, ncas, nelec).size
    assert abs(to_fci(pt.ci, ncas, nelec)-mc.fcisolver.to_fci(mc.ci, ncas, nelec)).max() < 1e-14
    ref, = references(mc, [pt])
    assert abs(pt.e_ref-mc.e_tot) < 1e-10 and abs(pt.e_ref-ref.energy_ref()) < 1e-10
    S, B, V = ref.build('dyall')
    _, classes = mrpt2_ref.solve(S, B, V, coupled=False, thresh=1e-6, scaled=False)
    sc, _ = coupling([ref])
    for k in classes:
        assert abs(pt.e_class[k]-classes[k]) < 1e-10, k
        assert abs(pt.e_class_sc[k]-sc[k][0, 0]) < 1e-9, k
    assert abs(pt.e_corr-run(mc, rank='reduced').e_corr) > 1e-6


def test_transition_strings():
    from test_sci_nevpt2 import random_vector
    n, nelec = 5, (3, 2)
    bra, _, _ = random_vector(n, nelec, 5, 1)
    ket, _, _ = random_vector(n, nelec, 7, 2)
    same = SCIvector(np.roll(np.asarray(bra), 3), bra.dets)
    for x in (ket, same):
        s = sci_nevpt2.transition_strings(bra, x, n, nelec)
        ref = host_transition_strings(to_fci(bra, n, nelec), to_fci(x, n, nelec), n, nelec)
        assert set(s) == set(ref)
        for k in ref:
            assert np.max(abs(np.asarray(s[k])-ref[k])) < 1e-12, k


@pytest.mark.parametrize('kind', ['ormas', 'selected'])
def test_excited_states_and_their_coupling(kind):
    """Three roots with different canonical orbitals in each."""
    mf = field(CH2)
    if kind == 'ormas':
        mc = restricted(mf, 4, 4, [(1, 1, 2), (2, 0, 4), (1, 0, 1)], 3, ss=0, tight=True)
    else:
        mc = mcscf.CASCI(mf, 4, 4)
        mc.fcisolver = SelectedCI(mf.mol, tgen=5e-2, tvar=2e-2, nroots=3, ss=0, conv_tol=1e-13)
        mc.kernel()
        assert len(mc.ci[0]) < 36
    sc, fic = run(mc, SCIQDNEVPT2), run(mc, SCIQDNEVPT2, contraction='fic', **TIGHT)
    refs = references(mc, sc.pts)
    bsc, bfic = coupling(refs)
    bsc = sum(bsc.values())
    assert abs(sc.b-bsc).max() < 2e-9 and abs(fic.b-bfic).max() < 1e-8
    assert abs(bsc-np.diag(np.diag(bsc))).max() > 1e-4
    heff = np.diag(mc.e_tot)+.5*(bsc+bsc.T)
    assert abs(sc.e_tot-np.linalg.eigvalsh(heff)).max() < 2e-9
    for r in range(3):
        one = run(mc, root=r, **TIGHT)
        assert abs(one.e_tot-mc.e_tot[r]-bfic[r, r]) < 1e-8
        assert abs(one.e_tot_sc-mc.e_tot[r]-bsc[r, r]) < 2e-9


def test_complete_limit():
    """One unrestricted partition is the complete active space."""
    mf = field(HOH, '6-31g')
    mc = restricted(mf, 6, 6, [(3, 0, 6), (3, 0, 6)], 3, ss=0, tight=True)
    ref = mcscf.CASCI(mf, 6, 6)
    ref.fcisolver.nroots = 3
    tight_vectors(ref)
    ref.fix_spin_(ss=0, shift=1.)
    ref.kernel()
    assert mc.converged and ref.converged
    assert abs(mc.e_tot-ref.e_tot).max() < 1e-9
    for a, b in zip(mc.ci, ref.ci):
        c = to_fci(determinant_vector(mc, a), mc.ncas, mc.nelecas)
        assert min(np.linalg.norm(c-b), np.linalg.norm(c+b)) < 2.e-8
    for r in (0, 2):
        x = run(mc, root=r, **TIGHT)
        y = FICNEVPT2(ref, root=r)
        y.verbose, y.backend = 0, 'cpu'
        for k, v in TIGHT.items():
            setattr(y, k, v)
        y.kernel()
        assert abs(x.e_tot-y.e_tot) < 5e-10 and abs(x.e_tot_sc-y.e_tot_sc) < 5e-10
    x, y = run(mc, SCIQDNEVPT2), run(ref, QDNEVPT2, backend='cpu')
    assert abs(x.e_tot-y.e_tot).max() < 5e-10


def test_rotation_inside_a_subspace():
    """H0 is the full active Hamiltonian: the same invariance as the CI."""
    mc = restricted(field(H2O, '6-31g'), 6, 8, ormas.ras(8, 3, 1, 1, 2, 1))
    rng = np.random.default_rng(3)
    u = np.eye(6)
    for s in (slice(0, 3), slice(4, 6)):
        k = rng.normal(size=(6, 6))[s, s]
        u[s, s] = np.linalg.qr(k)[0]
    mo = mc.mo_coeff.copy()
    act = slice(mc.ncore, mc.ncore+6)
    mo[:, act] = mo[:, act] @ u
    ci = mc.fcisolver.transform_ci_for_orbital_rotation(mc.ci, 6, mc.nelecas, u)
    x, y = run(mc), run(mc, ci=ci, mo=mo)
    assert abs(x.e_corr-y.e_corr) < 1e-9 and abs(x.e_corr_sc-y.e_corr_sc) < 1e-9


def test_optimized_orbitals():
    """State-averaged ORMAS-SCF and selected-CI CASSCF."""
    mf = field(CH2)
    full = mcscf.CASSCF(mf, 4, 4)
    full.fix_spin_(ss=0, shift=1.)
    full = full.state_average_([.5, .5])
    full.conv_tol, full.conv_tol_grad = 1e-10, 1e-5
    full.kernel()
    a = mcscf.CASSCF(mf, 4, 4)
    a.fcisolver = SelectedCI(mf.mol, tgen=0, ss=0, conv_tol=1e-12)
    b = ormas.restrict(mcscf.CASSCF(mf, 4, 4), [(4, 0, 8)])
    fci.addons.fix_spin_(b.fcisolver, ss=0, shift=1.)
    for mc in (a, b):
        mc = mc.state_average_([.5, .5])
        mc.conv_tol, mc.conv_tol_grad = 1e-10, 1e-5
        mc.kernel(full.mo_coeff)
        assert mc.converged and abs(mc.e_states-full.e_states).max() < 1e-7
        for r in (0, 1):
            y = FICNEVPT2(full, root=r)
            y.verbose, y.backend = 0, 'cpu'
            y.kernel()
            x = run(mc, root=r)
            assert abs(x.e_ref-mc.e_states[r]) < 1e-8
            assert abs(x.e_tot-y.e_tot) < 2e-6 and abs(x.e_tot_sc-y.e_tot_sc) < 2e-6
    c = ormas.restrict(mcscf.CASSCF(mf, 4, 4), [(2, 3, 4), (2, 0, 1)])
    c = c.state_average_([.5, .5]).newton()
    c.kernel(full.mo_coeff)
    pts = [run(c, root=r) for r in (0, 1)]
    refs = references(c, pts)
    sc, _ = coupling_diagonal(refs)
    assert max(abs(p.e_corr_sc-e) for p, e in zip(pts, sc)) < 1e-9


def coupling_diagonal(refs):
    out = [coupling([r]) for r in refs]
    return [sum(x[0].values())[0, 0] for x in out], [x[1][0, 0] for x in out]


def test_errors():
    mc = restricted(field(CH2), 4, 4, [(2, 3, 4), (2, 0, 1)], 2, ss=0)
    with pytest.raises(ValueError, match='length'):
        determinant_vector(mc, np.ones(3))
    with pytest.raises(ValueError, match='tcut'):
        run(mc, SCIQDNEVPT2, tcut=1e-4)
    mc.ci = [mc.ci[0], mc.ci[0]]
    with pytest.raises(ValueError, match='orthonormal'):
        run(mc, SCIQDNEVPT2)


def test_determinant_and_state_validation():
    mc = restricted(field(CH2), 4, 4, [(2, 3, 4), (2, 0, 1)], 2, ss=0)
    before = [ci.copy() for ci in mc.ci]
    for key in ('root', 'nfrozen'):
        for bad in (True, -1, .1, 9):
            with pytest.raises(ValueError, match=key):
                run(mc, **{key: bad})
    for state in ([], [-1], [.1], [True], [2], [1, 1]):
        with pytest.raises(ValueError, match='root'):
            run(mc, SCIQDNEVPT2, states=state)
    with pytest.raises(ValueError, match='backend'):
        SCIQDNEVPT2(mc, gpu=True, backend='cpu')
    with pytest.raises(ValueError, match='real'):
        determinant_vector(mc, mc.ci[0].astype(complex)+1j)
    d = determinant_vector(mc, mc.ci[0])
    with pytest.raises(ValueError, match='missing'):
        sci_nevpt2.transition_strings(d, d[:-1], 4, (2, 2))
    bad = d.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError, match='finite'):
        sci_nevpt2.transition_strings(d, bad, 4, (2, 2))
    with pytest.raises(ValueError, match='other electron'):
        sci_nevpt2.transition_strings(d, d, 4, (1, 1))
    for old, new in zip(before, mc.ci):
        np.testing.assert_array_equal(old, new)


@pytest.mark.parametrize('method', ['sc', 'fic'])
def test_state_order_and_phase(method):
    mc = restricted(field(CH2), 4, 4, [(1, 1, 2), (2, 0, 4), (1, 0, 1)], 3, ss=0, tight=True)
    # Reordering tests the production metric. The tightened, scaled
    # determinant comparison is exercised separately above.
    opts = dict(contraction=method, gpu=False)
    base = run(mc, SCIQDNEVPT2, **opts)
    reordered = mc.copy()
    reordered.ci = [v.copy() for v in mc.ci]
    reordered.ci[2] *= -1
    idx = [2, 0]
    changed = run(reordered, SCIQDNEVPT2, states=idx, **opts)
    # Compare raw couplings in both directions, before symmetrization.
    signs = np.array([-1, 1])
    expected = base.b[np.ix_(idx, idx)] * np.outer(signs, signs)
    np.testing.assert_allclose(changed.b, expected, atol=2.e-10, rtol=0.)
    np.testing.assert_allclose(changed.e_tot, np.linalg.eigvalsh(base.heff[np.ix_(idx, idx)]),
                               atol=2.e-10, rtol=0.)
    # The reference vectors and configured backend remain reusable.
    saved = changed.b.copy()
    changed.kernel()
    np.testing.assert_allclose(changed.b, saved, atol=2.e-10, rtol=0.)
    assert all(p.backend == 'cpu' for p in changed.pts)


@pytest.mark.parametrize('kind', ['ormas', 'selected'])
@pytest.mark.parametrize('method', ['sc', 'fic'])
def test_gpu_roots(kind, method):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('needs CUDA')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('needs CUDA')
    mf = field(CH2)
    if kind == 'ormas':
        mc = restricted(mf, 4, 4, [(1, 1, 2), (2, 0, 4), (1, 0, 1)], 3, ss=0, tight=True)
    else:
        mc = mcscf.CASCI(mf, 4, 4)
        mc.fcisolver = SelectedCI(mf.mol, tgen=5e-2, tvar=2e-2,
                                  nroots=3, ss=0, conv_tol=1e-13)
        mc.kernel()
    opts = dict(contraction=method)
    a = run(mc, SCIQDNEVPT2, gpu=False, **opts)
    b = run(mc, SCIQDNEVPT2, gpu=True, **opts)
    assert all(p.xp is cp for p in b.pts)
    if method == 'fic':
        device = run(mc, gpu=True, mo=cp.asarray(mc.mo_coeff), root=2)
        np.testing.assert_allclose(device.e_tot, a.e_single[2], rtol=0., atol=4.e-9)
    assert abs(a.b - np.diag(np.diag(a.b))).max() > 1.e-7
    np.testing.assert_allclose(a.b, b.b, rtol=0., atol=4.e-9)
    np.testing.assert_allclose(a.e_tot, b.e_tot, rtol=0., atol=4.e-9)
