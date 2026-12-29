"""Fragment thresholds, untruncated virtuals and constrained reference checks."""
from copy import copy
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from pyscf import gto, scf
from pyscf.cc import dfccsd, dfuccsd

from electrolites import local_eom, local_ueom, multilevel_eom as ml
from electrolites._local_eom_space import _rotate
from electrolites.dlpno.reference_cpu import CPUDLPNO, CPUUDLPNO
import test_local_eom
from test_local_eom import _rotation

# Reuse the module-scoped pytest fixtures.
h4 = test_local_eom.h4


AUX = 'def2-svp-ri'
ATOM = ('H 0 0 0; H 0 0 .75; H 0 .2 2.8; H 0 -.1 3.45; '
        'H .03 .1 4.61; H .12 -.3 5.3')
FULL = dict(T_CUT_DO=0., T_CUT_MKN=0., T_CUT_DO_IJ=-1., T_CUT_DO_UV=-1.,
            T_CUT_DO_PRE=0., T_CUT_PAIRS=0., T_CUT_PAIRS_MP2=0., T_CUT_PRE=0.,
            T_CUT_PNO=0., T_CUT_PNO_MP2=0., F_CUT=0., MIN_PNOS=100,
            T_CUT_CLMO=0., T_CUT_CPAO=0.)
MIX = {(0, 0): 'tight', (0, 1): {'pno': 'loose', 'T_CUT_PAIRS': 1e-5},
       (1, 1): 'loose'}


def _source(spin):
    mol = gto.M(atom=ATOM.rsplit(';', 1)[0] if spin else ATOM, spin=spin,
                basis='6-31g', verbose=0)
    mf = (scf.UHF if spin else scf.RHF)(mol).run(conv_tol=1e-12)
    assert mf.converged
    return mf, [[0, 1], list(range(2, mol.natm))]


def _solver(mf, groups, levels=None, **options):
    spin = mf.mol.spin
    d = (CPUUDLPNO if spin else CPUDLPNO)(
        mf, triples=None, auxbasis=AUX, fragments=groups, pair_levels=levels,
        pno='normal', E_CONVERGENCE=1e-10, R_CONVERGENCE=1e-9, **options,
        **({'reference': 'qro'} if spin else {}))
    d.kernel()
    return d


@pytest.fixture(params=[0, 1], scope='module')
def case(request):
    mf, groups = _source(request.param)
    d = _solver(mf, groups, MIX)
    return mf, groups, d, ml.from_dlpno(d)


def _spins(model):
    return ('alpha', 'beta') if model.unrestricted else (None,)


def test_koopmans(case):
    mf, groups, _, m = case
    for spin in _spins(m):
        for sector in ('IP', 'EA'):
            g = ml.koopmans(mf, sector, groups, spin=spin)
            assert_allclose(g.populations.sum(axis=1), 1., rtol=0., atol=1e-12)
            assert np.all(np.diff(g.energies) >= 0.)
            mo = mf.mo_coeff if spin is None else mf.mo_coeff[int(spin == 'beta')]
            a = mo[:, g.indices]
            # The first fragment contains exactly the first two atom blocks.
            last = mf.mol.aoslice_by_atom()[1, -1]
            assert_allclose(g.populations[:, 0], (a*(mf.get_ovlp()@a))[:last].sum(axis=0),
                            atol=1e-12, rtol=0.)
    with pytest.raises(ValueError, match='spin'):
        ml.koopmans(mf, 'IP', groups, spin=None if m.unrestricted else 'alpha')


def test_constrained_determinants(h4):
    """Compare the undivided residual to Hbar |0> in explicit Fock space."""
    from pyscf import ao2mo
    from electrolites._local_eom_reference import projected_reference
    from test_ueom_dyson import _cluster, _destroy, _exp_action, _hamiltonian

    eri = ao2mo.restore(4, h4.mol.intor('int2e'), h4.mol.nao)
    fit = dfccsd.DFCCSD(h4._scf)
    fit.with_df._cderi = np.ascontiguousarray(np.linalg.cholesky(eri).T)
    fit.t1, fit.t2 = h4.t1.copy(), h4.t2.copy()
    fit.e_hf, fit.e_corr = h4.e_hf, h4.e_corr
    u = _rotation(.32)
    q, v = _rotation(.91)[:, :1], _rotation(-.58)[:, :1]
    mask = np.ones((2, 2), dtype=bool)
    ref = local_eom.BackTransformed(fit, u, (q, v, v, q), mask, mask, 'zero', h4.e_tot, h4.e_tot)
    blocked = np.zeros_like(mask)
    blocked[1, 1] = True
    r, info = projected_reference(ref, blocked, tol=1e-11, max_cycle=90)
    assert info.coordinates == 4
    assert info.retained <= 1e-11
    assert info.full > .001
    assert_array_equal(fit.t1, h4.t1)
    assert_array_equal(fit.t2, h4.t2)

    spins = np.tile((0, 1), h4.nmo)
    ops = [_destroy(i, len(spins)) for i in range(len(spins))]
    n = 2*h4.nocc
    ket = np.zeros(1 << len(ops))
    ket[(1 << n)-1] = 1.
    h = _hamiltonian(h4._scf, np.repeat(h4.mo_coeff, 2, axis=1), spins, ops)
    t = _cluster((r.cc.t1, r.cc.t2), spins, ops[:n], ops[n:])
    sigma = _exp_action(-t, h @ _exp_action(t, ket, n), n)
    assert_allclose(ket @ sigma+h4.mol.energy_nuc(), r.e_reference, atol=1e-11, rtol=0.)
    # Assemble the three retained spin-adapted excited bras independently.
    # The two off-diagonal coordinates have locked reverse order.
    a, b = u[:, :1] @ q.T, u[:, :1] @ v.T
    c = u[:, 1:] @ v.T
    z, zz = np.zeros_like(fit.t1), np.zeros_like(fit.t2)

    def pair(x, y):
        return np.einsum('ia,jb->ijab', x, y)

    for amps in ((a, zz), (z, pair(a, a)), (z, pair(b, c)+pair(c, b))):
        excitation = _cluster(amps, spins, ops[:n], ops[n:]) @ ket
        assert abs(excitation @ sigma) < 2e-10
    omitted = _cluster((c, zz), spins, ops[:n], ops[n:]) @ ket
    assert abs(omitted @ sigma) > 1e-5


def test_three_layers_share_only_requested_labels():
    mf, _ = _source(0)
    d = _solver(mf, [[0, 1], [2, 3], [4, 5]],
                {(0, 0): 'tight', (0, 2): 'loose', (1, 2): 'loose'})
    model = ml.from_dlpno(d, hf_pairs=[(2, 2)])
    assert set(model.lmo_fragments) == {0, 1, 2}
    ip = model.local_space('IP', cutoff=1., min_rank=0, cutoffs={(0, 0): 0., (2, 0): 0.})
    assert_array_equal(model.dimensions(ip),
                       np.array([[1, 0, 2], [0, 0, 0], [0, 0, 0]])*ip.nvir)
    ea = model.local_space('EA', cutoff=0.)
    assert_array_equal(model.dimensions(ea), np.diag([1, 1, 0])*ea.nvir**2)
    assert model.hf[2, 2] and model.hf.sum() == 1


def test_thresholds_and_permutation(case):
    mf, groups, d, m = case
    assert m.diagnostics is None and not m.hf.any()
    assert_allclose(m.pair_cutoffs, [[1e-5, 1e-5], [1e-5, 1e-3]], rtol=1e-12)
    assert_allclose(m.pno_cutoffs, [[1e-7, 1e-6], [1e-6, 1e-6]], rtol=1e-12)
    assert_array_equal(m.lmo_fragments, m.populations.argmax(axis=0))
    assert_allclose(m.populations.sum(axis=0), 1., atol=1e-10, rtol=0.)
    swapped = {(1-i, 1-j): v for (i, j), v in MIX.items()}
    r = ml.from_dlpno(_solver(mf, groups[::-1], swapped, c_lmo=d.orb.C_lmo))
    assert_array_equal(m.lmo_fragments, 1-r.lmo_fragments)
    assert m.reference.e_reference == pytest.approx(r.reference.e_reference, abs=2e-10)
    for sec in ('IP', 'EA'):
        a, b = m.problem(sec), r.problem(sec)
        for spin in _spins(m):
            x, y = (obj.local_space(sec, spin=spin) for obj in (m, r))
            assert_array_equal(x.ranks, y.ranks)
            assert x._offset[0]+m.dimensions(x).sum() == x.size
            # Compare full-coordinate images. Eigenvectors of individual
            # PNO densities have arbitrary phases in each run.
            z = np.random.default_rng(782).normal(size=(2, x.full_size))
            for left in (False, True):
                u = x.expand(a.action(x, x.compress(z), left=left))
                v = y.expand(b.action(y, y.compress(z), left=left))
                assert_allclose(u, v, atol=1e-8, rtol=0.)


def test_uniform_against_unfragmented(case):
    mf, groups, d, m = case
    base = _solver(mf, None, c_lmo=d.orb.C_lmo)
    level = _solver(mf, groups, {(0, 1): 'normal'}, c_lmo=d.orb.C_lmo)
    new = ml.from_dlpno(level)
    assert new.diagnostics is None
    old = (local_ueom if m.unrestricted else local_eom).back_transform(base)
    assert_allclose(new.reference.e_reference, old.e_reference, atol=1e-11, rtol=0.)
    for sec in ('IP', 'EA'):
        for spin in _spins(m):
            space = new.local_space(sec, spin=spin)
            plain = old.local_space(spin, sector=sec) if spin else old.local_space(sec)
            assert_array_equal(space.ranks, plain.ranks)
            rng = np.random.default_rng(140)
            x = rng.normal(size=space.full_size)
            assert_allclose(plain.expand(plain.compress(x)), space.expand(space.compress(x)),
                            atol=1e-9, rtol=0.)
    with pytest.raises(ValueError, match='fragments'):
        ml.from_dlpno(base)


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_local_thresholds_and_complete_limit(case, sector):
    m = case[-1]
    p = m.problem(sector)
    joint = (local_ueom if m.unrestricted else local_eom).Problem(m.reference, sector)
    for spin in _spins(m):
        var = dict(spin=spin)
        key = (1, 0) if sector == 'IP' else 1
        index = (0, 1) if sector == 'IP' else (1, 1)
        for density in ('mp2', 'reference'):
            small = m.local_space(sector, **var, cutoff=1., min_rank=0, density=density)
            assert small.size == small._offset[0]
            one = m.local_space(sector, **var, cutoff=1., cutoffs={key: 0.},
                                min_rank=0, density=density)
            count = m.dimensions(one)
            assert count.sum() == count[index] > 0
        full = m.local_space(sector, **var, cutoff=0.)
        assert full.size == getattr(full, 'sector_size', full.full_size)
        override = m.local_space(sector, **var, cutoffs={key: 0.})
        d = m.dimensions(m.local_space(sector, **var))
        d[index] = m.dimensions(full)[index]
        assert_array_equal(m.dimensions(override), d)
        medium = m.local_space(sector, **var, cutoff=1e-5)
        assert small.size < medium.size < full.size
        for sp in (medium, full):
            x = np.random.default_rng(813).normal(size=(2, sp.size))
            for left in (False, True):
                assert_allclose(p.action(sp, x, left=left), joint.action(sp, x, left=left),
                                atol=5e-10, rtol=0.)
        r = p.solve_local(full, 2, method='dense', check_full=True)
        t = joint.solve(full, 2, method='dense')
        assert_allclose(r.energies, t.energies, atol=2e-10, rtol=0.)
        assert r.full_residual.max() < 1e-9
        assert_allclose(m.character(r).sum(axis=1), 1., atol=1e-11, rtol=0.)
        assert_allclose(m.character(r), m.character(t), atol=2e-9, rtol=0.)
        assert np.isnan(m.character(replace(r, right=np.zeros_like(r.right)))).all()


@pytest.mark.parametrize('sector', ['IP', 'EA'])
def test_residual_assignment_and_selective_extension(case, sector):
    base = case[-1]
    model = ml.from_dlpno(case[2], hf_pairs=[(0, 0)])
    p = model.problem(sector)
    dense = (local_ueom if model.unrestricted else local_eom).Problem(model.reference, sector)
    for spin in _spins(model):
        sp = model.local_space(sector, spin=spin, cutoff=1e-4)
        roots = p.solve_local(sp, 2, method='dense', check_full=True)
        report = model.residuals(p, roots)
        assert_allclose(report.full, roots.full_residual, atol=2e-13, rtol=0.)
        assert report.peak[0, 0] > 1e-4
        # Compare each block with a separate projection of explicit
        # canonical residuals from the conventional spin EOM equations.
        full = base.local_space(sector, spin=spin, cutoff=0.)
        for side, rows in enumerate((roots.right, roots.left)):
            x = full.compress(sp.expand(rows))
            y = dense.action(full, x, left=bool(side))-roots.energies[:, None]*x
            norm = np.linalg.norm(x, axis=1)
            assert_allclose(np.linalg.norm(y[:, :full._offset[0]], axis=1)/norm,
                            report.singles[:, side], atol=1e-10, rtol=0.)
            labels = [(0, 0), (1, 0), (1, 1)] if sector == 'IP' else [0, 1]
            for label in labels:
                only = base.local_space(sector, spin=spin, cutoff=1., min_rank=0,
                                        cutoffs={label: 0.})
                i, j = sorted(label) if sector == 'IP' else (label, label)
                z = only.compress(full.expand(y))[:, only._offset[0]:]
                assert_allclose(np.linalg.norm(z, axis=1)/norm, report.doubles[:, side, i, j],
                                atol=1e-10, rtol=0.)
        with pytest.raises(ValueError, match='excluded'):
            model.enlarge(p, roots, labels=[labels[0]])
        key = labels[-1]
        new = model.enlarge(p, roots, labels=[key])
        delta = model.dimensions(new)-model.dimensions(sp)
        assert delta[1, 1] > 0 and delta[1, 1] == delta.sum()
        broad = model.enlarge(p, roots)
        assert broad.size >= new.size
        assert model.dimensions(broad)[0, 0] == 0
        with pytest.raises(ValueError, match='same fragment'):
            base.residuals(p, roots)


def test_hf_frozen_orbitals(case):
    """Zero all pair truncations. Freeze the first H2 using the independent
    PySCF frozen-orbital API in a rotated occupied basis.
    """
    mf, groups, _, m = case
    d = _solver(mf, groups, **FULL)
    before = float(d.e['ccsd'])
    new = ml.from_dlpno(d, hf_pairs=[(0, 0), (0, 1)], tol=1e-11)
    assert d.e['ccsd'] == before
    assert new.diagnostics.retained <= 1e-11 < new.diagnostics.full
    assert new.diagnostics.coordinates > 0
    ref, f = new.reference, new.lmo_fragments
    cc = ref.cc
    assert not cc.converged
    mo = cc.mo_coeff.copy()
    spin = m.unrestricted
    u = ref.occupied if spin else (ref.occupied,)
    active, frozen = [], []
    for x, c in zip(u, mo if spin else (mo,)):
        sl = slice(cc.frozen, cc.frozen+len(x))
        c[:, sl] = c[:, sl] @ x
        keep = f[:len(x)] == 1
        active.append(x[:, keep])
        frozen.append(list(range(cc.frozen))+list(cc.frozen+np.flatnonzero(~keep)))
    cls = dfuccsd.DFUCCSD if spin else dfccsd.DFCCSD
    target = cls(cc._scf, mo_coeff=mo, frozen=frozen if spin else frozen[0])
    target.with_df.auxbasis = AUX
    target.run(conv_tol=1e-13, conv_tol_normt=1e-11, max_cycle=200)
    assert target.converged
    assert_allclose(cc.e_corr, target.e_corr, atol=1e-10, rtol=0.)
    for x, y, w in zip(cc.t1 if spin else (cc.t1,), target.t1 if spin else (target.t1,), active):
        assert_allclose(x, w @ y, atol=1e-9, rtol=0.)
    pairs = ((0, 0), (0, 1), (1, 1)) if spin else ((0, 0),)
    for x, y, (i, j) in zip(cc.t2 if spin else (cc.t2,), target.t2 if spin else (target.t2,), pairs):
        assert_allclose(x, _rotate(y, active[i].T, active[j].T), atol=1e-9, rtol=0.)
    for sec in ('IP', 'EA'):
        for ss in _spins(m):
            space = new.local_space(sec, spin=ss, cutoff=0.)
            assert not new.dimensions(space)[0].any()
            assert space.size == new.local_space(sec, spin=ss).size


def test_hf_all_pairs_koopmans(case):
    d = case[2]
    m = ml.from_dlpno(d, hf_pairs=[(0, 0), (0, 1), (1, 1)])
    c = m.reference.cc
    assert c.e_corr == 0. and m.diagnostics.coordinates == 0
    for sec in ('IP', 'EA'):
        p = m.problem(sec)
        for spin in _spins(m):
            s = m.local_space(sec, spin=spin)
            assert s.size == s._offset[0]
            k = int(spin == 'beta')
            energies = c._scf.mo_energy[k] if spin else c._scf.mo_energy
            n = c.nocc[k] if spin else c.nocc
            eps = energies[c.frozen:]
            expected = np.sort(-eps[:n] if sec == 'IP' else eps[n:])
            roots = p.solve_local(s, s.size, method='dense')
            assert_allclose(roots.energies, expected, atol=1e-8, rtol=0.)


def test_reference_checks_and_blocking(case):
    d, m = case[2:]
    x = copy(d)
    x.fragment_plan = copy(d.fragment_plan)
    x.fragment_plan.weak_only = True
    with pytest.raises(ValueError, match='standard CCSD'):
        ml.from_dlpno(x)
    x.fragment_plan.weak_only = False
    x.fragment_plan.subsystem = [0, 1]
    with pytest.raises(ValueError, match='standard CCSD'):
        ml.from_dlpno(x)
    for keys in [[(1, 0), (0, 1)], [(False, 0)], [(0, 2)], [(0,)], ['HF']]:
        with pytest.raises(ValueError):
            ml.from_dlpno(d, hf_pairs=keys)
    with pytest.raises(RuntimeError, match='residual'):
        ml.from_dlpno(d, hf_pairs=[(0, 0)], max_cycle=1, tol=1e-14)
    z = ml.from_dlpno(d, hf_pairs=[(0, 0)])
    assert z.diagnostics.retained < 1e-9
    assert not z.reference.cc.converged
    assert z.reference.e_reference == z.reference.e_corrected
    for spin in _spins(m):
        for sec, values in [('IP', {(0, 1): 0., (1, 0): 0.}), ('EA', {(0, 1): 0.}),
                            ('IP', {(0, 0): 0.}), ('EA', {0: 0.}), ('EA', {1: -1.})]:
            with pytest.raises(ValueError):
                z.local_space(sec, spin=spin, cutoffs=values)
        for kw in (dict(cutoff=np.nan), dict(cutoff=False), dict(min_rank=10000),
                   dict(density='unknown'), dict(cutoffs=[])):
            with pytest.raises(ValueError):
                z.local_space('IP', spin=spin, **kw)
        space = z.local_space('IP', spin=spin)
        assert not z.dimensions(space)[0, 0]
        assert not z.dimensions(z.local_space('IP', spin=spin, cutoff=0.))[0, 0]
    with pytest.raises(ValueError, match='spin'):
        z.local_space('IP', spin=None if m.unrestricted else 'beta')
