"""UHF CCSD(2)F12 checks against rank-resolved explicit spatial tensors."""
import json

import numpy as np
import pytest
from pyscf import cc, gto, scf
from test_ccsd_f12 import ARGS, DATA, TERMS, WATER, coupled, reference
from test_mp2_f12 import NE_CABS, Atom, even

from benchmarks.uccsd_f12 import diagnostic
from electrolites.ccsd_f12 import CCSDF12, UCCSDF12
from electrolites.mp2_f12 import MP2F12


@pytest.fixture(scope='module')
def oh():
    return coupled(reference('O 0 0 0; H 0 0 .97', spin=1))


def atomic_reference(pt):
    """No integral fitting or F12Space contractions. Build explicit spatial
    tensors for each spin pair, with both occupied orders for like spins.
    """
    sp, solver = pt.space, pt._cc
    atom = Atom(sp)
    n = sp.nobs
    overlap = sp.rimol.intor_symmetric('int1e_ovlp')
    eri = sp.rimol.intor('int2e', aosym='s1')
    tau = atom.integral('tau', closed=True).transpose(0, 2, 1, 3)
    total = dict.fromkeys(('2v', 'b', 'xf', 'coupling', 's', 'd', 'sf', 'df'), 0.)
    for s, t in ((0, 0), (0, 1), (1, 1)):
        no, np_ = sp.nocc[s], sp.nocc[t]
        cs, ct = sp.coeff[s], sp.coeff[t]
        # Both occupied orders use the original product basis s x t.
        os, ot = (c.T @ overlap[:, :sp.mol.nao] @ sp.cocc for c in (cs, ct))
        f, gf, f2 = (atom.integral(op, s, t).transpose(0, 2, 1, 3)
                     for op in ('f', 'gf', 'f2'))
        g = np.einsum('mnkl,mp,nr,kq,lu->prqu', eri, cs[:, :n], cs,
                      ct[:, :n], ct, optimize=True)
        fs, ft = sp.fock[s], sp.fock[t]
        hs, ht = sp.h[s], sp.h[t]
        left, right = ((.25, -.25) if s == t else (.375, .125))
        # Each like-spin ordered matrix has the unnormalized antisymmetric
        # orbital pair. Linear terms count the reverse pair, quadratic terms
        # include both the reverse and the squared normalization.
        linear, quadratic = ((1., .25) if s == t else (2., 1.))
        for i, j in np.ndindex(len(sp.act[s]), len(sp.act[t])):
            x, y = sp.start[s] + i, sp.start[t] + j
            p, q = sp.act[s][i], sp.act[t][j]
            u = (left * np.outer(os[:, x], ot[:, y]) + right * np.outer(os[:, y], ot[:, x]))
            w, gw, ww = (left * r[:, :, x, y] + right * r[:, :, y, x] for r in (f, gf, f2))
            projected = w.copy()
            projected[:no, :] = 0.
            projected[:, :np_] = 0.
            projected[:n, :n] = 0.
            out = w - projected
            # C from fully projected product and the two distinct spin Focks.
            acted = fs @ projected + projected @ ft
            t2 = solver.t2[s+t][i, j] * (.5 if s == t else 1.)
            total['coupling'] += linear * np.sum(t2 * acted[no:n, np_:n])
            eij = pt.mo_energy[s][p] + pt.mo_energy[t][q]
            total['xf'] += quadratic * eij * (np.sum(u * ww) - np.sum(w * out))
            kinetic = ((left**2 + right**2) * tau[x, y, x, y]
                       + 2 * left * right * tau[x, y, y, x])
            b = kinetic + np.sum(ww * (hs @ u + u @ ht))
            b += np.sum(projected * acted) - np.sum(w * (hs @ w + w @ ht))
            total['b'] += quadratic * b
            v = gw[:n, :n] - np.einsum('prqu,ru->pq', g, out)
            vs = gw[:n, :n] - np.einsum('prqu,ru->pq', g[:, :n, :, :n], w[:n, :n])
            total['2v'] += linear * v[p, q]
            for mat, suffix in ((vs, ''), (v, 'f')):
                total['s' + suffix] += linear * (solver.t1[s][i] @ mat[no:, q]
                                                 + solver.t1[t][j] @ mat[p, np_:])
                total['d' + suffix] += linear * np.sum(t2 * mat[no:, np_:])
    return total


def test_unfitted_open_shell():
    """Triplet oxygen, inequivalent spin spaces, one frozen core."""
    solver = coupled(reference('O', spin=2))
    aux = even('O', .12 * 1.5**np.arange(27), 4)
    kw = dict(cabs={'O': NE_CABS['Ne']}, auxbasis=aux)
    ref = None
    for full, suffix in ((False, ''), (True, 'f')):
        for ladder in ('exact', 'df'):
            out = UCCSDF12(solver, ladder=ladder, cabs_ladder=full, **kw).run()
            ref = ref or atomic_reference(out)
            for key in ('2v', 'b', 'xf', 'coupling'):
                assert getattr(out, 'e_' + key) == pytest.approx(ref[key], abs=1e-7), key
            assert out.e_singles == pytest.approx(ref['s' + suffix], abs=1e-7)
            assert out.e_doubles == pytest.approx(ref['d' + suffix], abs=1e-7)
    assert abs(ref['d'] - ref['df']) > 1e-5
    assert abs(ref['s']) > 1e-5 and abs(ref['coupling']) > 1e-5


@pytest.mark.parametrize('ladder', ['exact', 'df'])
@pytest.mark.parametrize('full', [False, True])
def test_closed_shell_limit(ladder, full):
    rhf = coupled(reference(WATER))
    uhf = coupled(rhf._scf.to_uhf())
    args = dict(ARGS, ladder=ladder, approximation='D' if full else 'C', cabs_ladder=full)
    a, b = CCSDF12(rhf, **args).run(), UCCSDF12(uhf, **args).run()
    for key in ('e_ccsd', *TERMS):
        assert getattr(a, key) == pytest.approx(getattr(b, key), abs=1e-9), key
    assert b.ccsd_t() == pytest.approx(a.ccsd_t(), abs=1e-9)
    assert b.e_tot == pytest.approx(a.e_tot, abs=2e-9)
    os, ss = diagnostic(b)
    assert os < -1e-5 and ss < -1e-6
    assert sum(p['f12'] for p in b.pairs) == pytest.approx(b.e_f12, abs=1e-12)


@pytest.mark.parametrize('ladder', ['exact', 'df'])
def test_spin_exchange(oh, ladder):
    mf = oh._scf
    flip = scf.UHF(gto.M(atom=mf.mol.atom, basis='6-31g', spin=-1, verbose=0))
    flip.mo_coeff, flip.mo_energy, flip.mo_occ = mf.mo_coeff[::-1], mf.mo_energy[::-1], mf.mo_occ[::-1]
    flip.converged, flip.e_tot = True, mf.e_tot
    ref = coupled(flip)
    for full in (False, True):
        a, b = (UCCSDF12(m, ladder=ladder, cabs_ladder=full, **ARGS).run() for m in (oh, ref))
        for key in ('e_ccsd', *TERMS):
            assert getattr(a, key) == pytest.approx(getattr(b, key), abs=1e-9), key
        assert diagnostic(a) == pytest.approx(diagnostic(b), abs=1e-11)
        # The missing tilde on beta-beta V in dissertation Eq. (4.31)
        # cannot be read as a switch to a bare V for that spin alone.
        def bare_beta(f12):
            return f12.e_f12 - sum(p['ladder'] + p['coupling'] for p in f12.pairs
                                   if p['pair'][:2] == ('triplet', 1))
        assert abs(bare_beta(a) - bare_beta(b)) > 1e-7


def test_mp2_quadratic_diagnostic(oh):
    """First-order doubles connect both spin probes to the MP2 functional."""
    mp2 = MP2F12(oh._scf, frozen=1, fit='operator', **ARGS).run()
    sp = mp2.space
    mock = oh.copy()
    mock.t1 = tuple(np.zeros_like(t) for t in oh.t1)
    mock.t2 = tuple(np.zeros_like(t) for t in oh.t2)
    for s, t in ((0, 0), (0, 1), (1, 1)):
        o, p = sp.nocc[s], sp.nocc[t]
        es, et = mp2.mo_energy[s], mp2.mo_energy[t]
        for i, j in np.ndindex(mock.t2[s+t].shape[:2]):
            x, y = sp.start[s] + i, sp.start[t] + j
            block = sp.pair('g', x, y, s, t)[o:sp.nobs, p:sp.nobs]
            gap = es[o:, None] + et[p:] - es[sp.act[s][i]] - et[sp.act[t][j]]
            mock.t2[s+t][i, j] = -(block - block.T if s == t else block) / gap
    f12 = UCCSDF12(mock, **ARGS).run()
    os, ss = diagnostic(f12)
    assert min(abs(os), abs(ss)) > 1e-7
    assert f12.e_f12 - f12.e_doubles + os + ss == pytest.approx(mp2.e_f12, abs=1e-11)
    # Each shift equals the minimum over first-order amplitude changes
    # in its own spin sector, independently of the CC ladder terms.
    for opposite, expected in ((True, os), (False, ss)):
        def coupling(pt):
            return sum(row['coupling'] for row in pt.pairs
                       if (row['pair'][0] == 'opposite') == opposite)
        assert coupling(mp2) - coupling(f12) == pytest.approx(expected, abs=1e-11)


def test_vanishing_geminal_and_rejected_inputs(oh):
    a = UCCSDF12(oh, geminal=([1.], [0.]), **ARGS).run()
    assert a.e_f12 == 0 and a.e_corr == oh.e_corr
    assert a.e_tot == pytest.approx(oh.e_tot + a.e_cabs, abs=1e-12)
    with pytest.raises(NotImplementedError, match='UHF CCSD'):
        UCCSDF12(cc.CCSD(reference(WATER)), **ARGS)
    with pytest.raises(NotImplementedError, match='RHF CCSD'):
        CCSDF12(oh, **ARGS)
    with pytest.raises(TypeError):
        UCCSDF12(oh, relaxation=True, **ARGS)
    ua = oh.copy()
    ua.t2 = tuple(reversed(oh.t2))
    with pytest.raises(ValueError, match='amplitudes'):
        UCCSDF12(ua, **ARGS).run()


@pytest.mark.parametrize('name', ['he', 'h2o', 'nh2'])
def test_orca_difference(name):
    data = json.loads((DATA / 'mp2_f12_orca7.json').read_text())
    uhf = json.loads((DATA / 'uccsd_f12_orca7.json').read_text())['energies'][name]['D']
    rhf = json.loads((DATA / 'ccsd_f12_orca7.json').read_text())['energies']
    case = data['cases'][name]
    mf = reference(case['atom'], data['basis']['D'], case['spin'])
    solver = coupled(mf if case['spin'] else mf.to_uhf(), case['frozen'] or None)
    for method, approximation in (('ri', 'C'), ('rid', 'D')):
        out = UCCSDF12(solver, None if name == 'he' else 'cc-pvdz-f12-optri',
                       'cc-pvtz-ri', gamma=.9, approximation=approximation).run()
        e0, ec, ef, es, et = uhf[method]
        assert (mf.e_tot, out.e_ccsd, out.e_cabs) == pytest.approx((e0, ec, es), abs=1e-8)
        if method == 'ri':
            assert out.ccsd_t() == pytest.approx(et, abs=1e-8)
        os, ss = diagnostic(out)
        # The difference is present in the raw correction. The production
        # energy never takes either diagnostic as an extra term.
        residual = ef - out.e_f12
        assert abs(residual) > 1e-6
        assert residual == pytest.approx(os, abs=2e-8)
        if name != 'he':
            assert abs(residual - os - ss) > 1e-6
        if name in rhf:
            r = rhf[name]['D'][method]
            assert out.e_f12 == pytest.approx(r[2], abs=2e-8)
            assert ef - r[2] == pytest.approx(os, abs=2e-8)


@pytest.mark.parametrize('df_scf', [False, True])
def test_gpu(oh, df_scf):
    cp = pytest.importorskip('cupy')
    if not cp.cuda.is_available():
        pytest.skip('no GPU')
    from electrolites.dfuccsd import DFUCCSD

    mf = oh._scf
    if df_scf:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit').run(
            conv_tol=1e-13, conv_tol_grad=1e-9)
    gpu = DFUCCSD(mf.to_gpu(), frozen=1, auxbasis=ARGS['auxbasis'])
    ref = cc.UCCSD(mf, frozen=1).density_fit(auxbasis=ARGS['auxbasis'])
    for solver in (gpu, ref):
        solver.conv_tol, solver.conv_tol_normt, solver.max_cycle = 1e-11, 1e-9, 100
        solver.kernel()
    for ladder, approx, full in [(None, 'C', False), ('exact', 'D', False),
                                 ('df', 'D', True), ('exact', 'C', True)]:
        opt = dict(ARGS, ladder=ladder, cabs_ladder=full, approximation=approx)
        a, b = (UCCSDF12(m, **opt).run() for m in (ref, gpu))
        assert b.space.xp is cp
        assert isinstance(b.space.factor('f', 1)[0], cp.ndarray)
        for key in ('e_ccsd', *TERMS):
            assert getattr(b, key) == pytest.approx(getattr(a, key), abs=1e-9), key
        assert diagnostic(a) == pytest.approx(diagnostic(b), abs=1e-10)
    assert b.ccsd_t() == pytest.approx(a.ccsd_t(), abs=1e-9)
