"""CCSD(2)_F12: intermediates, limits, invariances and energies (roadmap D06)."""
import json
import pathlib

import numpy as np
import pytest
from pyscf import cc, gto, scf
from pyscf.cc import dfccsd, qcisd
from test_dlpno_ccsd_f12 import direct_terms, local
from test_mp2_f12 import HE_CABS, HE_OBS, NE_CABS, Atom, even

from electrolites.ccsd_f12 import CCSDF12
from electrolites.dlpno_f12 import DLPNOF12
from electrolites.mp2_f12 import MP2F12

DATA = pathlib.Path(__file__).parents[1] / 'benchmarks/data'
WATER = 'O 0 0 .1; H 0 .76 -.48; H .05 -.75 -.47'
ARGS = dict(cabs='6-31g**', auxbasis='cc-pvdz-ri')


def reference(atom, basis='6-31g', spin=0):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    return (scf.UHF if spin else scf.RHF)(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)


def coupled(mf, frozen=1):
    mycc = cc.CCSD(mf, frozen=frozen)
    return mycc.run(conv_tol=1e-11, conv_tol_normt=1e-9, max_cycle=100)


def total(pt, key):
    return sum(p['weight'] * p[key] for p in pt.pairs)


@pytest.fixture(scope='module')
def water():
    return coupled(reference(WATER))


def unfitted_terms(f12):
    """Ladder energy without and with CABS and coupling energy of an RHF
    reference from unfitted integrals, spin-summed and without a pair loop."""
    sp, mycc = f12.space, f12._cc
    n, no, act = sp.nobs, sp.nocc[0], sp.act[0]
    at = Atom(sp)
    f = at.integral('f').transpose(0, 2, 1, 3)
    gf = at.integral('gf').transpose(0, 2, 1, 3)[:n, :n]
    nri = sp.rimol.nao
    eri = sp.rimol.intor('int2e', aosym='s1').reshape((nri,) * 4)
    c = sp.coeff[0]
    g = np.einsum('mnrs,mp,nt,sq->ptrq',
                  eri, c[:, :n], c, c, optimize=True)
    g = np.einsum('ptrq,rs->ptsq', g, c[:, :n], optimize=True)      # (p t|s q)
    v = gf - np.einsum('ptsq,tqij->psij', g[:, :n, :, :n], f[:n, :n], optimize=True)
    vc = v - np.einsum('ptsq,tqij->psij', g[:, :no, :, n:], f[:no, n:], optimize=True)
    vc -= np.einsum('ptsq,tqij->psij', g[:, n:, :, :no], f[n:, :no], optimize=True)
    fk = sp.fock[0]
    cab = (np.einsum('ac,cbij->abij', fk[no:n, n:], f[n:, no:n])
           + np.einsum('bc,acij->abij', fk[no:n, n:], f[no:n, n:]))
    amp = np.zeros_like(v)
    amp[no:, no:] = mycc.t2.transpose(2, 3, 0, 1)
    for i, p in enumerate(act):
        amp[p, no:, i] += mycc.t1.T
        amp[no:, p, :, i] += mycc.t1.T

    def energy(a, w):
        w = .375 * w + .125 * w.transpose(0, 1, 3, 2)
        return 2 * np.einsum('pqij,pqij', a, 2 * w - w.transpose(1, 0, 2, 3))

    def split(w):
        doubles = energy(amp[no:, no:], w[no:, no:])
        return energy(amp, w) - doubles, doubles
    return split(v), split(vc), energy(amp[no:, no:], cab)


@pytest.mark.parametrize('element,obs,cabs,lmax,frozen,tol', [
    ('He', HE_OBS, HE_CABS, 2, None, 1e-8), ('Ne', '6-31g', NE_CABS, 4, 1, 3e-8)])
def test_unfitted_intermediates(element, obs, cabs, lmax, frozen, tol):
    mycc = coupled(reference(element, obs), frozen)
    z = .15 * 1.7**np.arange(16) if element == 'He' else .12 * 1.5**np.arange(27)
    ref = None
    for full in (False, True):
        for ladder in ('exact', 'df'):
            f12 = CCSDF12(mycc, cabs, even(element, z, lmax), ladder=ladder,
                          cabs_ladder=full).run()
            ref = ref or unfitted_terms(f12)
            assert (f12.e_singles, f12.e_doubles) == pytest.approx(ref[full], abs=tol)
            assert total(f12, 'coupling') == pytest.approx(ref[2], abs=tol)
    assert abs(sum(ref[1]) - sum(ref[0])) > 1e-5 and abs(ref[2]) > 1e-5


TERMS = ('e_2v', 'e_b', 'e_xf', 'e_singles', 'e_doubles', 'e_coupling', 'e_f12', 'e_cabs')


@pytest.mark.parametrize('density_fit_scf', [False, True])
def test_full_domains_and_direct_terms(water, density_fit_scf):
    mf = water._scf
    if density_fit_scf:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit').run(
            conv_tol=1e-13, conv_tol_grad=1e-9)
    fitted = dfccsd.RCCSD(mf, frozen=1).density_fit(auxbasis=ARGS['auxbasis'])
    fitted.run(conv_tol=1e-12, conv_tol_normt=1e-10)
    solver = local(mf)
    for approx in ('C', 'D'):
        a = CCSDF12(fitted, approximation=approx, **ARGS).run()
        b = DLPNOF12(solver, ARGS['cabs'], approximation=approx).run()
        assert a.ladder == 'df'
        assert a.e_ccsd == pytest.approx(b.e_dlpno, abs=2e-9)
        assert a.e_tot == pytest.approx(b.e_tot, abs=4e-9)
        for key in TERMS:
            assert getattr(a, key) == pytest.approx(getattr(b, key), abs=3e-9), key
        expected = direct_terms(a.space, fitted)
        assert (a.e_singles, a.e_doubles, a.e_coupling) == pytest.approx(expected, abs=1e-11)
        assert total(a, 'f12') == pytest.approx(a.e_f12, abs=1e-12)
        assert a.e_f12 == pytest.approx(
            a.e_2v + a.e_b - a.e_xf + a.e_singles + a.e_doubles + a.e_coupling, abs=1e-12)


def test_no_geminal_and_triples(water):
    f12 = CCSDF12(water, geminal=([1.], [0.]), **ARGS)
    with pytest.raises(ValueError, match='run CCSD-F12'):
        f12.ccsd_t()
    assert f12.kernel() == water.e_corr
    assert f12.e_f12 == 0.
    assert f12.e_tot == pytest.approx(water.e_tot + f12.e_cabs, abs=1e-12)
    f12 = CCSDF12(water, **ARGS).run()
    assert f12.ladder == 'exact'
    assert f12.e_t == 0.
    et = water.ccsd_t()
    assert et < -1e-4
    for repeat in range(2):
        assert f12.ccsd_t() == pytest.approx(et, abs=1e-12)
        assert f12.e_tot == pytest.approx(water.e_tot + f12.e_f12 + f12.e_cabs + et, abs=1e-12)
    f12.kernel()
    assert f12.e_t == 0.


def test_linearity_and_changed_reference(water):
    a = CCSDF12(water, **ARGS).run()
    cc1 = water.copy()
    cc1.t1 = -2.25 * water.t1
    cc1.t2 = .73 * water.t2
    b = CCSDF12(cc1, **ARGS).run()
    assert abs(a.e_singles) > 1e-5
    assert b.e_singles == pytest.approx(-2.25 * a.e_singles, abs=1e-12)
    assert b.e_doubles == pytest.approx(.73 * a.e_doubles, abs=1e-12)
    assert b.e_coupling == pytest.approx(.73 * a.e_coupling, abs=1e-12)
    for key in ('e_2v', 'e_b', 'e_xf', 'e_cabs'):
        assert getattr(b, key) == pytest.approx(getattr(a, key), abs=1e-12)
    cc1.converged = False
    with pytest.raises(ValueError, match='CCSD reference changed'):
        b.ccsd_t()


@pytest.mark.parametrize('approximation', ['C', 'D'])
def test_first_order_doubles_limit(water, approximation):
    """Strip the CC ladder, add the MP2-only quadratic term explicitly."""
    mycc = water.copy()
    pt = MP2F12(mycc._scf, frozen=1, approximation=approximation, fit='operator', **ARGS).run()
    sp, e = pt.space, pt.mo_energy[0]
    mycc.t1, mycc.t2 = np.zeros_like(water.t1), np.zeros_like(water.t2)
    no, n = sp.nocc[0], sp.nobs
    relaxation = 0.
    for i, j in np.ndindex(mycc.t2.shape[:2]):
        p, q = sp.act[0][i], sp.act[0][j]
        gap = e[no:, None] + e[None, no:] - e[p] - e[q]
        mycc.t2[i, j] = -sp.pair('g', i, j)[no:n, no:n] / gap
        f = sp.pair('f', i, j)
        w = sp.project((3*f + f.T) / 8)
        cab = (sp.fock[0] @ w + w @ sp.fock[0])[no:n, no:n]
        relaxation -= np.sum(cab * (2 * cab - cab.T) / gap)
    a = CCSDF12(mycc, approximation=approximation, **ARGS).run()
    assert relaxation < -1e-6 and abs(a.e_doubles) > 1e-4 and a.e_singles == 0.
    assert a.e_f12 - a.e_doubles + relaxation == pytest.approx(pt.e_f12, abs=1e-11)


@pytest.mark.parametrize('ladder', ['exact', 'df'])
def test_degenerate_occupied_rotation_and_block_size(ladder):
    cc0 = coupled(reference('Ne'))
    cc1 = cc0.copy()
    cc1._scf = cc0._scf.copy()
    u = np.eye(cc0.t1.shape[0])
    u[1:, 1:] = np.linalg.qr(np.random.default_rng(734).normal(size=(3, 3)))[0]
    c = cc0.mo_coeff.copy()
    c[:, 1:5] = c[:, 1:5] @ u
    cc1.mo_coeff = cc1._scf.mo_coeff = c
    cc1.t1 = u.T @ cc0.t1
    cc1.t2 = np.einsum('ik,jl,ijab->klab', u, u, cc0.t2, optimize=True)
    args = dict(ARGS, ladder=ladder, cabs_ladder=True)
    a, b = CCSDF12(cc0, **args).run(), CCSDF12(cc1, max_memory=.01, **args).run()
    for key in TERMS:
        assert getattr(a, key) == pytest.approx(getattr(b, key), abs=1e-10), key


@pytest.mark.parametrize('ladder', ['exact', 'df'])
def test_separated_fragments(ladder):
    parts = ['He 0 0 0', 'H 0 0 200; H 0 0 200.74']
    runs = [CCSDF12(coupled(reference(a), None), ladder=ladder, **ARGS).run()
            for a in parts + ['; '.join(parts)]]
    for key in ('e_ccsd', 'e_f12', 'e_cabs'):
        a, b, ab = (getattr(r, key) for r in runs)
        assert ab == pytest.approx(a + b, abs=5e-9), key


@pytest.mark.parametrize('name', ['he', 'ne', 'h2o'])
def test_orca(name):
    data = json.loads((DATA / 'mp2_f12_orca7.json').read_text())
    ref = json.loads((DATA / 'ccsd_f12_orca7.json').read_text())['energies'][name]['D']
    case = data['cases'][name]
    mycc = coupled(reference(case['atom'], data['basis']['D']), case['frozen'] or None)
    for method, approximation in (('ri', 'C'), ('rid', 'D')):
        f12 = CCSDF12(mycc, None if name == 'he' else 'cc-pvdz-f12-optri', 'cc-pvtz-ri',
                      gamma=.9, approximation=approximation).run()
        e_scf, e_ccsd, e_f12, e_cabs, e_t = ref[method]
        assert mycc._scf.e_tot == pytest.approx(e_scf, abs=5e-9)
        assert f12.e_ccsd == pytest.approx(e_ccsd, abs=5e-9)
        assert f12.e_f12 == pytest.approx(e_f12, abs=1e-8)
        assert f12.e_cabs == pytest.approx(e_cabs, abs=5e-9)
        if method == 'ri':
            assert f12.ccsd_t() == pytest.approx(e_t, abs=5e-9)


def test_unsupported(water):
    for obj in [water._scf, qcisd.QCISD(water._scf), cc.CCSD(water._scf.to_uhf()),
                cc.CCSD(reference('O 0 0 0; H 0 0 .97', spin=1))]:
        with pytest.raises(NotImplementedError, match='RHF CCSD object'):
            CCSDF12(obj, **ARGS)
    with pytest.raises(ValueError, match='ladder'):
        CCSDF12(water, ladder='ri', **ARGS)
    with pytest.raises(ValueError, match='converge the CCSD'):
        CCSDF12(cc.CCSD(water._scf), **ARGS).run()
    for key, bad, match in [('mo_coeff', -water.mo_coeff, 'orbitals differ'),
                            ('frozen', [0], 'frozen must'),
                            ('t2', water.t2.astype(complex), 'amplitudes'),
                            ('t1', water.t1[1:], 'amplitudes')]:
        other = water.copy()
        setattr(other, key, bad)
        with pytest.raises(ValueError, match=match):
            CCSDF12(other, **ARGS).run()
    for option in ('frozen', 'relaxation', 'scale_triples'):
        with pytest.raises(TypeError):
            CCSDF12(water, **{option: True}, **ARGS)


@pytest.mark.parametrize('solver', ['exact', 'df', 'df-scf'])
def test_gpu_contractions(water, solver):
    cupy = pytest.importorskip('cupy')
    try:
        cupy.zeros(1)
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    from gpu4pyscf.cc import ccsd_incore

    from electrolites import enable, patch
    from electrolites.dfccsd import DFCCSD

    mf = water._scf
    if solver == 'df-scf':
        mf = mf.density_fit(auxbasis='def2-universal-jkfit').run(
            conv_tol=1e-13, conv_tol_grad=1e-9)
    if solver == 'exact':
        # GPU4PySCF 1.8.1's unpatched incore solver mishandles frozen
        # orbitals before the F12 step. Exercise the production GPU solver.
        patch('fastccsd')
        enable('ccsd_t')
        device, ref = ccsd_incore.CCSD(mf.to_gpu(), frozen=1), water
    else:
        device = DFCCSD(mf.to_gpu(), frozen=1, auxbasis=ARGS['auxbasis'])
        ref = dfccsd.RCCSD(mf, frozen=1).density_fit(auxbasis=ARGS['auxbasis'])
        ref.run(conv_tol=1e-11, conv_tol_normt=1e-9, max_cycle=100)
    device.conv_tol, device.conv_tol_normt, device.max_cycle = 1e-11, 1e-9, 100
    device.kernel()
    for ladder, approximation, full in [(None, 'C', False), ('exact', 'D', False),
                                       ('df', 'D', True), ('exact', 'C', True)]:
        kw = dict(ARGS, ladder=ladder, approximation=approximation, cabs_ladder=full)
        a, b = (CCSDF12(m, **kw).run() for m in (ref, device))
        assert b.space.xp is cupy
        assert isinstance(b.space.factor('f')[0], cupy.ndarray)
        for key in ('e_ccsd', *TERMS):
            assert getattr(b, key) == pytest.approx(getattr(a, key), abs=1e-9), key
    assert b.ccsd_t() == pytest.approx(a.ccsd_t(), abs=1e-9)
