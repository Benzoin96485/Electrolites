"""CCSD(2)_F12: intermediates, limits, invariances and energies (roadmap D06)."""
import json
import pathlib

import numpy as np
import pytest
from pyscf import cc, gto, scf
from pyscf.cc import dfccsd, qcisd
from test_mp2_f12 import HE_CABS, HE_OBS, NE_CABS, Atom, even

from electrolites.ccsd_f12 import CCSDF12
from electrolites.mp2_f12 import F12Space, MP2F12

DATA = pathlib.Path(__file__).parents[1] / 'benchmarks/data'
WATER = 'O 0 0 .1; H 0 .76 -.48; H .05 -.75 -.47'
ARGS = dict(cabs='6-31g**', auxbasis='cc-pvdz-ri')


def reference(atom, basis='6-31g', spin=0, uhf=False):
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    return (scf.UHF if spin or uhf else scf.RHF)(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)


def coupled(mf, frozen=1):
    mycc = cc.CCSD(mf, frozen=frozen)
    return mycc.run(conv_tol=1e-11, conv_tol_normt=1e-9, max_cycle=100)


def total(pt, key):
    return sum(p['weight'] * p[key] for p in pt.pairs)


@pytest.fixture(scope='module')
def water():
    return coupled(reference(WATER))


@pytest.fixture(scope='module')
def oh():
    return coupled(reference('O 0 0 0; H 0 0 .97', spin=1))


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

    return energy(amp, v), energy(amp, vc), energy(amp[no:, no:], cab)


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
            assert total(f12, 'ladder') == pytest.approx(ref[full], abs=tol)
            assert total(f12, 'coupling') == pytest.approx(ref[2], abs=tol)
    assert abs(ref[1] - ref[0]) > 1e-5 and abs(ref[2]) > 1e-5


def test_no_geminal_is_ccsd(water, oh):
    for mycc in (water, oh):
        f12 = CCSDF12(mycc, geminal=([1.], [0.]), **ARGS).run()
        assert f12.e_f12 == 0
        assert f12.e_corr == mycc.e_corr
        assert f12.e_tot == pytest.approx(mycc.e_tot + f12.e_cabs, abs=1e-12)


@pytest.mark.parametrize('case', ['water', 'oh'])
@pytest.mark.parametrize('approximation', ['C', 'D'])
def test_first_order_doubles_give_mp2_f12(case, approximation, request):
    """MP1 doubles without singles: all terms but V_ab t_ab are MP2-F12."""
    mycc = request.getfixturevalue(case).copy()
    kw = dict(ARGS, approximation=approximation, fit='operator')
    pt = MP2F12(mycc._scf, frozen=1, **kw).run()
    sp, e = pt.space, pt.mo_energy
    t1, t2 = [], []
    for s in range(sp.nspin):
        t1.append(np.zeros((len(sp.act[s]), sp.nobs - sp.nocc[s])))
        for t in range(s, sp.nspin):
            o1, o2, n = sp.nocc[s], sp.nocc[t], sp.nobs
            g = np.array([[sp.pair('g', sp.start[s] + i, sp.start[t] + j, s, t)[o1:n, o2:n]
                           for j in range(len(sp.act[t]))] for i in range(len(sp.act[s]))])
            if sp.nspin == 2 and s == t:
                g = g - g.transpose(0, 1, 3, 2)
            t2.append(-g / (e[s][o1:, None] + e[t][o2:] - e[s][sp.act[s]][:, None, None, None]
                            - e[t][sp.act[t]][:, None, None]))
    mycc.t1, mycc.t2 = (t1[0], t2[0]) if sp.nspin == 1 else (t1, t2)
    f12 = CCSDF12(mycc, relaxation=True, **kw).run()
    assert abs(total(f12, 'ladder')) > 1e-3
    assert f12.e_f12 - total(f12, 'ladder') == pytest.approx(pt.e_f12, abs=1e-11)
    # the relaxation is the only difference to the default
    off = CCSDF12(mycc, **kw).run()
    assert f12.e_f12 - off.e_f12 == pytest.approx(total(f12, 'relaxation'), abs=1e-12)


@pytest.mark.parametrize('ladder', ['exact', 'df'])
@pytest.mark.parametrize('kw', [{}, dict(approximation='D', cabs_ladder=True, relaxation=True)])
def test_uhf_equals_rhf(water, ladder, kw):
    a = CCSDF12(water, ladder=ladder, **ARGS, **kw).run()
    u = coupled(scf.addons.convert_to_uhf(water._scf))
    b = CCSDF12(u, ladder=ladder, **ARGS, **kw).run()
    assert b.e_f12 == pytest.approx(a.e_f12, abs=1e-9)
    assert b.e_cabs == pytest.approx(a.e_cabs, abs=1e-10)
    assert b.ccsd_t() == pytest.approx(a.ccsd_t(), abs=1e-9)
    assert b.e_tot == pytest.approx(a.e_tot, abs=2e-9)


def test_spin_exchange(oh):
    mf = oh._scf
    flip = scf.UHF(gto.M(atom=mf.mol.atom, basis='6-31g', spin=-1, verbose=0))
    flip.mo_coeff, flip.mo_energy, flip.mo_occ = mf.mo_coeff[::-1], mf.mo_energy[::-1], mf.mo_occ[::-1]
    flip.converged, flip.e_tot = True, mf.e_tot
    e = [CCSDF12(m, **ARGS).run().e_f12 for m in (oh, coupled(flip))]
    assert e[0] == pytest.approx(e[1], abs=1e-9)


@pytest.mark.parametrize('case', ['water', 'oh'])
@pytest.mark.parametrize('ladder', ['exact', 'df'])
def test_occupied_rotation(case, ladder, request):
    """The amplitude terms are traces over the active occupied orbitals."""
    mycc = request.getfixturevalue(case)
    f12 = CCSDF12(mycc, ladder=ladder, **ARGS).run()
    keys = 'v', 'x', 'b', 'ladder', 'coupling'
    ref = {k: total(f12, k) for k in keys}
    old = [p['ladder'] for p in f12.pairs]
    sp, rng = f12.space, np.random.default_rng(2)
    c, u = [], []
    for s in range(sp.nspin):
        c.append(sp.coeff[s][:f12.mol.nao, :sp.nobs].copy())
        a = sp.act[s]
        u.append(np.linalg.qr(rng.normal(size=(len(a), len(a))))[0])
        c[s][:, a] = c[s][:, a] @ u[s]
    f12.space = F12Space(f12.mol, c, sp.nocc, 1, f12.cabs, f12.auxbasis, f12.geminal,
                         fit=f12.fit)
    f12._t1 = [np.einsum('ia,ij->ja', t, u[min(s, len(u) - 1)]) for s, t in enumerate(f12._t1)]
    f12._t2 = {k: np.einsum('ijab,ik,jl->klab', t, u[k[0]], u[k[1]], optimize=True)
               for k, t in f12._t2.items()}
    f12._k = f12._exact_ladder() if ladder == 'exact' else None
    f12.sum_pairs()
    assert max(abs(p['ladder'] - v) for p, v in zip(f12.pairs, old)) > 1e-4
    for k in keys:
        assert total(f12, k) == pytest.approx(ref[k], abs=1e-9), k


@pytest.mark.parametrize('ladder', ['exact', 'df'])
def test_size_consistency(ladder):
    """Two unlike fragments 100 Angstrom apart, one of them open-shell."""
    kw = dict(ARGS, ladder=ladder, relaxation=True)
    parts = [('Li 0 0 0', 1), ('H 0 0 100; H 0 0 100.74', 0)]
    runs = [CCSDF12(coupled(reference(a, '6-31g**', s, uhf=True), None), **kw).run()
            for a, s in parts + [('; '.join(p[0] for p in parts), 1)]]
    for key in ('e_ccsd', 'e_f12', 'e_cabs'):
        a, b, ab = (getattr(r, key) for r in runs)
        assert ab == pytest.approx(a + b, abs=5e-9), key


def test_fitted_solver_and_triples(water):
    fitted = dfccsd.RCCSD(water._scf, frozen=1).density_fit(auxbasis='cc-pvdz-ri')
    fitted.run(conv_tol=1e-11, conv_tol_normt=1e-9)
    a, b = CCSDF12(water, **ARGS).run(), CCSDF12(fitted, scale_triples=True, **ARGS).run()
    assert (a.ladder, b.ladder) == ('exact', 'df')
    assert a.e_f12 == pytest.approx(b.e_f12, abs=3e-4)
    assert a.e_t == 0
    assert a.ccsd_t() == pytest.approx(water.ccsd_t(), abs=1e-12)
    assert a.e_tot == pytest.approx(
        water._scf.e_tot + water.e_corr + a.e_f12 + a.e_cabs + a.e_t, abs=1e-12)
    scale = (fitted.e_corr + b.e_f12) / fitted.e_corr
    assert b.ccsd_t() == pytest.approx(scale * fitted.ccsd_t(), abs=1e-12)
    # the fitted ladder is the contraction with V_pq
    sp, t = b.space, b._pair_amplitude(0, 0, 2, 0)
    c = CCSDF12(fitted, cabs_ladder=True, **ARGS).run()
    pair = {p['pair']: p['weight'] * p['ladder'] for p in c.pairs}
    v = sp.v_matrix(2, 0, (.375, .125))
    same = sp.v_matrix(2, 0, (.25, -.25))
    ref = 4 * (t * v).sum() + 2 * ((t - t.T) * same).sum()
    assert pair['singlet', 0, 2, 0] + pair['triplet', 0, 2, 0] == pytest.approx(ref, abs=1e-10)


@pytest.mark.parametrize('name', ['he', 'ne', 'nh2'])
def test_orca(name):
    data = json.loads((DATA / 'mp2_f12_orca7.json').read_text())
    ref = json.loads((DATA / 'ccsd_f12_orca7.json').read_text())['energies'][name]['D']
    case = data['cases'][name]
    mycc = coupled(reference(case['atom'], data['basis']['D'], case['spin']), case['frozen'] or None)
    for method, approximation in (('ri', 'C'), ('rid', 'D')):
        f12 = CCSDF12(mycc, None if name == 'he' else 'cc-pvdz-f12-optri', 'cc-pvtz-ri',
                      gamma=.9, approximation=approximation).run()
        e_scf, e_ccsd, e_f12, e_cabs = ref[method][:4]
        # ORCA's UHF code relaxes the opposite-spin pairs, its RHF code none
        extra = sum(p['relaxation'] for p in f12.pairs if p['pair'][0] == 'opposite')
        assert mycc._scf.e_tot == pytest.approx(e_scf, abs=5e-9)
        assert f12.e_ccsd == pytest.approx(e_ccsd, abs=5e-9)
        assert f12.e_f12 + extra == pytest.approx(e_f12, abs=1e-8)
        assert f12.e_cabs == pytest.approx(e_cabs, abs=5e-9)


def test_unsupported(water):
    with pytest.raises(NotImplementedError, match='CCSD object'):
        CCSDF12(qcisd.QCISD(water._scf), **ARGS)
    with pytest.raises(NotImplementedError, match='CCSD object'):
        CCSDF12(water._scf, **ARGS)
    with pytest.raises(ValueError, match='ladder'):
        CCSDF12(water, ladder='ri', **ARGS)
    with pytest.raises(ValueError, match='frozen core'):
        CCSDF12(water, frozen=1, **ARGS)
    with pytest.raises(ValueError, match='converge the CCSD'):
        CCSDF12(cc.CCSD(water._scf), **ARGS).run()
    other = water.copy()
    other.mo_coeff = -water.mo_coeff
    with pytest.raises(ValueError, match='orbitals differ'):
        CCSDF12(other, **ARGS).run()
    with pytest.raises(ValueError, match='frozen must be'):
        CCSDF12(coupled(water._scf, [0]), **ARGS).run()
    roks = scf.ROHF(gto.M(atom='O 0 0 0; H 0 0 .97', basis='6-31g', spin=1, verbose=0)).run()
    with pytest.raises((NotImplementedError, ValueError)):
        CCSDF12(coupled(roks), **ARGS).run()


@pytest.mark.parametrize('case', ['water', 'oh'])
@pytest.mark.parametrize('ladder', ['exact', 'df'])
def test_gpu_contractions(case, ladder, request):
    cupy = pytest.importorskip('cupy')
    try:
        cupy.zeros(1)
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    pytest.importorskip('gpu4pyscf')
    from electrolites.dfccsd import DFCCSD
    from electrolites.dfuccsd import DFUCCSD
    host = request.getfixturevalue(case)
    gpu = (DFCCSD if case == 'water' else DFUCCSD)(
        host._scf.to_gpu(), frozen=1, auxbasis='cc-pvdz-ri')
    gpu.conv_tol, gpu.conv_tol_normt, gpu.max_cycle = 1e-11, 1e-9, 100
    gpu.kernel()
    ref = host.density_fit(auxbasis='cc-pvdz-ri')
    ref.run(conv_tol=1e-11, conv_tol_normt=1e-9, max_cycle=100)
    a, b = (CCSDF12(m, ladder=ladder, **ARGS).run() for m in (ref, gpu))
    assert isinstance(b.space.factor('f')[0], cupy.ndarray)
    for key in ('e_ccsd', 'e_f12', 'e_cabs'):
        assert getattr(b, key) == pytest.approx(getattr(a, key), abs=1e-9)
    assert b.ccsd_t() == pytest.approx(a.ccsd_t(), abs=1e-9)
    if case == 'water':
        from gpu4pyscf.cc import ccsd_incore
        exact = ccsd_incore.CCSD(host._scf.to_gpu(), frozen=1)
        exact.conv_tol, exact.conv_tol_normt = 1e-11, 1e-9
        exact.kernel()
        c, d = (CCSDF12(m, ladder=ladder, **ARGS).run() for m in (host, exact))
        assert d.space.xp is cupy
        assert d.e_f12 == pytest.approx(c.e_f12, abs=1e-9)
