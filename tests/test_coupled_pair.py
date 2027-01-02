"""NCEPA/2 and /3 of a UHF, CPF, NCPF and OOCCD(T) against explicit pair sums,
determinant algebra, spin-orbital equations, FCI and published energies.
See docs/M5_COUPLED_PAIR.md."""
import functools
import itertools

import numpy as np
import pytest
from pyscf import ao2mo, fci, gto, scf

from benchmarks import coupled_pair as bench
from electrolites import cc_family as cf
from electrolites import pccsd
from test_cc_family import SPIN, Determinants, _engine, _random, _scf, reference

TIGHT = dict(conv_tol=1e-11, conv_tol_normt=1e-9)


# ------------------------------------------------------- coupled-pair methods
def _labels(det, spatial):
    """Every single and double as a label: (i,) and (i, j), i <= j. Spin
    orbitals are numbered with all alpha orbitals first, spatial ones by i."""
    na, nb = det.nelec

    def name(s, i):
        return i if spatial else i+s*na
    singles = {(s, i): (name(s, i),) for s, n in enumerate((na, nb)) for i in range(n)}
    doubles = {(s, u, i, j): tuple(sorted((name(s, i), name(u, j))))
               for s, u in SPIN for i in range(det.nelec[s]) for j in range(det.nelec[u])
               if s != u or i < j}
    return singles, doubles


def _topological(variant, new, n):
    """T_PQ of the manual for occupation number ``n`` of each orbital."""
    def t1(p, q):
        (i, j), (k, m) = (p*2)[:2], (q*2)[:2]
        return ((i == k)+(i == m)+(j == k)+(j == m))/(2*n)

    def t2(p, q):
        return float(tuple((p*2)[:2]) == tuple((q*2)[:2]))

    def matrix(p, q):
        if new and len(q) == 1:
            return 0.
        x = {1: t1(p, q), 2: t2(p, q), 3: 2*t1(p, q)-t2(p, q)}[variant]
        return x*(2 if new and len(p) == 1 else 1)
    return matrix


def _classes(det, t1, t2, spatial):
    """FCI vectors of the amplitudes, one for each label."""
    singles, doubles = _labels(det, spatial)
    out = {}
    for (s, i), p in singles.items():
        x = [np.zeros_like(t) for t in t1]
        x[s][i] = t1[s][i]
        out[p] = out.get(p, 0)+det.t1(x, det.ref)
    for (s, u, i, j), p in doubles.items():
        x = {k: np.zeros_like(t) for k, t in t2.items()}
        x[s, u][i, j] = t2[s, u][i, j]
        if s == u:
            x[s, u][j, i] = t2[s, u][j, i]
        out[p] = out.get(p, 0)+det.t2(x, det.ref)
    return out


def _functional(det, vec, topo):
    """The functional written with the vectors of every class."""
    norm = {p: 1+sum(topo(q, p)*(x**2).sum() for q, x in vec.items()) for p in vec}
    total = sum(x/norm[p]**.5 for p, x in vec.items())
    first = sum(2*det.ham(x)[0, 0]/norm[p] for p, x in vec.items())
    return first+(total*(det.ham(total)-det.e0*total)).sum()


@pytest.mark.parametrize('name, frozen', [('beh', 0), ('ch2', 1), ('lih', 0)])
def test_functionals(name, frozen):
    """Random amplitudes: E equals the explicit double sum over pairs, and the
    amplitude equations are its derivative."""
    mf = reference(name)
    eng, det = _engine(mf, frozen), Determinants(mf, frozen)
    t1, t2 = _random(eng)
    d1, d2 = _random(eng, 2)
    step = 1e-3
    for method in cf.FUNCTIONALS:
        if not eng.restricted and method in ('cpf/2', 'cpf/3'):
            continue
        kind = cf.METHODS[method][2]
        topo = _topological(int(kind[-1]), kind[0] == 'n', 2 if eng.restricted else 1)

        def energy(x):
            a = [t+x*d for t, d in zip(t1, d1)]
            b = {k: t2[k]+x*d2[k] for k in SPIN}
            return _functional(det, _classes(det, a, b, eng.restricted), topo)
        e, r1, r2 = eng.functional(kind, t1, t2)
        assert abs(e-energy(0)) < 1e-9, method
        # dE/dC_P = 2 (V + r - D C)/N_P
        n1, n2 = eng.coupled(
            kind, {k: (t2[k]**2).sum((2, 3))*(.5 if k[0] == k[1] else 1) for k in SPIN},
            [(t**2).sum(1) for t in t1], transpose=True)
        want = 0.
        for s in (0, 1):
            gap = eng.eo[s][:, None]-eng.ev[s]
            want += 2*((r1[s]-gap*t1[s])*d1[s]/(1+n1[s])[:, None]).sum()
        for s, u in SPIN:
            gap = (eng.eo[s][:, None]-eng.ev[s])[:, None, :, None]+(
                eng.eo[u][:, None]-eng.ev[u])[None, :, None, :]
            v = eng.exchange(s, u).transpose(0, 2, 1, 3)
            x = (v+r2[s, u]-gap*t2[s, u])*d2[s, u]/(1+n2[s, u])[:, :, None, None]
            want += 2*(.25 if s == u else 1)*x.sum()
        slope = [(energy(h)-energy(-h))/(2*h) for h in (step, 2*step)]
        assert abs((4*slope[0]-slope[1])/3-want) < 1e-8, method


@pytest.mark.parametrize('name, frozen', [('beh', 0), ('ch2', 1)])
def test_open_shell_shifts(name, frozen):
    """NCEPA/2 and NCEPA/3 of a UHF from the spin-orbital pair energies."""
    mf = reference(name)
    eng = _engine(mf, frozen)
    t1, t2 = _random(eng)
    p = {k: np.einsum('ijab,ijab->ij', eng.exchange(*k).transpose(0, 2, 1, 3), t2[k])
         * (.5 if k[0] == k[1] else 1) for k in SPIN}
    pair = np.block([[p[0, 0], p[0, 1]], [p[0, 1].T, p[1, 1]]])
    na, total = eng.nocc[0], pair.sum(1)
    part = slice(0, na), slice(na, None)
    for kind, single, double in (('ncepa2', 0*total, pair),
                                 ('ncepa3', 4*total, total[:, None]+total-pair)):
        r1, r2 = [0*t for t in t1], {k: 0*t for k, t in t2.items()}
        eng.shifted(kind, t1, t2, r1, r2)
        for s in (0, 1):
            np.testing.assert_allclose(r1[s], -single[part[s]][:, None]*t1[s], atol=1e-13)
        for s, u in SPIN:
            x = double[part[s], part[u]][:, :, None, None]
            np.testing.assert_allclose(r2[s, u], -x*t2[s, u], atol=1e-13)


def test_two_electrons():
    """CPF is exact for a singlet pair. NCPF and NCEPA are not, because of
    their singles."""
    mf = reference('h2')
    exact = fci.FCI(mf).kernel()[0]
    for method, x in (('cpf/1', mf), ('cpf/2', mf), ('cpf/3', mf), ('cpf', mf.to_uhf())):
        r = cf.kernel(x, method, **TIGHT)
        assert r.converged and abs(r.e_tot-exact) < 1e-9, method
    for method in ('ncpf/1', 'ncpf/2', 'ncpf/3', 'ncepa/2', 'ncepa/3'):
        assert abs(cf.kernel(mf.to_uhf(), method, **TIGHT).e_tot-exact) > 1e-6, method


def test_size_consistency():
    """BeH and a distant H2, and two distant H2 for the RHF variants."""
    atoms = 'Be 0 0 0; H 0 0 1.35', 'H 0 200 0; H 0 200 .9'
    parts = [_scf(atoms[0], spin=1), _scf(atoms[1]), _scf('; '.join(atoms), spin=1)]
    for method in ('ncepa/2', 'ncepa/3', 'cpf/1', 'ncpf/1', 'ncpf/2', 'ncpf/3'):
        e = []
        for x in parts:
            r = cf.kernel(x, method, localize=True, **TIGHT)
            assert r.converged
            e.append(r.e_corr)
        assert abs(e[2]-e[0]-e[1]) < 2e-8, method
    one = reference('h2')
    two = _scf('H 0 0 0; H 0 0 .9; H 0 200 0; H 0 200 .9', 'cc-pvdz', 'RHF')
    for method in ('cpf/2', 'cpf/3'):
        a, b = (cf.kernel(x, method, localize=True, **TIGHT).e_corr for x in (one, two))
        assert abs(b-2*a) < 2e-8, method


# ------------------------------------------------------------------ OOCCD(T)
def _rotated(mf, frozen, method, **kw):
    """An OOCCD(T) result, and the reference in its semicanonical orbitals with
    the doubles and multipliers in that basis."""
    r = pccsd.kernel(mf, method, frozen=frozen, **{**TIGHT, **kw})
    assert r.converged and r.gradient < 1e-7
    ref = mf.to_uhf()
    full = [np.hstack((c[:, :frozen], x)) for c, x in zip(ref.mo_coeff, r.mo_coeff)]
    ref.mo_coeff = np.array(full)
    fock = ref.get_fock(dm=ref.make_rdm1())
    us = []
    for s, c in enumerate(r.mo_coeff):
        f, n = c.T @ fock[s] @ c, r.t1[s].shape[0]
        us.append((np.linalg.eigh(f[:n, :n])[1], np.linalg.eigh(f[n:, n:])[1]))
        full[s][:, frozen:] = np.hstack((c[:, :n] @ us[s][0], c[:, n:] @ us[s][1]))
    ref.mo_coeff = np.array(full)
    out = []
    for x in (r.t2, r.l2):
        out.append({(s, u): np.einsum('ijab,ik,jl,ac,bd->klcd', y, us[s][0], us[u][0], us[s][1],
                                      us[u][1], optimize=True) for (s, u), y in zip(SPIN, x)})
    return r, ref, *out


@pytest.mark.parametrize('name, frozen', [('beh', 0), ('lih', 0), ('ch2', 1)])
def test_triples_from_determinants(name, frozen):
    """T3 from the projection of H T2|0>, and <0|X2 H T3|0> in the full
    determinant space with X2 = T2+ or L2. Here f_ia enters by itself."""
    for method in ('ooccd(t)', 'ooccd(at)'):
        r, ref, t2, l2 = _rotated(reference(name), frozen, method)
        det = Determinants(ref, frozen)
        d = det.t2(t2, det.ref)
        f = [c[:, frozen:].T @ x @ c[:, frozen:]
             for c, x in zip(ref.mo_coeff, ref.get_fock(dm=ref.make_rdm1()))]
        fia = [x[:n, n:] for x, n in zip(f, det.nelec)]
        assert max(abs(x).max() for x in fia) > 1e-4
        source = det.ham(d)-det.t1(fia, d)      # without the disconnected f_ia T2
        triple = np.where(det.rank == 3, source, 0.)
        triple[det.rank == 3] /= -det.h0[det.rank == 3]
        left = det.t2(t2 if method == 'ooccd(t)' else l2, det.ref)
        assert abs((left*det.ham(triple)).sum()-r.parts['t']) < 1e-10
        assert r.parts['t'] < -1e-7


def _spin_orbital_triples(ref, t2, l2, frozen=0):
    """The same energies from complete spin-orbital arrays."""
    mol, c = ref.mol, [x[:, frozen:] for x in ref.mo_coeff]
    na, nb = (x.shape[0] for x in (t2[0, 0], t2[1, 1]))
    n, nmo = na+nb, c[0].shape[1]
    both = np.hstack((c[0][:, :na], c[1][:, :nb], c[0][:, na:], c[1][:, nb:]))
    spin = np.array([0]*na+[1]*nb+[0]*(nmo-na)+[1]*(nmo-nb))
    same = spin[:, None] == spin
    eri = ao2mo.kernel(mol, both, compact=False).reshape((2*nmo,)*4)
    eri = eri*same[:, :, None, None]*same
    anti = eri.transpose(0, 2, 1, 3)-eri.transpose(0, 2, 3, 1)      # <pq||rs>
    fock = ref.get_fock(dm=ref.make_rdm1())
    f = sum(both.T @ fock[s] @ both*np.outer(spin == s, spin == s) for s in (0, 1))
    o, v, e = slice(n), slice(n, None), f.diagonal()

    def full(x):
        out = np.zeros((n, n)+(2*nmo-n,)*2)
        os, vs = (slice(na), slice(na, None)), (slice(nmo-na), slice(nmo-na, None))
        for s, u in itertools.product((0, 1), repeat=2):
            y = x[s, u] if s <= u else x[u, s].transpose(1, 0, 3, 2)
            out[os[s], os[u], vs[s], vs[u]] += y
            if s != u:
                out[os[s], os[u], vs[u], vs[s]] -= y.transpose(0, 1, 3, 2)
        return out

    def anti9(x):
        x = x-x.transpose(1, 0, 2, 3, 4, 5)-x.transpose(2, 1, 0, 3, 4, 5)
        return x-x.transpose(0, 1, 2, 4, 3, 5)-x.transpose(0, 1, 2, 5, 4, 3)
    t, lam = full(t2), full(l2)

    def connected(x):
        return anti9(np.einsum('jkae,bcei->ijkabc', x, anti[v, v, v, o], optimize=True)
                     - np.einsum('imbc,majk->ijkabc', x, anti[o, v, o, o], optimize=True))
    d = functools.reduce(np.add.outer, (e[o], e[o], e[o], -e[v], -e[v], -e[v]))
    return [float(((connected(x)+anti9(np.einsum('ia,jkbc->ijkabc', f[o, v], x)))
                   * connected(t)/d).sum())/36 for x in (t, lam)]


@pytest.mark.parametrize('name, frozen', [('beh', 0), ('lih', 0), ('ch2', 1)])
def test_triples_from_spin_orbitals(name, frozen):
    r, ref, t2, l2 = _rotated(reference(name), frozen, 'ooccd(t)')
    want = _spin_orbital_triples(ref, t2, l2, frozen)
    assert abs(r.parts['t']-want[0]) < 1e-10
    a = pccsd.kernel(reference(name), 'ooccd(at)', frozen=frozen, **TIGHT)
    assert abs(a.parts['t']-want[1]) < 1e-10 and abs(want[0]-want[1]) > 1e-7


def test_published_bh():
    """BH at 2.4 bohr, DZP (Cartesian d): the OCCD and asymmetric OCCD(T)
    energies of doi:10.3389/fchem.2022.982120, Table 1. Exponents and contractions
    of T. H. Dunning, J. Chem. Phys. 53, 2823 (1970), and Dunning and Hay (1977), as
    tabulated in the EMSL library and Psi4. Polarization exponents: see the document."""
    basis = {'B': gto.parse('''
B S
 2788.41 .002122
 419.039 .016171
 96.4683 .078356
 28.0694 .26325
 9.376 .596729
 1.3057 .230397
B S
 3.4062 1.
B S
 .3245 1.
B S
 .1022 1.
B P
 11.3413 .017987
 2.436 .110339
 .6836 .383111
 .2134 .64786
B P
 .0701 1.
B D
 .5 1.
'''), 'H': gto.parse('''
H S
 19.2406 .032828
 2.8992 .231208
 .6534 .817238
H S
 .1776 1.
H P
 1. 1.
''')}
    mol = gto.M(atom='B 0 0 0; H 0 0 2.4', unit='B', basis=basis, cart=True, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)
    r = pccsd.kernel(mf, 'ooccd(at)', **TIGHT)
    assert abs(r.e_hf+r.parts['sd']+25.22559167) < 2e-8
    assert abs(r.e_tot+25.226913) < 1e-6


def test_triples_invariances():
    """Spin formalism, atom order, orientation, two electrons and additivity."""
    mol = '; '.join(('O 0 0 0', 'H .1 .76 .6', 'H 0 -.8 .55'))
    moved = '; '.join(('H .8 0 .55', 'O 0 0 0', 'H -.76 .1 .6'))
    for method in ('ooccd(t)', 'ooccd(at)'):
        e = [pccsd.kernel(x, method, frozen=1, **TIGHT).parts['t'] for x in (
            _scf(mol, kind='RHF'), _scf(mol, kind='RHF').to_uhf(), _scf(moved, kind='RHF'))]
        assert max(e)-min(e) < 1e-10 and e[0] < -1e-3
        assert abs(pccsd.kernel(reference('h2'), method).parts['t']) < 1e-13
    one = _scf('Li 0 0 0; H 0 0 1.6', 'sto-3g', 'RHF')
    two = _scf('Li 0 0 0; H 0 0 1.6; Li 0 300 0; H 0 300 1.6', 'sto-3g', 'RHF')
    for method in ('ooccd(t)', 'ooccd(at)'):
        a, b = (pccsd.kernel(x, method, **TIGHT) for x in (one, two))
        assert abs(b.e_corr-2*a.e_corr) < 2e-8 and abs(b.parts['t']-2*a.parts['t']) < 1e-10


def test_triples_need_convergence():
    r = pccsd.kernel(reference('lih'), 'ooccd(t)', max_cycle=2)
    assert not r.converged and 't' not in r.parts
    with pytest.raises(NotImplementedError):
        cf.kernel(reference('beh'), 'cpf/2')


def test_orca():
    """A part of the comparison of benchmarks/coupled_pair.py."""
    rows = list(bench.compare(('ch2',), core=(True,)))
    assert len(rows) == 6
    for row, e, _ in rows:
        assert abs(e-row['energy']) < (5e-9 if 'NCEPA' in row['method'] else 2e-7)
    for row, e, trial in bench.compare(('h2',), references=('RHF',)):
        if 'NCPF' in row['method']:
            assert abs(trial-row['energy']) < 5e-9 and abs(e-row['energy']) > 1e-6


def test_gpu_matches_the_host():
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    for name in ('water', 'ch2'):
        mf = reference(name)
        mf.max_memory = 16000
        gpu = mf.to_gpu().run(conv_tol=1e-12, conv_tol_grad=1e-7)
        for aux in (None, 'cc-pvdz-ri'):
            for method in ('cpf/1', 'ncpf/3', 'ncepa/3', *(('cpf/2',) if name == 'water' else ())):
                a, b = (cf.kernel(x, method, auxbasis=aux, frozen=1, localize=True,
                                  conv_tol_normt=1e-8) for x in (mf, gpu))
                assert a.converged and b.converged
                assert abs(a.e_tot-b.e_tot) < 1e-8, (name, method, aux)
            for method in ('ooccd(t)', 'ooccd(at)'):
                a, b = (pccsd.kernel(x, method, auxbasis=aux, frozen=1, conv_tol_normt=1e-8)
                        for x in (mf, gpu))
                assert a.converged and b.converged
                assert abs(a.parts['t']-b.parts['t']) < 1e-9, (name, method, aux)
                assert abs(a.e_tot-b.e_tot) < 1e-8, (name, method, aux)
