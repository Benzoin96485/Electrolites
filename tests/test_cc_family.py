"""MPn, QCI, CI and coupled-pair energies against determinant algebra, FCI
and PySCF. See docs/M5_CC_FAMILY.md."""
import functools

import numpy as np
import pytest
from pyscf import ao2mo, ci, gto, scf
from pyscf.fci import cistring, direct_uhf

from electrolites import cc_family as cf

SPIN = (0, 0), (0, 1), (1, 1)


def _scf(atom, basis='6-31g', kind='UHF', **kw):
    mol = gto.M(atom=atom, basis=basis, verbose=0, **kw)
    return getattr(scf, kind)(mol).run(conv_tol=1e-12, conv_tol_grad=1e-9)


@functools.lru_cache
def reference(name):
    if name == 'beh':           # 3 alpha, 2 beta electrons, spin polarized
        return _scf('Be 0 0 0; H 0 0 1.35', spin=1)
    if name == 'ch2':           # triplet, used with a frozen core
        return _scf('C 0 0 0; H 0 .98 .5; H 0 -.98 .5', 'sto-3g', spin=2)
    if name == 'water':
        return _scf('O 0 0 0; H .1 .76 .6; H 0 -.8 .55', kind='RHF')
    if name == 'lih':
        return _scf('Li 0 0 0; H 0 0 1.6', kind='RHF')
    return _scf('H 0 0 0; H 0 0 .9', 'cc-pvdz', kind='RHF')


class Determinants:
    """The Hamiltonian and cluster operators on FCI vectors [alpha, beta].
    Shares nothing with the residual code but the orbitals."""

    def __init__(self, mf, frozen=0):
        uhf = mf.istype('UHF')
        c = mf.mo_coeff if uhf else (mf.mo_coeff,)*2
        occ = mf.mo_occ if uhf else (mf.mo_occ/2,)*2
        f = mf.get_fock() if uhf else (mf.get_fock(),)*2
        core = [x[:, :frozen] @ x[:, :frozen].T for x in c]
        c = [x[:, frozen:] for x in c]
        self.n = c[0].shape[1]
        self.nelec = tuple(int(o.sum())-frozen for o in occ)
        veff = scf.UHF(mf.mol).get_veff(mf.mol, np.array(core))
        h = [x.T @ (mf.get_hcore()+v) @ x for x, v in zip(c, veff)]
        self.eps = [np.diag(x.T @ g @ x) for x, g in zip(c, f)]
        g = [ao2mo.kernel(mf.mol, (c[s], c[s], c[u], c[u]), compact=False).reshape((self.n,)*4)
             for s, u in SPIN]
        self.h2e = direct_uhf.absorb_h1e(h, g, self.n, self.nelec, .5)
        # E[s][p, q] = a+_p a_q on the strings of one spin
        self.e = []
        for k in self.nelec:
            m = cistring.num_strings(self.n, k)
            x = np.zeros((self.n, self.n, m, m))
            for j, row in enumerate(cistring.gen_linkstr_index(range(self.n), k)):
                for p, q, i, sign in row:
                    x[p, q, i, j] = sign
            self.e.append(x)
        self.shape = tuple(x.shape[-1] for x in self.e)
        self.ref = np.zeros(self.shape)
        self.ref[0, 0] = 1
        self.e0 = self.ham(self.ref)[0, 0]
        # orbital energy of every determinant minus that of the reference
        d = [np.einsum('p,ppii->i', e, x) for e, x in zip(self.eps, self.e)]
        self.h0 = (d[0]-d[0][0])[:, None]+(d[1]-d[1][0])
        # excitation rank
        r = [k-sum(np.diagonal(x[i, i]) for i in range(k)) for x, k in zip(self.e, self.nelec)]
        self.rank = np.rint(np.asarray(r[0])[:, None]+np.asarray(r[1])).astype(int)

    def ham(self, c):
        return direct_uhf.contract_2e(self.h2e, c, self.n, self.nelec).reshape(self.shape)

    def ov(self, s):
        o = self.nelec[s]
        return self.e[s][o:, :o]                # [a, i]

    def t1(self, t, c):
        return (np.einsum('ia,aikl->kl', t[0], self.ov(0)) @ c
                + c @ np.einsum('ia,aikl->kl', t[1], self.ov(1)).T)

    def t2(self, t, c):
        a, b = self.ov(0), self.ov(1)
        x = np.tensordot(a, c, (3, 0))          # [a, i, K, L]
        out = np.einsum('ijab,aikl,bjml->km', t[0, 1], x, b, optimize=True)
        x = np.tensordot(t[0, 0], a, ((1, 3), (1, 0)))
        out += .25*np.einsum('iakl,aimk->ml', x, a, optimize=True) @ c
        x = np.tensordot(t[1, 1], b, ((1, 3), (1, 0)))
        return out+.25*c @ np.einsum('iakl,aimk->ml', x, b, optimize=True).T

    def singles(self, r):
        return [np.einsum('aik,k->ia', self.ov(0)[..., 0], r[:, 0]),
                np.einsum('aik,k->ia', self.ov(1)[..., 0], r[0])]

    def doubles(self, r):
        a, b = self.ov(0), self.ov(1)
        out = {(0, 1): np.einsum('aik,bjl,kl->ijab', a[..., 0], b[..., 0], r)}
        for s, x, v in ((0, a, r[:, 0]), (1, b, r[0])):
            out[s, s] = np.einsum('aikl,bjl,k->ijab', x, x[..., 0], v, optimize=True)
        return out


def _random(eng, seed=1):
    rng = np.random.default_rng(seed)
    t1 = [.1*rng.normal(size=(len(o), len(v))) for o, v in zip(eng.eo, eng.ev)]
    t2 = {}
    for s, u in SPIN:
        x = .1*rng.normal(size=(len(eng.eo[s]), len(eng.eo[u]), len(eng.ev[s]), len(eng.ev[u])))
        if s == u:
            x = x-x.transpose(1, 0, 2, 3)
            x = x-x.transpose(0, 1, 3, 2)
        t2[s, u] = x
    if eng.restricted:
        t1[1] = t1[0]
        t2[0, 1] = t2[0, 1]+t2[0, 1].transpose(1, 0, 3, 2)
        t2 = eng.pack2(t2)
    return t1, t2


def _engine(mf, frozen=0):
    xp, c, eps, nocc, restricted = cf._reference(mf, frozen)
    return cf._Engine(cf._integrals(mf, xp, c, nocc, restricted, None), eps, restricted, xp)


@pytest.mark.parametrize('name, frozen', [('beh', 0), ('ch2', 1), ('lih', 0)])
def test_residual_is_the_determinant_projection(name, frozen):
    """Random amplitudes: L, Q and every shift against <S,D|H ...|0>."""
    mf = reference(name)
    eng, det = _engine(mf, frozen), Determinants(mf, frozen)
    t1, t2 = _random(eng)
    s, d = det.t1(t1, det.ref), det.t2(t2, det.ref)
    linear = det.ham(det.ref+s+d)-det.e0*(det.ref+s+d)
    e = eng.energy(t2)
    assert abs(linear[0, 0]-e) < 1e-9
    n = sum(det.nelec)
    aqcc = 1-(n-3)*(n-2)/(n*(n-1))
    # pair energies in the spin-orbital basis for CEPA(1)
    g = {p: eng.exchange(*p).transpose(0, 2, 1, 3) for p in SPIN}
    p = {k: np.einsum('ijab,ijab->ij', g[k], t2[k])*(.5 if k[0] == k[1] else 1) for k in SPIN}
    pairs = np.block([[p[0, 0], p[0, 1]], [p[0, 1].T, p[1, 1]]])
    # NCEPA of closed shells: energies of i <= j, and the shifts of the
    # topological matrix [d_ik + d_il + d_jk + d_jl]/4 with their variants
    k = det.nelec[0]
    space = pairs[:k, :k]+pairs[k:, k:]+pairs[:k, k:]+pairs[k:, :k] if eng.restricted else None
    if eng.restricted:
        space[np.diag_indices(k)] /= 2
        topo = np.array([[sum(((i == m)+(i == n)+(j == m)+(j == n))/4*space[m, n]
                               for m in range(k) for n in range(m+1)) for j in range(k)]
                         for i in range(k)])
        assert abs(np.tril(space).sum()-e) < 1e-12
        closed = {'ncepa1': (space.diagonal()+space.sum(1), topo),
                  'ncepa2': (2*space.diagonal(), space), 'ncepa3': (2*space.sum(1), 2*topo-space)}
    pair = pairs.sum(1)
    pair = pair[:det.nelec[0]], pair[det.nelec[0]:]

    quad = det.ham(.5*det.t2(t2, d))-det.e0*.5*det.t2(t2, d)
    triple = det.t1(t1, d)
    triple = det.ham(triple)-det.e0*triple
    for method, (_, quadratic, kind) in cf.METHODS.items():
        if method in cf.FUNCTIONALS or not eng.restricted and method in ('ncepa/2', 'ncepa/3'):
            continue                            # in test_coupled_pair.py
        x1, x2 = (t1, t2) if method not in ('ccd', 'cid') else (None, t2)
        r1, r2 = eng.residual(x1, x2, (x1, x2) if quadratic else None)
        eng.shifted(kind, x1, x2, r1, r2)
        vec = linear if x1 else det.ham(det.ref+d)-det.e0*(det.ref+d)
        # disconnected products E t are removed from Q and T1 T2
        want1, want2 = det.singles(vec), det.doubles(vec)
        if quadratic:
            q1, q2 = det.singles(triple), det.doubles(quad)
            want1 = [a+b-e*t for a, b, t in zip(want1, q1, t1)]
            want2 = {k: want2[k]+q2[k]-e*t2[k] for k in SPIN}
        shift = {'ci': e, 'acpf': 2*e/n, 'aqcc': aqcc*e, 'nacpf': 2*e/n,
                 'acpf2': 2*e/n}.get(kind, 0.)
        single = {'nacpf': 4*e/n, 'acpf2': aqcc*e}.get(kind, shift)
        for k, r in r2.items():
            a, b = (eng.eo[i][:, None]-eng.ev[i] for i in k)
            dt = (a[:, None, :, None]+b[None, :, None])*t2[k]
            sh = shift
            if eng.restricted and 'ncepa' in str(kind):
                sh = closed[kind][1][:, :, None, None]
            elif 'cepa1' in str(kind):
                sh = .5*(pair[k[0]][:, None]+pair[k[1]])[:, :, None, None]
            assert abs(r+eng.v2[k]-dt-want2[k]+sh*t2[k]).max() < 1e-9, (method, k)
        for i, r in enumerate(r1 or ()):
            sh = single
            if eng.restricted and 'ncepa' in str(kind):
                sh = closed[kind][0][:, None]
            elif 'cepa1' in str(kind):
                sh = pair[i][:, None]*(2 if kind == 'ncepa1' else 1)
            dt = (eng.eo[i][:, None]-eng.ev[i])*t1[i]
            assert abs(r-dt-want1[i]+sh*t1[i]).max() < 1e-9, (method, i)


def _series(det, keep):
    """Rayleigh-Schroedinger E2..E4 with excitation ranks ``keep``."""
    mask = np.isin(det.rank, keep)

    def v(c):                                   # V - E1
        return det.ham(c)-det.e0*c-det.h0*c

    def resolvent(c):
        return np.where(mask, -c/np.where(det.h0 == 0, 1, det.h0), 0)

    c1 = resolvent(v(det.ref))
    e2 = v(c1)[0, 0]
    c2 = resolvent(v(c1))
    e3 = v(c2)[0, 0]
    c3 = resolvent(v(c2)-e2*c1)
    return e2, e3, v(c3)[0, 0]


@pytest.mark.parametrize('name, frozen', [('beh', 0), ('ch2', 0), ('ch2', 1), ('lih', 0)])
def test_mp4_is_the_fci_perturbation_series(name, frozen):
    mf = reference(name)
    det = Determinants(mf, frozen)
    r = cf.kernel(mf, 'MP4', frozen=frozen)
    e2, e3, e4 = _series(det, (1, 2, 3, 4))
    p = r.parts
    assert abs(p['e2']-e2) < 1e-11 and abs(p['e3']-e3) < 1e-9
    assert abs(p['e4_s']+p['e4_d']+p['e4_q']+p['e4_t']-e4) < 1e-9
    sdq = _series(det, (1, 2, 4))[2]
    assert abs(p['e4_t']) > 1e-6
    assert abs(cf.kernel(mf, 'mp4(sdq)', frozen=frozen).e_corr-(e2+e3+sdq)) < 1e-9
    assert abs(cf.kernel(mf, 'mp3', frozen=frozen).e_corr-(e2+e3)) < 1e-9


@pytest.mark.parametrize('frozen', [0, 1])
def test_pyscf_rhf(frozen):
    from pyscf.cc import ccd, qcisd
    mf = reference('water')
    fz = frozen or None
    q = qcisd.QCISD(mf, frozen=fz)
    q.conv_tol, q.conv_tol_normt = 1e-11, 1e-9
    q.kernel()
    r = cf.kernel(mf, 'QCISD(T)', frozen=frozen, conv_tol_normt=1e-9)
    assert r.converged and abs(r.parts['sd']-q.e_corr) < 1e-9
    assert abs(r.parts['t']-q.qcisd_t()) < 1e-9
    c = ccd.CCD(mf, frozen=fz)
    c.conv_tol, c.conv_tol_normt = 1e-11, 1e-9
    c.kernel()
    assert abs(cf.kernel(mf, 'ccd', frozen=frozen).e_corr-c.e_corr) < 1e-8
    x = ci.CISD(mf, frozen=fz).run(conv_tol=1e-12)
    assert abs(cf.kernel(mf, 'cisd', frozen=frozen).e_corr-x.e_corr) < 1e-8


def test_pyscf_ucisd():
    mf = reference('ch2')
    x = ci.UCISD(mf, frozen=1).run(conv_tol=1e-12)
    assert abs(cf.kernel(mf, 'cisd', frozen=1).e_corr-x.e_corr) < 1e-8


@pytest.mark.parametrize('method', [*cf.METHODS, 'mp4'])
def test_rhf_equals_uhf(method):
    mf = reference('water')
    if method in ('cpf/2', 'cpf/3'):
        with pytest.raises(NotImplementedError):
            cf.kernel(mf.to_uhf(), method)
        return
    if method[:-1] in ('ncepa/', 'ncpf/') and method[-1] != '1':
        # the pairs of spatial and of spin orbitals define different shifts
        a, b = (cf.kernel(x, method, frozen=1).e_corr for x in (mf, mf.to_uhf()))
        assert abs(a-b) > 1e-5
        return
    a, b = (cf.kernel(x, method, frozen=1, conv_tol_normt=1e-9) for x in (mf, mf.to_uhf()))
    assert a.converged and b.converged
    assert abs(a.e_corr-b.e_corr) < 1e-9
    for x, y in zip(a.t2, b.t2):
        assert abs(x-y).max() < 1e-6


def test_two_electrons_are_exact():
    """Every method whose shift is the full correlation energy, and QCISD,
    equal FCI for two electrons."""
    from pyscf import fci
    mf = reference('h2')
    exact = fci.FCI(mf).kernel()[0]
    for method in ('cisd', 'qcisd', 'qcisd(t)', 'cepa(1)', 'acpf', 'aqcc', 'acpf/2'):
        assert abs(cf.kernel(mf, method).e_tot-exact) < 1e-8, method
    # One spatial pair. Every NCEPA shift is (2 Ec, Ec), as for NACPF.
    e = cf.kernel(mf, 'nacpf').e_tot
    assert abs(e-exact) > 1e-6
    for method in ('ncepa/1', 'ncepa/2', 'ncepa/3'):
        assert abs(cf.kernel(mf, method).e_tot-e) < 1e-10
    assert abs(cf.kernel(mf, 'mp4').parts['e4_t']) < 1e-14
    assert abs(cf.kernel(mf, 'cepa(0)').e_tot-exact) > 1e-5


def test_size_consistency():
    """Two distant H2: additive for the linked methods only."""
    one = reference('h2')
    two = _scf('H 0 0 0; H 0 0 .9; H 0 200 0; H 0 200 .9', 'cc-pvdz', 'RHF')
    for method in ('mp4', 'ccd', 'qcisd(t)', 'cepa(0)', 'acpf'):
        d = cf.kernel(two, method).e_corr-2*cf.kernel(one, method).e_corr
        assert abs(d) < 2e-8, method
    for method in ('cisd', 'aqcc'):
        d = cf.kernel(two, method).e_corr-2*cf.kernel(one, method).e_corr
        assert d > 1e-5, method
    # pair energies are additive for orbitals of one molecule
    for method in cf.PAIRS:
        d = cf.kernel(two, method, localize=True).e_corr-2*cf.kernel(one, method).e_corr
        assert abs(d) < 2e-8, method


@pytest.mark.parametrize('name', ['water', 'ch2'])
def test_occupied_rotations(name):
    mf = reference(name)
    for method in cf.METHODS:
        if method == 'qcisd(t)' or name == 'ch2' and method in ('cpf/2', 'cpf/3'):
            continue
        a, b = (cf.kernel(mf, method, frozen=1, localize=k, conv_tol_normt=1e-8).e_corr
                for k in (False, True))
        assert (abs(a-b) > 1e-6) if method in cf.PAIRS else (abs(a-b) < 2e-9), method
    with pytest.raises(ValueError):
        cf.kernel(mf, 'mp4', localize=True)


def test_open_shell_edges():
    """No beta electrons, and a UHF rotated between its spins."""
    mf = _scf('H 0 0 0; H 0 0 1.', 'cc-pvdz', spin=2)
    from pyscf import fci
    exact = fci.FCI(mf).kernel()[0]
    for method in ('cisd', 'qcisd(t)', 'cepa(1)'):
        assert abs(cf.kernel(mf, method).e_tot-exact) < 1e-8
    up = reference('beh')
    down = up.copy()
    down.mo_coeff, down.mo_occ = up.mo_coeff[::-1], up.mo_occ[::-1]
    down.mo_energy = up.mo_energy[::-1]
    for method in ('mp4', 'qcisd(t)', 'cepa(1)', 'aqcc'):
        assert abs(cf.kernel(up, method).e_corr-cf.kernel(down, method).e_corr) < 1e-9


def test_density_fitting():
    """Fitted MP2 and QCISD(T) against PySCF's fitted integrals, and
    convergence to the exact ones."""
    from pyscf import df
    from pyscf.mp import dfmp2
    mf = reference('water')
    r = cf.kernel(mf, 'mp2', auxbasis='cc-pvdz-ri', frozen=1)
    m = dfmp2.DFMP2(mf, frozen=1)
    m.with_df = df.DF(mf.mol, 'cc-pvdz-ri')
    assert abs(r.e_corr-m.kernel()[0]) < 1e-9
    d = []
    for aux in ('cc-pvdz-ri', 'cc-pv5z-ri'):
        d.append([abs(cf.kernel(x, k, auxbasis=aux).e_corr-cf.kernel(x, k).e_corr)
                  for x, k in ((mf, 'qcisd(t)'), (reference('ch2'), 'qcisd(t)'))])
    assert np.max(d[1]) < 2e-5 and np.all(np.array(d[1]) < d[0])


def test_unsupported_input():
    mf = reference('water')
    for bad in ('ccsd', 'mp5'):
        with pytest.raises(ValueError):
            cf.kernel(mf, bad)
    for frozen in (-1, 5, True, [0]):
        with pytest.raises(ValueError):
            cf.kernel(mf, 'mp3', frozen=frozen)
    with pytest.raises(NotImplementedError):
        cf.kernel(mf.mol.RKS(), 'mp3')
    with pytest.raises(NotImplementedError):
        cf.kernel(reference('ch2').mol.ROHF().run(), 'mp3')
    with pytest.raises(ValueError):
        cf.kernel(scf.RHF(mf.mol), 'mp3')
    with pytest.raises(MemoryError):
        cf.kernel(mf, 'mp3', max_memory=1)
    rot = mf.copy()
    c = mf.mo_coeff.copy()
    c[:, 3:5] = c[:, 3:5] @ [[.8, -.6], [.6, .8]]
    rot.mo_coeff = c
    with pytest.raises(ValueError):
        cf.kernel(rot, 'mp3')
    assert not cf.kernel(mf, 'ccd', max_cycle=2).converged


def test_gpu_matches_the_host():
    cupy = pytest.importorskip('cupy')
    try:
        cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    for name in ('water', 'ch2'):
        mf = reference(name)
        gpu = mf.to_gpu().run(conv_tol=1e-12, conv_tol_grad=1e-7)
        methods = ('mp4', 'qcisd(t)', 'ncepa/1', 'acpf/2', 'nacpf')
        for method in methods + (('ncepa/2', 'ncepa/3') if name == 'water' else ()):
            for aux in (None, 'cc-pvdz-ri'):
                a, b = (cf.kernel(x, method, auxbasis=aux, frozen=1, conv_tol_normt=1e-8)
                        for x in (mf, gpu))
                assert a.converged and b.converged
                assert abs(a.e_tot-b.e_tot) < 1e-8, (name, method, aux)
        a, b = (cf.kernel(x, 'cepa(1)', frozen=1, localize=True).e_corr for x in (mf, gpu))
        assert abs(a-b) < 1e-8
