"""Unrelaxed NEVPT2 density (electrolites.nevpt2_density) against explicit
first-order functions in the full determinant space (mrpt2_ref)."""
import numpy as np
import pytest
from pyscf import fci, gto, mcscf, mp, scf
from scipy.linalg import expm

from electrolites import mrpt2_ref as R
from electrolites import nevpt2_density as N

CASES = {
    'lih': ('Li 0 0 0; H 0 0 1.8', 'sto-3g', 0, 2, 2),
    'h4': ('H 0 0 0; H 0 0 1.1; H 0 1.3 .2; H .3 .2 2.4', '6-31g', 0, 3, 2),
    'triplet': ('H 0 0 0; H 0 0 1.1; H 0 1.3 .2; H .3 .2 2.4', '6-31g', 2, 3, 2),
    'doublet': ('H 0 0 0; H 0 0 1.1; H 0 1.3 .2', '6-31g', 1, 3, 3),
    'be_h2': ('Be 0 0 0; H 0 0 1.4; H .4 0 -1.6', 'sto-3g', 0, 2, 2),
    'lih_triplet': ('Li 0 0 0; H 0 0 1.8', '6-31g', 2, 3, 2)}


def reference(name, rotate=None):
    atom, basis, spin, ncas, nelecas = CASES[name]
    mol = gto.M(atom=atom, basis=basis, spin=spin, verbose=0)
    mf = scf.ROHF(mol).run(conv_tol=1e-12)
    mc = mcscf.CASSCF(mf, ncas, nelecas).run(conv_tol=1e-11)
    mo, ci = mc.mo_coeff, np.asarray(mc.ci)
    if rotate is not None:
        k = np.random.default_rng(rotate).normal(size=(ncas, ncas))
        u = expm(k - k.T)
        mo = mo.copy()
        act = slice(mc.ncore, mc.ncore + ncas)
        mo[:, act] = mo[:, act] @ u
        ci = fci.addons.transform_ci_for_orbital_rotation(ci, ncas, mc.nelecas, u)
    return mol, R.Reference(mol, mo, ci, mc.ncore, ncas, mc.nelecas), mo


def solve(ref, sc=False, thresh=1e-10):
    """Amplitudes and the explicit |1> of FIC- or SC-NEVPT2."""
    s, b, v = ref.build(h0='dyall')
    vec = ref.vectors()
    ops = R.class_operators(ref.ncore, ref.ncas, ref.nvir)
    dims = dict(zip('ijtuvab', [ref.ncore]*2 + [ref.ncas]*3 + [ref.nvir]*2))
    off = dict(zip('ijtuvab', [0]*2 + [ref.ncore]*3 + [ref.ncore + ref.ncas]*2))
    amp = {k: np.zeros([dims[x] for x in ax]) for k, (_, _, ax) in N.CLASSES.items()}
    psi, e2 = np.zeros(ref.c0.size), 0.
    for k in R.CLASSES:
        if not len(v[k]):
            continue
        if sc:
            # one function per set of external orbitals, along P H |0>
            sets = {}
            for n, op in enumerate(ops[k]):
                ext = tuple(sorted(x for pq in op for x in pq if not
                                   ref.ncore <= x < ref.ncore + ref.ncas))
                sets.setdefault(ext, []).append(n)
            c = np.zeros(len(v[k]))
            for idx in sets.values():
                x = R.orthonormal_basis(s[k][np.ix_(idx, idx)], thresh)
                y = x @ (x.T @ v[k][idx])
                nrm, den = y @ v[k][idx], y @ b[k, k][np.ix_(idx, idx)] @ y
                if nrm > 1e-20:
                    c[idx] = -nrm / den * y
        else:
            x = R.orthonormal_basis(s[k], thresh)
            c = -x @ np.linalg.solve(x.T @ b[k, k] @ x, x.T @ v[k])
        e2 += c @ v[k]
        psi += vec[k].T @ c
        for n, op in enumerate(ops[k]):
            name = k
            if k == 'D':
                name = 'D1' if op[0][0] >= ref.ncore + ref.ncas else 'D2'
            e1, e2_, ax = N.CLASSES[name]
            at = dict(zip(e1 + e2_, op[0] + op[1]))
            amp[name][tuple(at[x] - off[x] for x in ax)] += c[n]
    return amp, psi, e2


def explicit(ref, psi, order='full', normalization='exact'):
    n, ne = ref.norb, ref.nelec
    c0, c1 = ref.c0, psi.reshape(ref.c0.shape)

    def d(x, y):
        a = np.array(fci.direct_spin1.trans_rdm1s(np.ascontiguousarray(x),
                                                  np.ascontiguousarray(y), n, ne))
        return .5*(a + a.transpose(0, 2, 1))
    nn = np.vdot(c1, c1)
    if order == 'first':
        return d(c0, c0) + 2*d(c0, c1)
    if normalization == 'exact':
        return d(c0 + c1, c0 + c1)/(1 + nn)
    return d(c0 + c1, c0 + c1) - nn*d(c0, c0)


@pytest.mark.parametrize('sc', [False, True])
@pytest.mark.parametrize('name', CASES)
def test_against_the_explicit_wavefunction(name, sc):
    mol, ref, _ = reference(name)
    amp, psi, _ = solve(ref, sc)
    args = (ref.ci, ref.ncas, ref.nelecas, amp, ref.ncore, ref.nvir)
    for order, normalization in (('full', 'exact'), ('full', 'expanded'),
                                 ('first', 'exact')):
        dm, nn = N.unrelaxed_rdm1s(*args, order, normalization)
        assert abs(nn - psi @ psi) < 1e-11
        assert abs(dm - explicit(ref, psi, order, normalization)).max() < 1e-11
        assert abs(np.einsum('spp->s', dm) - np.array(mol.nelec)).max() < 1e-11
    assert psi @ psi > 1e-4


def published_perturbers(ref):
    """V_l |0> of the strongly contracted method, Eqs. 3-10 of Angeli,
    Cimiraglia and Malrieu, J. Chem. Phys. 117, 9138 (2002): core i, j,
    active a, b, c, virtual r, s, <rs|ij> = (ri|sj)."""
    sp, g = ref.full_space(), ref.eri
    nc, na = ref.ncore, ref.ncas
    core, act, vir = range(nc), range(nc, nc + na), range(nc + na, ref.norb)
    heff = ref.h1 + sum(2*g[:, :, i, i] - g[:, i, i, :] for i in core)
    hprime = heff - sum(g[:, b, b, :] for b in act)

    def e(p, q, r=None, t=None):           # E_pq (E_rt) |0>
        x = ref.c0 if r is None else sp.apply(r, t, ref.c0)
        return sp.apply(p, q, x).ravel()

    def gam(x, y):
        return .5 if x == y else 1.
    out = {k: [] for k in R.CLASSES}
    for i in core:
        out['A'].append(sum(g[b, i, a, c]*e(b, i, a, c) for a in act for b in act for c in act)
                        + sum(heff[a, i]*e(a, i) for a in act))
        for r in vir:
            out['D'].append(heff[r, i]*e(r, i) + sum(
                g[r, i, a, b]*e(r, i, a, b) + g[r, b, a, i]*e(a, i, r, b)
                for a in act for b in act))
        for j in core[i:]:
            out['B'].append(gam(i, j)*sum(
                g[b, i, a, j]*e(b, i, a, j) for a in act for b in act))
            for r in vir:
                out['E'].append(gam(i, j)*sum(
                    g[r, j, a, i]*e(r, j, a, i) + g[r, i, a, j]*e(r, i, a, j)
                    for a in act))
                for s in range(r, ref.norb):
                    out['H'].append(gam(i, j)*gam(r, s)*(
                        g[r, i, s, j]*e(r, i, s, j) + g[r, j, s, i]*e(s, i, r, j)))
    for r in vir:
        out['C'].append(sum(g[r, b, a, c]*e(r, b, a, c) for a in act for b in act for c in act)
                        + sum(hprime[r, a]*e(r, a) for a in act))
        for s in range(r, ref.norb):
            out['F'].append(gam(r, s)*sum(
                g[r, b, s, a]*e(r, b, s, a) for a in act for b in act))
            for i in core:
                out['G'].append(gam(r, s)*sum(
                    g[r, i, s, a]*e(r, i, s, a) + g[s, i, r, a]*e(s, i, r, a)
                    for a in act))
    return out


@pytest.mark.parametrize('name', ['be_h2', 'h4', 'doublet'])
def test_against_the_published_perturbers(name):
    """Energy and |1> of SC-NEVPT2 from Eqs. 20 and 21 of the article, and
    its inequality E(FIC) <= E(SC) for every class (Eq. 45)."""
    _, ref, _ = reference(name)
    fic = R.solve(*ref.build(h0='dyall'), coupled=False)[1]
    e2, psi = 0., 0.
    for k, vecs in published_perturbers(ref).items():
        ek = 0.
        for x in vecs:
            n = x @ x
            if n > 1e-20:
                c = -n/(x @ ref.h0_dyall(x)[0])
                ek += c*n
                psi = psi + c*x
        assert fic[k] < ek + 1e-12
        e2 += ek
    # the published functions need no metric: keep nearly all of its range
    _, want, e_sc = solve(ref, sc=True, thresh=1e-13)
    assert abs(e2 - e_sc) < 1e-11
    assert abs(psi - want).max() < 1e-10
    assert sum(fic.values()) < e2


def test_random_amplitudes_in_every_block():
    # all classes at once and no symmetry of the amplitudes
    rng = np.random.default_rng(0)
    nc, na, nv, nelec = 2, 3, 2, (2, 1)
    ci = rng.normal(size=(3, 3))
    ci /= np.linalg.norm(ci)
    dims = dict(zip('ijtuvab', (nc, nc, na, na, na, nv, nv)))
    off = dict(zip('ijtuvab', (0, 0, nc, nc, nc, nc + na, nc + na)))
    amp = {k: rng.normal(size=[dims[x] for x in v[2]]) for k, v in N.CLASSES.items()}
    c0, ne = R.embed_ci(ci, nc, na, nelec, nc + na + nv)
    sp = R.FullSpace(nc + na + nv, ne)
    c1 = np.zeros_like(c0)
    for k, (e1, e2, ax) in N.CLASSES.items():
        for idx in np.ndindex(amp[k].shape):
            at = {x: i + off[x] for x, i in zip(ax, idx)}
            c1 += amp[k][idx]*sp.apply(at[e1[0]], at[e1[1]], sp.apply(
                at[e2[0]], at[e2[1]], c0))
    psi = N.first_order(ci, na, nelec, amp)
    ref = np.array(fci.direct_spin1.make_rdm1s(c1, nc + na + nv, ne))
    dm = N.rdm1s(psi, nc, na, nv)
    assert abs(N.norm(psi)/np.vdot(c1, c1) - 1) < 1e-12
    assert abs(dm - ref).max() < 1e-10*abs(ref).max()
    for a, b in ((0, 2), (2, 5), (0, 5)):       # every off-diagonal block is tested
        assert abs(ref[0, a:a + 2, b:b + 2]).max() > .1


def test_interchanged_holes_change_the_density():
    # ORCA 7.0.0 interchanges i and j of V1_ija in the density: the norm and
    # the diagonal blocks cannot show this, the explicit function does
    name = 'be_h2'
    _, ref, _ = reference(name)
    amp, psi, _ = solve(ref)
    args = ref.ncore, ref.nvir
    want = explicit(ref, psi)
    good, nn = N.unrelaxed_rdm1s(ref.ci, ref.ncas, ref.nelecas, amp, *args)
    amp['E'] = amp['E'].swapaxes(1, 3)
    bad, n2 = N.unrelaxed_rdm1s(ref.ci, ref.ncas, ref.nelecas, amp, *args)
    assert abs(good - want).max() < 1e-11
    assert abs(nn - n2) < 1e-12
    b = np.repeat([0, 1, 2], [ref.ncore, ref.ncas, ref.nvir])
    same = b[:, None] == b
    assert abs((bad - want)[:, same]).max() < 1e-11
    assert abs((bad - want)[:, ~same]).max() > 1e-6


def test_mp2_limit():
    # the active space is an isolated helium atom without virtual orbitals
    basis = {'H': '6-31g', 'He': 'sto-3g'}
    mol = gto.M(atom='H 0 0 0; H 0 0 .8; He 0 0 200', basis=basis, verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-13)
    he = [abs(mf.mo_coeff[-1, i]) > .9 for i in range(mol.nao)]
    order = [i for i in range(2) if not he[i]] + [he.index(True)] + \
        [i for i in range(2, mol.nao)]
    mo = mf.mo_coeff[:, order]
    ref = R.Reference(mol, mo, np.ones((1, 1)), 1, 1, (1, 1))
    amp, psi, e2 = solve(ref)
    pt = mp.MP2(mf).run()
    assert abs(e2 - pt.e_corr) < 1e-10
    dm = N.unrelaxed_rdm1s(ref.ci, 1, (1, 1), amp, 1, ref.nvir,
                           normalization='expanded')[0].sum(axis=0)
    want = pt.make_rdm1()[np.ix_(order, order)]
    assert abs(dm - want).max() < 1e-9
    assert abs(want[0, 0] - 2) > 1e-3


@pytest.mark.parametrize('name', ['h4', 'triplet'])
def test_active_rotation_and_dipole(name):
    out = []
    for seed in (None, 1, 2):
        mol, ref, mo = reference(name, seed)
        amp, psi, _ = solve(ref)
        dm, nn = N.unrelaxed_rdm1s(ref.ci, ref.ncas, ref.nelecas, amp,
                                   ref.ncore, ref.nvir)
        d = N.Density(mol, mo, dm, nn, 0.)
        out.append((d.dm1_ao, d.occupations, d.dipole()))
        s = mol.intor('int1e_ovlp')
        x = d.natural_orbitals
        assert abs(x.T @ s @ d.dm1_ao @ s @ x - np.diag(d.occupations)).max() < 1e-10
        assert abs(scf.hf.dip_moment(mol, d.dm1_ao, unit='AU', verbose=0)
                   - d.dipole()).max() < 1e-10
        assert abs(d.dipole((1., 2., 3.)) - d.dipole()).max() < 1e-9   # neutral
    for a, b, c in out[1:]:
        assert abs(a - out[0][0]).max() < 1e-8
        assert abs(b - out[0][1]).max() < 1e-8
        assert abs(c - out[0][2]).max() < 1e-8


def test_unsupported_input():
    with pytest.raises(ValueError, match='order'):
        N.unrelaxed_rdm1s(np.ones((1, 1)), 1, (1, 1), {}, 1, 1, order='second')
    with pytest.raises(ValueError, match='normalization'):
        N.unrelaxed_rdm1s(np.ones((1, 1)), 1, (1, 1), {}, 1, 1, normalization='none')


@pytest.mark.parametrize('name', ['h4', 'triplet', 'doublet'])
def test_gpu_driver(name):
    cp = pytest.importorskip('cupy')
    try:
        cp.zeros(1)
    except Exception:
        pytest.skip('no GPU')
    from electrolites import fic_nevpt2_gpu
    mol, ref, mo = reference(name)
    mc = mcscf.CASCI(scf.RHF(mol), ref.ncas, ref.nelecas)
    mc.mo_coeff, mc.ci, mc.e_tot = mo, ref.ci, 0.
    pt = fic_nevpt2_gpu.FICNEVPT2(mc)
    for kind in ('fic', 'sc'):
        amp, psi, e2 = solve(ref, kind == 'sc')
        d = N.density(pt, kind)
        assert abs((pt.e_corr if kind == 'fic' else pt.e_corr_sc) - e2) < 1e-8
        want = explicit(ref, psi)
        want = np.array([mo @ x @ mo.T for x in want])
        assert abs(d.norm - psi @ psi) < 1e-7
        assert abs(d.dm1s_ao - want).max() < 1e-7
    if ref.ncore == 0:          # no i, j, a, b class
        return
    pt.h_class = 'blocks'
    pt.kernel()
    with pytest.raises(ValueError, match='h_class'):
        N.density(pt)
