"""Independent Pauli, spin ladder, particle-hole and orbital SOC checks."""
from itertools import combinations

import numpy as np
import pytest
from pyscf import gto, scf
from scipy import sparse
from scipy.spatial.transform import Rotation

from electrolites import ailft, ailft_shells as sh, ailft_three as three
from electrolites import ailft_three_soc as soc

ZERO = np.zeros((9, 9))
ZETA = {'2p': .7, '3d': .19}


def close(a, b, tol=2.e-11):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0.)


def _pauli(z):
    sigma = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    return .5j*sum(np.kron(s, a) for s, a in zip(sigma, z))


def _strings(nelec, no_d):
    # PySCF creation order: descending alpha orbital, then descending beta.
    orbitals = [p for p in [*range(8, -1, -1), *range(17, 8, -1)]
                if not no_d or p % 9 < 4]
    return list(combinations(orbitals, nelec))


def _ladder_ci(block, nelec, z, no_d):
    """Independently annihilate on every determinant and form all M by S_-."""
    dets = _strings(nelec, no_d)
    removed = {d: i for i, d in enumerate(_strings(nelec-1, no_d))}
    rows, cols, weights = [], [], []
    for j, d in enumerate(dets):
        for k, p in enumerate(d):
            rows.append(p*len(removed) + removed[d[:k] + d[k+1:]])
            cols.append(j)
            weights.append((-1)**k)
    a = sparse.csc_matrix((weights, (rows, cols)), shape=(18*len(removed), len(dets)))

    def lift(op):
        return a.T @ sparse.kron(op, sparse.eye(len(removed))) @ a

    lower = lift(np.kron([[0, 0], [1, 0]], np.eye(9)))
    order = {sum(1 << k for k in d): i for i, d in enumerate(dets)}
    basis = {}
    for s, (alpha, beta, c) in block.highest_weights.items():
        u = np.zeros((len(dets), c.shape[0]))
        u[[order[int(k)] for k in (alpha | (beta << 9))]] = c.T.toarray()
        for m in np.arange(s, -s-.5, -1):
            for i, row in enumerate(u.T):
                basis[s, i, m] = row
            if m > -s:
                u = (lower @ u)/np.sqrt((s+m)*(s-m+1))
    t = np.stack([basis[k] for k in block.states], axis=1)
    close(t.T @ t, np.eye(t.shape[1]))
    return t.T @ (lift(_pauli(z)) @ t)


@pytest.mark.parametrize('n,no_d', [(1, False), (2, False), (3, True), (16, False), (17, False)])
def test_csf_phases_and_all_m(n, no_d):
    a = np.random.default_rng(21).normal(size=(3, 9, 9))
    z = a - a.transpose(0, 2, 1)
    fit = soc.fit(z, n, limits={'3d': (0, 0)} if no_d else None)
    b, = fit.blocks
    close(soc.spinor(z), _pauli(z))
    close(b.reference, b.reference.conj().T)
    close(b.reference, _ladder_ci(b, n, z, no_d))
    close(b.fitted, _ladder_ci(b, n, soc.model_integrals(fit.representative), no_d))
    assert fit.rank == 2-no_d and fit.residual > .1
    close(fit.matrix_rms, np.linalg.norm(b.fitted-b.reference)/len(b.states))
    for name, ell, cut in [('2p', 1, slice(1, 4)), ('3d', 2, slice(4, 9))]:
        if name not in fit.undetermined:
            close(fit.zeta[name], ailft.fit_zeta(z[:, cut, cut], ell)[0])


def _pair(h, g, z, n, holes):
    """Two particles or holes, all spinors, uncoupled Slater determinants."""
    f = np.kron(np.eye(2), h) + _pauli(z)
    e0 = 0.
    if n == 16:
        jk = 2*np.einsum('pqkk->pq', g) - np.einsum('pkkq->pq', g)
        e0 = 2*np.trace(h) + np.trace(jk)
        f = -f.T - np.kron(np.eye(2), jk)
    a, b = np.triu_indices(18, 1)
    if holes is not None:
        keep = (a % 9 < 4).astype(int) + (b % 9 < 4) <= holes
        a, b = a[keep], b[keep]
    i, j, k, m = a[:, None], b[:, None], a[None, :], b[None, :]
    op = f[i, k]*(j == m) - f[i, m]*(j == k) - f[j, k]*(i == m) + f[j, m]*(i == k)

    def repulsion(p, q, r, s):
        return g[p % 9, r % 9, q % 9, s % 9]*(p//9 == r//9)*(q//9 == s//9)

    return e0 + np.linalg.eigvalsh(op + repulsion(i, j, k, m) - repulsion(i, j, m, k))


@pytest.mark.parametrize('n,holes', [(2, None), (16, None), (16, 1), (16, 0)])
def test_pair_energies(n, holes):
    rng = np.random.default_rng(742)
    h = rng.normal(size=(9, 9))*.2
    h += h.T
    c = rng.normal(size=(12, 9, 9))*.03
    c += c.transpose(0, 2, 1)
    g = np.einsum('ipq,irs->pqrs', c, c)
    a = rng.normal(size=(3, 9, 9))*.05
    z = a - a.transpose(0, 2, 1)
    model = {'F2pd': .15, 'F4dd': .43, 'G1sp': .21, 'R1sppd': .051, 'R2sdpp': -.081}
    x = soc.fit(z, n, core_holes=holes, spin_free=(h, g),
                fitted_spin_free=three.model_integrals(h, model))
    b, = x.blocks
    close(b.energies, _pair(h, g, z, n, holes))
    close(b.fitted_energies, soc.spectrum(h, model, x.representative, n, core_holes=holes))
    zz = soc.model_integrals(ZETA)
    close(soc.spectrum(h, model, ZETA, n, core_holes=holes),
          _pair(*three.model_integrals(h, model), zz, n, holes))


def test_electron_hole_j_levels_and_kramers():
    v = np.diag([0.] + [15.]*3 + [30.]*5)
    zeta = {'2p': 1., '3d': .25}
    # Electron j=l-1/2, l+1/2 and the reversed hole series.
    e = np.repeat([0., 14., 15.5, 29.625, 30.25], [2, 2, 4, 4, 6])
    close(soc.spectrum(v, {}, zeta, 1), e)
    close(soc.spectrum(v, {}, zeta, 17), e.sum()-e[::-1])
    rng = np.random.default_rng(14)
    h = rng.normal(size=v.shape)
    a = rng.normal(size=(3, 9, 9))
    z = a - a.transpose(0, 2, 1)
    h = h+h.T
    e = soc.fit(z, 17, spin_free=(h, np.zeros((9,)*4))).blocks[0].energies
    close(e[::2], e[1::2])
    close(e, 2*np.trace(h)-np.linalg.eigvalsh(np.kron(np.eye(2), h)+_pauli(z))[::-1])


def test_restricted_rank_and_fixes():
    z = soc.model_integrals(ZETA)
    singlet = soc.fit(z, 16, spins=(0,))
    assert singlet.rank == 0 and singlet.undetermined == ('2p', '3d')
    close(singlet.blocks[0].reference, np.zeros((45, 45)))
    full_p = soc.fit(z, 16, core_holes=0)
    assert full_p.rank == 1 and full_p.undetermined == ('2p',)
    assert np.isnan(full_p.zeta['2p'])
    close(full_p.nullspace.T @ full_p.nullspace, np.diag([1., 0.]))
    close(full_p.zeta['3d'], ZETA['3d'])
    fixed = soc.fit(z, 16, core_holes=0, fixed={'2p': .51})
    assert fixed.rank == fixed.nparameter == 1 and not fixed.undetermined
    assert fixed.zeta['2p'] == .51
    full_d = soc.fit(z, 17, limits={'3d': (10, 10)})
    assert full_d.undetermined == ('3d',)
    close(full_d.zeta['2p'], ZETA['2p'])
    wrong = soc.fit(z, 16, fixed={'3d': .12, '2p': 1.2})
    assert wrong.nparameter == wrong.rank == 0 and wrong.matrix_rms > .01


def test_disjoint_matrix_fit():
    limits = [{'1s': (0, 1)}, {'1s': (2, 2)}]
    opts = dict(nelec=16, limits=limits, spins=(0, 1))
    units = [soc.fit(soc.model_integrals({k: 1.}), **opts).blocks for k in ZETA]
    rng = np.random.default_rng(17)
    a, b = [], []
    for p, d in zip(*units):
        r = rng.normal(size=p.reference.shape) + 1j*rng.normal(size=p.reference.shape)
        a.append(np.stack([p.reference.ravel(), d.reference.ravel()], axis=1))
        b.append(.5*p.reference + .31*d.reference + .01*(r+r.conj().T))
    fit = soc.fit_matrices(b, **opts)
    design = np.vstack(a)
    rhs = np.concatenate([x.ravel() for x in b])
    values = np.linalg.lstsq(np.vstack([design.real, design.imag]),
                             np.r_[rhs.real, rhs.imag], rcond=None)[0]
    assert [len(x.states) for x in fit.blocks] == [33, 120]
    close(list(fit.zeta.values()), values)
    close(fit.residual, np.linalg.norm(design @ values-rhs)/np.linalg.norm(rhs))
    close(fit.matrix_rms, np.linalg.norm(design @ values-rhs)/np.sqrt(len(rhs)))
    # A p <-> s term connects the two blocks and couples s0 to s1
    # within the first. Only three disjoint blocks remove it entirely.
    z = np.zeros((3, 9, 9))
    z[0, 0, 1], z[0, 1, 0] = .3, -.3
    # Four spinor elements of modulus .15, each with 16 spectators.
    close(soc.fit(z, 16).matrix_rms, np.sqrt(4*16)*.15/153)
    split = soc.fit(z, **opts)
    assert np.linalg.norm(split.blocks[0].reference) > .1
    close(split.blocks[1].reference, 0.)
    close(soc.fit(z, 16, limits=[{'1s': (i, i)} for i in range(3)]).matrix_rms, 0.)


def _nickel(rotate=False):
    mol = gto.M(atom='Ni 0 0 0; F 1.85 .1 .2; F -.6 1.7 .1', spin=2,
                basis={'Ni': 'def2-svp', 'F': '6-31g'}, verbose=0)
    if rotate:
        rot = Rotation.from_rotvec([.4, -.7, .9]).as_matrix()
        mol.set_geom_(mol.atom_coords() @ rot.T, unit='Bohr')
    mf = scf.ROHF(mol).newton().run(conv_tol=1.e-12)
    assert mf.converged
    one = ailft.ailft(mf, 8, conv_tol=1.e-11, soc='exact')
    mo, cols, n = sh.add_shell(mf, one, '2p')
    assert n == 14
    return mf, one, mo, cols | {'1s': [0]}


@pytest.fixture(scope='module')
def nickel():
    return _nickel()


def test_single_and_double_shell_limits(nickel):
    mf, one, mo, cols = nickel
    occ = {'1s': 2., '2p': 6., '3d': 8.}
    d = three.three_shell(mf, mo, cols, 16, soc='exact', core_holes=0)
    assert d.occupations == occ and d.soc.undetermined == ('2p',)
    assert d.zeta['2p'] > .1 and np.isnan(d.soc.zeta['2p'])
    close(d.somf[:, 4:, 4:], one.somf, 1.e-10)
    close(d.zeta['3d'], one.zeta)
    close(d.soc.zeta['3d'], one.zeta)
    pd = three.three_shell(mf, mo, cols, 16, soc='exact', limits={'1s': (2, 2)},
                           occupations=occ)
    two = sh.two_shell(mf, mo, {k: v for k, v in cols.items() if k != '1s'}, 14,
                       soc='exact', occupations={'2p': 6., '3d': 8.})
    close(pd.somf[:, 1:, 1:], two.somf)
    assert len(pd.soc.blocks[0].states) == 120
    for name, value in two.zeta.items():
        close(pd.zeta[name], value)
        close(pd.soc.zeta[name], value)
        close(pd.zeta_rms[name], two.zeta_rms[name])


def test_rotations_and_phase(nickel):
    mf, _, mo, cols = nickel
    opts = dict(soc='exact', core_holes=1)
    a = three.three_shell(mf, mo, cols, 16, **opts)
    assert a.soc.rank == 2 and len(a.soc.blocks[0].states) == 125
    assert a.soc.matrix_rms > 1.e-7
    # Independent determinant-count average. The d8, p-hole and s-hole
    # configurations contain 10/15, 15/15 and 5/5 triplet/singlet CSFs.
    configurations = np.array([[2, 6, 8], [2, 5, 9], [1, 6, 9]])
    weights = .5*(np.array([10, 15, 5])/30 + np.array([15, 15, 5])/35)
    close(list(a.occupations.values()), weights @ configurations)
    # Reflect each input shell and independently scramble its real orbitals.
    rnd = np.random.default_rng(10)
    changed = mo.copy()
    for c in cols.values():
        q, _ = np.linalg.qr(rnd.normal(size=(len(c), len(c))))
        changed[:, c] = -mo[:, c] @ q
    b = three.three_shell(mf, changed, cols, 16, **opts)
    close(b.active, a.active, 5.e-10)
    close(b.somf, a.somf)
    close(b.soc.blocks[0].reference, a.soc.blocks[0].reference)
    close(b.soc.blocks[0].fitted, a.soc.blocks[0].fitted)
    mf2, _, mo2, cols2 = _nickel(rotate=True)
    c = three.three_shell(mf2, mo2, cols2, 16, **opts)
    for name in ('2p', '3d'):
        close(c.zeta[name], a.zeta[name], 5.e-8)
    close(c.soc.matrix_rms, a.soc.matrix_rms, 5.e-9)
    for attr in ('energies', 'fitted_energies'):
        e, f = (getattr(r.soc.blocks[0], attr) for r in (a, c))
        close(e-e[0], f-f[0], 2.e-6)


def test_options(nickel):
    mf, _, mo, cols = nickel
    x = three.three_shell(mf, mo, cols, 16, core_holes=0, energies=False)
    assert x.soc is x.somf is x.occupations is x.zeta is x.zeta_rms is None
    y = three.three_shell(mf, mo, cols, 16, soc='1e', soc_fixed={'2p': .1},
                          core_holes=0, energies=False)
    assert y.soc.zeta['2p'] == .1 and y.soc.blocks[0].energies is None
    close(y.h1, x.h1)
    close(y.h2, x.h2)
    with pytest.raises(ValueError, match='require soc'):
        three.three_shell(mf, mo, cols, 16, occupations={})
    with pytest.raises(ValueError, match='sum to nelec'):
        three.three_shell(mf, mo, cols, 16, soc='1e', core_holes=0,
                          occupations={'1s': 2., '2p': 5., '3d': 8.})


def test_input_validation_and_memory():
    z = soc.model_integrals(ZETA)
    with pytest.raises(MemoryError, match='all-M'):
        soc.fit(z, 9)
    with pytest.raises(ValueError, match='max_memory'):
        soc.fit(z, 2, max_memory=np.nan)
    with pytest.raises(ValueError, match='dense_limit'):
        soc.fit(z, 2, dense_limit=11)
    with pytest.raises(ValueError, match='SOC constants'):
        soc.model_integrals({'1s': 1.})
    with pytest.raises(ValueError, match='finite'):
        soc.fit(z, 16, fixed={'2p': np.nan})
    with pytest.raises(ValueError, match='antisymmetric'):
        soc.fit(z + np.eye(9), 2)
    with pytest.raises(ValueError, match='one SOC matrix'):
        soc.fit_matrices([], 1)
    with pytest.raises(ValueError, match='Hermitian'):
        soc.fit_matrices([1j*np.eye(18)], 1)
    with pytest.raises(ValueError, match='spin_free'):
        soc.fit(z, 1, fitted_spin_free=(ZERO, np.zeros((9,)*4)))


@pytest.fixture(scope='module')
def cupy():
    cp = pytest.importorskip('cupy')
    try:
        if cp.cuda.runtime.getDeviceCount():
            return cp
    except RuntimeError:
        pass
    pytest.skip('no GPU')


def _compare_gpu(cpu, gpu, tol):
    assert (cpu.rank, cpu.undetermined) == (gpu.rank, gpu.undetermined)
    close(list(cpu.zeta.values()), list(gpu.zeta.values()), tol)
    close(cpu.singular_values, gpu.singular_values, tol)
    close(cpu.matrix_rms, gpu.matrix_rms, tol)
    for x, y in zip(cpu.blocks, gpu.blocks, strict=True):
        assert x.states == y.states
        for name in ('reference', 'fitted', 'energies', 'fitted_energies'):
            close(getattr(x, name), getattr(y, name), tol)


@pytest.mark.parametrize('n,opts', [(16, {'core_holes': 0}), (15, {}), (16, {'spins': (0,)})])
def test_device_response(cupy, n, opts):
    rng = np.random.default_rng(72)
    z = rng.normal(size=(3, 9, 9))*.01
    z -= z.transpose(0, 2, 1)
    v = np.diag(rng.normal(size=9))
    radial = {'F2dd': 2.1, 'G1pd': .7}
    h, g = three.model_integrals(v, radial)
    cpu = soc.fit(z, n, spin_free=(h, g), **opts)
    pair = (cupy.asarray(h), cupy.asarray(g))
    gpu = soc.fit(cupy.asarray(z), n, spin_free=pair, backend='gpu', **opts)
    _compare_gpu(cpu, gpu, 1.e-10)
    full = soc.fit_matrices([cupy.asarray(gpu.blocks[0].reference)], n, spin_free=pair,
                            backend='gpu', **opts)
    _compare_gpu(cpu, full, 1.e-10)
    close(gpu.blocks[0].fitted_energies,
          soc.spectrum(cupy.asarray(v), radial, gpu.representative, n, backend='gpu', **opts),
          1.e-10)


@pytest.mark.parametrize('method', ('1e', 'ri1x', 'exact'))
def test_device_integrals(cupy, nickel, method):
    mf, _, mo, cols = nickel
    cpu = three.three_shell(mf, mo, cols, 16, soc=method, core_holes=1)
    gpu = three.three_shell(mf, cupy.asarray(mo), cols, 16, soc=method,
                            core_holes=1, backend='gpu')
    close(cpu.somf, gpu.somf, 1.e-9)
    close(list(cpu.zeta.values()), list(gpu.zeta.values()), 1.e-9)
    _compare_gpu(cpu.soc, gpu.soc, 5.e-9)
