"""Three-shell checks using radial integration and a two-particle CI matrix."""
from math import gamma, sqrt

import numpy as np
import pytest
from pyscf import ao2mo, gto, scf
from scipy.integrate import quad

from electrolites import ailft_shells as sh, ailft_three as three

PARAMETERS = ('F0ss', 'F0pp', 'F2pp', 'F0dd', 'F2dd', 'F4dd',
              'F0sp', 'G1sp', 'F0sd', 'G2sd', 'F0pd', 'F2pd',
              'G1pd', 'G3pd', 'R2sddd', 'R1sppd', 'R2sdpp')
EXP = [4.7, 1.8, .63]


def close(x, y, tol=1.e-11):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0.)


def _atomic():
    basis = {'He': [[angular, [a, 1.]] for angular, a in enumerate(EXP)]}
    return gto.M(atom='He 0 0 0', basis=basis, verbose=0)


def _radial(label):
    """Normalized primitive Gaussians. Set r_small = u*r_large and
    analytically integrate out r_large, leaving one regular integral.
    """
    kind, k, pair = label[0], int(label[1]), label[2:]
    if kind == 'F':
        pair = 2*pair[0] + 2*pair[1]
    if kind == 'G':
        pair *= 2
    angular = ['spd'.index(x) for x in pair]
    a = [EXP[x] for x in angular]
    norm = np.prod([sqrt(2*(2*z)**(m+1.5)/gamma(m+1.5)) for m, z in zip(angular, a)])
    power = (sum(angular)+5)*.5

    def half(i, j):
        aa, bb = a[i]+a[i+1], a[j]+a[j+1]
        return quad(lambda u: u**(angular[i]+angular[i+1]+k+2)/(aa*u*u+bb)**power,
                    0., 1., epsabs=1.e-15, epsrel=1.e-13)[0]
    return norm * gamma(power) * .5 * (half(0, 2) + half(2, 0))


def test_gaunt_and_radial():
    mol = _atomic()
    h = scf.hf.get_hcore(mol)
    g = mol.intor('int2e')
    params = {k: _radial(k) for k in PARAMETERS}
    # libcint integral over the full real-space Coulomb interaction.
    close(three.model_integrals(h, params)[1], g, 1.e-12)
    fit = three.fit(h, g, 2)
    assert fit.rank == fit.nparameter == 56 and not fit.undetermined
    assert set(fit.slater) == set(PARAMETERS)
    for k in PARAMETERS:
        close(fit.slater[k], params[k], 1.e-12)
    close(fit.v, h)
    assert fit.matrix_rms < 1.e-13 and fit.energy_rms < 1.e-12
    # Angular coefficients from polynomials Y_00, Y_10 and Y_20.
    close(g[0, 3, 0, 3], params['G1sp']/3)
    close(g[0, 6, 0, 6], params['G2sd']/5)
    close(g[0, 3, 3, 6], 2*params['R1sppd']/(3*sqrt(5)))
    close(g[0, 1, 1, 6], -params['R1sppd']/(3*sqrt(5)))
    close(g[0, 6, 3, 3], 2*params['R2sdpp']/(5*sqrt(5)))
    close(g[0, 6, 6, 6], 2*params['R2sddd']/(7*sqrt(5)))


def _random_integrals():
    rng = np.random.default_rng(1143)
    h = rng.normal(size=(9, 9))
    factors = rng.normal(size=(14, 9, 9)) * .08
    factors += factors.transpose(0, 2, 1)
    return (h + h.T)*.2, np.einsum('kpq,krs->pqrs', factors, factors)


def _pair_matrix(h, g, holes):
    """Independent |p alpha, q beta> Hamiltonian, or two missing electrons
    relative to the filled shell. No Slater-Condon determinant library.
    """
    e = 0.
    if holes:
        j = np.einsum('pqii->pq', g)
        k = np.einsum('piiq->pq', g)
        e = np.trace(2*h + 2*j - k)
        h = -h - 2*j + k
    return (e*np.eye(81) + np.kron(h, np.eye(9)) + np.kron(np.eye(9), h)
            + g.transpose(0, 2, 1, 3).reshape(81, 81))


def _basis(spin, core_holes=None):
    """Symmetric / antisymmetric two-particle spatial functions."""
    basis = []
    for p in range(9):
        for q in range(p + 1 - spin):
            if core_holes is not None and int(p < 4) + int(q < 4) > core_holes:
                continue
            z = np.zeros((9, 9))
            z[p, q], z[q, p] = 1., (-1.)**spin
            basis.append(z.ravel()/np.linalg.norm(z))
    return np.array(basis).T


@pytest.mark.parametrize('nelec,holes,spins', [
    (2, None, (0, 1)), (16, None, (0, 1)), (16, 1, (1, 0)), (16, 0, (1,)),
])
def test_independent_nonmodel_fit(nelec, holes, spins):
    """The baseline is deliberately outside the model space. A valid
    solution needs a nonzero displacement from the integral projection.
    """
    h, g = _random_integrals()
    fixed = {k: .12 for k in PARAMETERS if k.startswith('F0')}
    fit = three.fit(h, ao2mo.restore(8, g, 9), nelec, spins=spins, fixed=fixed,
                    core_holes=holes)
    basis = [_basis(s, holes) for s in spins]

    def entries(h, g):
        a = _pair_matrix(h, g, nelec == 16)
        return np.concatenate([(u.T @ a @ u).ravel() for u in basis])

    indices = np.tril_indices(9)
    full = []
    for p, q in zip(*indices):
        z = np.zeros_like(h)
        z[p, q] = z[q, p] = 1.
        full.append(entries(z, np.zeros_like(g)))
    names = [k for k in PARAMETERS if k not in fixed]
    for name in names:
        full.append(entries(*three.model_integrals(np.zeros_like(h), {name: 1.})))
    a = np.array(full).T
    b = entries(h, g) - entries(*three.model_integrals(np.zeros_like(h), fixed))
    ref, _, rank, _ = np.linalg.lstsq(a, b, rcond=1.e-11)
    order = [f'V[{p},{q}]' for p, q in zip(*indices)] + names
    x = [fit.representative[k] for k in order]
    assert fit.rank == rank and fit.nparameter == len(x)
    close(a @ x, a @ ref)
    close(fit.matrix_rms, np.linalg.norm(a @ ref - b)/sqrt(len(b)))
    close(fit.residual, np.linalg.norm(a @ ref - b)/np.linalg.norm(b))
    assert fit.matrix_rms > 1.e-4
    if rank == len(x):
        close(x, ref)
        assert np.max(abs(fit.v-h)) > 1.e-4
    null = fit.nullspace[:, [fit.parameter_order.index(k) for k in order]]
    close(null @ null.T, np.eye(len(x)-rank))
    close(a @ null.T, 0.)
    for s, u in zip(spins, basis):
        close(fit.energies[s], np.linalg.eigvalsh(u.T @ _pair_matrix(h, g, nelec == 16) @ u))
        model = (a @ ref + entries(*three.model_integrals(np.zeros_like(h), fixed)))
        offset = sum(t.shape[1]**2 for t in basis[:spins.index(s)])
        n = u.shape[1]
        close(fit.fitted_energies[s], np.linalg.eigvalsh(model[offset:offset+n*n].reshape(n, n)))


def _model():
    h, _ = _random_integrals()
    return h, {k: (i-3)*.013 for i, k in enumerate(PARAMETERS)}


def test_ranks_and_linear_combinations():
    h, p = _model()
    _, g = three.model_integrals(h, p)
    fit = three.fit(h, g, 16, fixed=())
    assert (fit.rank, fit.nparameter) == (59, 62)
    assert fit.nullspace.shape == (3, 62)
    assert np.isnan(fit.v[1, 1]) and np.isnan(fit.slater['F0ss'])
    close(fit.combination({'V[1,1]': 1., 'V[3,3]': -1.}), h[1, 1]-h[3, 3])
    assert np.isnan(fit.combination({'V[1,1]': 1., 'V[0,0]': -1.}))
    close(fit.combination({'F0ss': 1, 'F0dd': 1, 'F0sd': -2}),
          p['F0ss'] + p['F0dd'] - 2*p['F0sd'])
    # N_a*(N-1) = N_a*(N_a-1) + sum_b N_a*N_b, b != a.
    gauge = dict.fromkeys(fit.parameter_order, 0.)
    gauge.update({'F0ss': 2., 'F0sp': 1., 'F0sd': 1., 'V[0,0]': -15.})
    w = np.array(list(gauge.values()))
    close(fit.nullspace.T @ (fit.nullspace @ w), w)
    with pytest.raises(ValueError, match='unknown'):
        fit.combination({'G1ss': 1})
    for a, b in zip(fit.representative_integrals(), (h, g)):
        close(a, b)

    ras = three.fit(h, g, 16, core_holes=1)
    assert (ras.rank, ras.nparameter) == (52, 56)
    assert ras.occupations == (((1, 6, 9), (2, 5, 9), (2, 6, 8)),)
    assert all(np.isnan(ras.slater[k]) for k in ('G1sp', 'F2pp', 'R1sppd', 'R2sdpp'))
    assert np.isnan(ras.block('2p').diagonal()).all()
    for label, cut in [('2p', slice(1, 4)), ('3d', slice(4, 9))]:
        e = np.linalg.eigvalsh(h[cut, cut])
        close(ras.levels[label], e-e.mean())
    close(ras.slater['R2sddd'], p['R2sddd'])
    for name in ('R1sppd', 'R2sdpp'):
        for k in (None, 1):
            perturbed = three.spectrum(h, p | {name: 3.}, 16, core_holes=k)
            diff = max(np.max(abs(perturbed[s]-e)) for s, e in
                       (fit if k is None else ras).energies.items())
            if k:
                assert diff < 1.e-12
            else:
                assert diff > 1.e-3


def test_frozen_core_and_independent_blocks():
    h, g = _random_integrals()
    fit = three.fit(h, g, 16, core_holes=0)
    assert fit.rank == 17 and np.isnan(fit.levels['2p']).all()
    # Freeze 1s and 2p analytically and solve the d-shell problem.
    vhf = 2*np.einsum('pqii->pq', g[:, :, :4, :4]) - np.einsum('piiq->pq', g[:, :4, :4])
    ecore = np.trace((2*h + vhf)[:4, :4])
    d = sh.fit((h+vhf)[4:, 4:], g[4:, 4:, 4:, 4:], 8, ['3d'])
    for s in d.energies:
        close(fit.energies[s], d.energies[s] + ecore)
        close(fit.fitted_energies[s], d.fitted_energies[s] + ecore)
    close(fit.levels['3d'], d.levels['3d'])
    close(fit.matrix_rms, d.matrix_rms)
    limits = [{'1s': (i, i), '2p': (j, j)} for i, j in ((2, 6), (2, 5), (1, 6))]
    decoupled = three.fit(h, g, 16, limits=limits)
    close(decoupled.dimensions[1], [10, 15, 5])
    close(decoupled.dimensions[0], [15, 15, 5])
    assert decoupled.rank == 28 and np.isnan(decoupled.slater['R2sddd'])
    assert np.isnan(decoupled.block('1s', '2p')).all()
    combined = three.fit(h, g, 16, core_holes=1)
    for s in combined.energies:
        assert np.max(abs(combined.energies[s]-decoupled.energies[s])) > .01
        parts = [three.fit(h, g, 16, spins=[s], limits=b,
                           fixed=decoupled.representative) for b in limits]
        close(decoupled.energies[s], np.sort(np.concatenate([x.energies[s] for x in parts])))
        assert all(x.rank == x.nparameter == 0 for x in parts)


def test_f0dd_configuration_energies():
    # A d-shell monopole shifts each configuration by the number of d pairs.
    for holes in [None, 1, 0]:
        e = three.spectrum(np.zeros((9, 9)), {'F0dd': 1.}, 16, core_holes=holes)
        for s in (0, 1):
            n = [15-5*s, 20, 10-4*s]
            expected = np.repeat([28., 36., 45.], n)
            close(e[s], expected[:sum(n[:3 if holes is None else holes+1])])


def test_wide_fit():
    h, g = _random_integrals()
    f = three.fit(h, g, 1, energies=False)
    close(f.v, h)
    assert f.nullspace.shape == (11, 62) and len(f.singular_values) == 56
    assert f.rank == 45 and not f.energies and np.isnan(f.energy_rms)
    f = three.fit(h, g, 17)
    assert f.rank == 45 and f.nullspace.shape == (11, 62)
    assert f.matrix_rms < 1.e-13 and f.energy_rms < 1.e-11


def test_mo_orientation():
    mf = scf.RHF(_atomic())
    rng = np.random.default_rng(7484)
    mo = np.eye(9)
    mo[0, 0] = -1.
    for n in [3, 5]:
        i = (n//2)**2
        mo[i:i+n, i:i+n] = np.linalg.qr(rng.normal(size=(n, n)))[0]
    c = {'3d': [7, 6, 5, 4, 8], '1s': [0], '2p': [3, 1, 2]}
    x = three.three_shell(mf, mo, c, 2)
    close(x.active, np.eye(9))
    close(x.ecore, 0.)
    close(x.h1, mf.get_hcore())
    close(x.h2, mf.mol.intor('int2e'))
    for k in PARAMETERS:
        close(x.casci.slater[k], _radial(k))
    with pytest.raises(ValueError, match='share'):
        three.three_shell(mf, mo, c | {'1s': [3]}, 2)
    with pytest.raises(ValueError, match='columns'):
        three.three_shell(mf, mo, c | {'3d': [7, 6, 5, 4, 10]}, 2)
    with pytest.raises(ValueError, match='orthonormal'):
        three.three_shell(mf, mo*1.1, c, 2)
    with pytest.raises(ValueError, match='insufficient'):
        three.three_shell(mf, mo[:, [1, 0, *range(2, 9)]], c, 2)
    with pytest.raises(ValueError, match='closed-shell'):
        three.three_shell(mf, mo, c, 1)
    with pytest.raises(NotImplementedError, match='nonrelativistic'):
        three.three_shell(mf.x2c(), mo, c, 2)


def test_checks():
    h, g = _random_integrals()
    with pytest.raises(ValueError, match='one s'):
        three.layout(['2p', '3p', '4f'])
    with pytest.raises(ValueError, match='unknown radial'):
        three.model_integrals(h, {'R1sddd': .1})
    with pytest.raises(ValueError, match='symmetric'):
        three.model_integrals(np.tril(h), {})
    with pytest.raises(ValueError, match='Coulomb'):
        three.fit(h, g.transpose(0, 2, 1, 3), 16)
    for kw, msg in [
            ({'limits': [{'1s': (1, 2)}, {'2p': (5, 6)}]}, 'overlap'),
            ({'limits': {'1s': (0, 0)}, 'core_holes': 1}, 'no occupation'),
            ({'limits': {'1s': (0, 3)}}, 'invalid occupation'),
            ({'limits': {'1s': 2}}, 'min, max'),
            ({'limits': {'3p': (5, 6)}}, 'unknown shell'),
            ({'core_holes': True}, 'core_holes'), ({'spins': [2]}, 'no states'),
            ({'dense_limit': 40}, 'determinants'), ({'backend': 'x'}, 'backend'),
            ({'fixed': ('unknown',)}, 'fixed parameters')]:
        with pytest.raises(ValueError, match=msg):
            three.fit(h, g, 16, **kw)


def test_orca7_forward_diagnostic():
    """Check stored 7.0.0 roots. Preserve the physical dd monopole even
    though the tested external forward simulator appears insensitive to it.
    """
    import json

    from benchmarks import ailft_three as ref

    data = json.loads(ref.DATA.read_text())
    assert set(data) == set(ref.CASES)
    for k in ref.CASES:
        entry = data[k]
        assert entry['status'] == 'BLAS_Trace failed after CI'
        levels = np.array(entry['roots_Eh'])*ref.EV
        p = ref.parameters(k)[1]
        y = ref.forward(k)
        if p['F0dd'] and k not in ref.TWO:
            # The difference persists after subtracting a common energy.
            assert np.max(abs(y-y.min() - (levels-levels.min()))) > 1.
            y = ref.forward(k, drop=True)
        close(y, levels, 1.5e-9)
    for a, b in [('orig', 'orig_drop'), ('ras', 'ras_drop'),
                 ('all', 'all_drop'), ('p_only', 'dd')]:
        assert data[a]['roots_Eh'] == data[b]['roots_Eh']
    for k in set(ref.CONTROL) - {'p_only', 'dd'}:
        assert data[k]['roots_Eh'] != data['p_only']['roots_Eh']
    shift = (np.array(data['pd1']['roots_Eh'])-data['pd0']['roots_Eh'])*ref.EV
    close([shift.min(), shift.max()], [28., 36.], 3.e-9)


def test_mid_shell_spin_counts():
    # N=12 with at most one s+p hole. In order of M=0,1,2,3 the d4
    # determinant counts are [100,50,5,0]. The one-hole d5 counts
    # (four choices of hole orbital, both spins) are [800,500,104,4].
    # Subtract adjacent counts to get pure-spin dimensions per Nd.
    e = three.spectrum(np.zeros((9, 9)), {'F0dd': 1.}, 12, core_holes=1)
    assert set(e) == {0, 1, 2, 3}
    for s, counts in enumerate(((50, 300), (45, 396), (5, 100), (0, 4))):
        close(e[s], np.repeat([6., 10.], counts))
