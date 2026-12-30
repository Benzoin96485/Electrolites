"""Independent two-hole Hamiltonian, orbital gradients and spin traces."""
import numpy as np
import pytest
from pyscf import gto, scf
from scipy.linalg import expm, fractional_matrix_power

from electrolites import ailft, ailft_orbital as opt, ailft_shells, ailft_three
from test_ailft_three import _basis, _pair_matrix, _random_integrals


def check(x, y, tol=1.e-11):
    np.testing.assert_allclose(x, y, atol=tol, rtol=0.)


@pytest.mark.parametrize('nelec,holes', [(16, 1), (16, 0), (2, None), (17, 1), (8, 1)])
def test_trace(nelec, holes):
    """Full pure-spin traces vs explicit CI including every selected spin."""
    h, g = _random_integrals()
    avg = opt.active_average(h, g, nelec, core_holes=holes)
    explicit = opt.active_average(h, g, nelec, roots=avg.counts, core_holes=holes)
    check(avg.energy, explicit.energy)
    check(avg.dm1, explicit.dm1)
    check(avg.dm2, explicit.dm2)
    check(np.trace(avg.dm1), nelec)
    check(np.einsum('ijkk->ij', avg.dm2), (nelec-1)*avg.dm1)
    assert not avg.eigenvalues
    for s in avg.weights:
        check(avg.spin_energy[s], explicit.eigenvalues[s].mean())
        # S^2 = N(4-N)/4 - 1/2 sum_ij Gamma_ijji in this convention.
        one = opt.active_average(h, g, nelec, spins=[s], core_holes=holes)
        check(nelec*(4-nelec)/4-.5*np.einsum('ijji->', one.dm2), s*(s+1))


def test_mixed_blocks_and_normalization():
    h, g = _random_integrals()
    eight = {'3d': (8, 8)}
    nine = {'3d': (9, 9)}
    x = opt.active_average(h, g, 16, limits=[eight, nine], weights=[.8, .2])
    assert x.dimensions == {1: 30, 0: 35}
    check(x.energy, opt.active_average(h, g, 16, core_holes=1, weights=[.8, .2]).energy)
    for limits in ([eight, eight], [nine, eight]):
        with pytest.raises(ValueError):
            opt.active_average(h, g, 16, limits=limits, roots={1: 1})
    with pytest.raises(ValueError, match='positive weight'):
        opt.active_average(h, g, 16, weights=[.5, .4])
    with pytest.raises(ValueError, match='root count'):
        opt.active_average(h, g, 16, spins=[1, 0], roots={1: 3})
    with pytest.raises(ValueError, match='roots'):
        opt.active_average(h, g, 16, roots={0: 46})
    with pytest.raises(ValueError, match='dense_limit'):
        opt.active_average(h, g, 16, roots='valence', dense_limit=3)


def test_valence_subspace():
    """Internal degeneracies are allowed, straddling one is not."""
    h = np.diag([-10., -5., -5., -5., -1., -1., -1., -1., -1.])
    g = np.zeros((9,)*4)
    a = opt.active_average(h, g, 16, core_holes=1, roots='valence')
    assert a.counts == {1: 10, 0: 15}
    for spin in a.counts:
        check(a.gap[spin], 4.)
        check(a.valence_overlap[spin], 1.)
    with pytest.raises(opt.LostState, match='gap'):
        opt.active_average(h, g, 16, core_holes=1, roots={0: 1})
    with pytest.raises(ValueError, match='absent'):
        opt.active_average(h, g, 16, limits={'3d': (9, 9)}, roots='valence')
    h = np.diag([-11., -7., -5., -.1, -4., -3., -2., -1.3, -.87])
    # The lowest 10 triplets are now isolated but contain non-valence states.
    with pytest.raises(opt.LostState, match='projection'):
        opt.active_average(h, g, 16, spins=[1], core_holes=1, roots='valence')
    x = opt.active_average(h, g, 16, core_holes=1, roots={1: 10})
    assert x.gap[1] > 0. and not x.valence_overlap


def molecule():
    """A small nonsymmetric probe with one closed and two empty MOs."""
    mol = gto.M(atom='Ar 0 0 0; H 1.1 .53 -.45', charge=1, verbose=0,
                basis={'Ar': [[0, [45., 1.]], [0, [6., 1.]], [0, [.25, 1.]],
                              [1, [2.1, 1.]], [2, [.52, 1.]]],
                       'H': [[0, [.42, 1.]]]})
    # Deliberately unaligned orbitals and a virtual between s and p.
    cols = {'3d': [6, 7, 8, 9, 10], '2p': [3, 4, 5], '1s': [1]}
    mo = fractional_matrix_power(mol.intor_symmetric('int1e_ovlp'), -.5)
    rng = np.random.default_rng(631)
    k = .015*rng.standard_normal(mo.shape)
    return scf.RHF(mol), mo @ expm(k-k.T), cols


def independent(mf, mo, cols, counts, weights, holes, df=False):
    """AO contraction, direct spin-adapted CI of two missing particles."""
    a = np.array(sum((cols[label] for label in ailft_three.LABELS), []))
    c = mo[:, np.r_[0, a]]
    h = c.T @ mf.get_hcore() @ c
    if df:
        from pyscf import ao2mo
        g = ao2mo.restore(1, mf.with_df.ao2mo(c), c.shape[1])
    else:
        g = np.einsum('uvwx,ui,vj,wk,xl->ijkl', mf.mol.intor('int2e'),
                      c, c, c, c, optimize=True)
    e = mf.mol.energy_nuc()+2*h[0, 0]+g[0, 0, 0, 0]
    h = h+2*g[:, :, 0, 0]-g[:, 0, :, 0]
    pair = _pair_matrix(h[1:, 1:], g[1:, 1:, 1:, 1:], holes=True)
    for spin, w in zip((1, 0), weights):
        b = _basis(spin, holes)
        roots = np.linalg.eigvalsh(b.T @ pair @ b)
        e += w*roots[:counts[spin]].mean()
    return e


@pytest.mark.parametrize('roots,df', [('all', False), ({1: 7, 0: 11}, False),
                                      ({1: 7, 0: 11}, True)])
def test_independent_gradient(roots, df):
    mf, mo, cols = molecule()
    if df:
        mf = mf.density_fit(auxbasis='weigend')
    weights = [.65, .35]
    p = opt.Problem(mf, mo, cols, 16, weights=weights, core_holes=1,
                    frozen=[2, 5], roots=roots)
    assert not any(2 in pair or 5 in pair for pair in p.pairs)
    assert (6, 3) in p.pairs and (4, 1) not in p.pairs
    rng = np.random.default_rng(351)
    k = np.zeros_like(mo)
    for i, j in p.pairs:
        k[i, j] = rng.normal(scale=.01)
    u = expm(k-k.T)
    x = p.evaluate(u)

    def energy(v):
        return independent(mf, mo @ v, cols, x.average.counts, weights, 1, df)

    check(x.energy, energy(u), 1.e-10)
    for pair in [(1, 0), (6, 0), (11, 0), (11, 3), (11, 9), (6, 1), (8, 4)]:
        assert pair in p.pairs
        a = np.zeros_like(k)
        a[pair] = 1.
        a -= a.T

        def diff(t):
            return (energy(u @ expm(t*a))-energy(u @ expm(-t*a)))/(2*t)

        d1, d2 = diff(.0002), diff(.0001)
        check((4*d2-d1)/3, x.gradient[pair], 2.e-7)
    check(x.grad_norm, np.linalg.norm(np.tril(x.gradient, -1)))
    check(x.gradient, -x.gradient.T)



def test_mask_orbital_gauge_and_frozen_core():
    mf, mo, cols = molecule()
    args = dict(roots={1: 10, 0: 15}, core_holes=1)
    p = opt.Problem(mf, mo, cols, 16, **args)
    q = opt.Problem(mf, mo, cols, 16, **args, frozen=[0, 2])
    x, y = p.evaluate(), q.evaluate()
    check(x.energy, y.energy, 1.e-10)
    check(y.gradient[[0, 2]], 0.)
    check(y.gradient[q._pairs], x.gradient[q._pairs], 2.e-10)

    # Gauge invariance for a rotation across the s/p partition (the union
    # is RAS1) and an arbitrary transformation inside the d shell.
    rng = np.random.default_rng(123)
    u = np.eye(mo.shape[1])
    for idx in (cols['1s']+cols['2p'], cols['3d']):
        k = rng.normal(size=(len(idx),)*2)
        u[np.ix_(idx, idx)] = expm(.1*(k-k.T))
    u[:, 7] *= -1
    z = q.evaluate(u)
    check(z.energy, x.energy)
    check(z.gradient, u.T @ y.gradient @ u, 1.e-10)
    assert not any(i in [3, 4, 5] and j == 1 for i, j in p.pairs)
    assert len(p.pairs)-len(opt.Problem(mf, mo, cols, 16, **args,
                                      active_rotation=False).pairs) == 4*5
    no_shell = opt.Problem(mf, mo, cols, 16, **args, active_rotation=False).evaluate()
    assert np.linalg.norm(no_shell.shell_gradient) > 1.e-4
    check(no_shell.shell_gradient, x.shell_gradient)
    check(no_shell.gradient[6:11, [1, 3, 4, 5]], 0.)

    full = opt.Problem(mf, mo, cols, 16)
    act = [1, *range(3, 11)]
    assert not any(i in act and j in act for i, j in full.pairs)
    disjoint = opt.Problem(mf, mo, cols, 16, limits=[{'1s': (i, i)} for i in range(3)])
    assert disjoint.pairs == full.pairs
    check(disjoint.evaluate().energy, full.evaluate().energy)
    occupied = opt.Problem(mf, mo, cols, 16, core_holes=0)
    assert (1, 0) not in occupied.pairs and (5, 0) not in occupied.pairs
    assert (6, 0) in occupied.pairs
    # Distinct shell limits can also make s-p nonredundant.
    separate = opt.Problem(mf, mo, cols, 16, limits={'1s': (2, 2)})
    assert (4, 1) in separate.pairs and (6, 4) not in separate.pairs


def test_optimization_guards():
    mf, mo, cols = molecule()
    p = opt.Problem(mf, mo, cols, 16, core_holes=1, frozen=[0, 2, 11])
    assert len(p.pairs) == 20
    with pytest.raises(ValueError, match='orthogonal'):
        p.evaluate(np.zeros_like(mo))
    with pytest.raises(ValueError, match='frozen'):
        p.evaluate(np.eye(len(mo))[:, ::-1])
    with pytest.raises(opt.LostState, match='overlap'):
        p.evaluate(np.eye(len(mo))[:, [0, 1, 2, 3, 4, 6, 5, 7, 8, 9, 10, 11]])
    with pytest.raises(RuntimeError, match='gradient'):
        p.optimize(max_cycle=0)
    for option, value in [('conv_tol_grad', 0.), ('max_step', np.nan), ('max_cycle', -1)]:
        with pytest.raises(ValueError):
            p.optimize(**{option: value})
    with pytest.raises(MemoryError, match='freeze'):
        opt.Problem(mf, mo, cols, 16, max_memory=1.e-6)
    with pytest.raises(ValueError, match='frozen'):
        opt.Problem(mf, mo, cols, 16, frozen=[1, 1])
    with pytest.raises(ValueError, match='S-orthonormal'):
        opt.Problem(mf, mo*2., cols, 16)
    q = opt.Problem(mf, mo, cols, 16, core_holes=1, frozen=[0, 2, 11], active_rotation=False)
    assert not q.pairs
    result = q.optimize(max_cycle=0, fit=False)
    assert result.point.grad_norm == 0. and len(result.history) == 1 and result.field is None


def _nickel():
    from benchmarks.ailft import reference
    mf, mo = reference('Ni2+')
    one = ailft.ailft(mf, 8, mo_coeff=mo, conv_tol=1.e-11)
    mo, cols, _ = ailft_shells.add_shell(mf, one, '3p')
    _, cs, _ = ailft_shells.add_shell(mf, one, '3s')
    cols['3s'] = cs['3s']
    return mf, mo, cols, one


def test_filled_shell_limit_and_fit():
    mf, mo, cols, one = _nickel()
    p = opt.Problem(mf, mo, cols, 16, core_holes=0)
    x = p.evaluate()
    check(x.energy, one.e_average, 1.e-9)
    assert x.grad_norm < 1.e-5
    # Full average and a protected low cluster at the same restriction
    # define different objectives. Both refit the complete restricted CI.
    for roots in ('all', 'valence'):
        problem = opt.Problem(mf, mo, cols, 16, core_holes=1, roots=roots,
                              active_rotation=roots != 'valence')
        out = problem.optimize(conv_tol_grad=1.e-7)
        field, point = out.field, out.point
        assert len(out.history) > 1
        assert np.max(np.diff(np.array(out.history)[:, 0])) < 1.e-11
        assert point.grad_norm <= 1.e-7 and point.energy < out.history[0][0]
        assert field.casci.rank == 52
        check(field.ecore, point.ecore, 1.e-9)
        for s, k in point.average.counts.items():
            assert len(field.casci.energies[s]) == point.average.dimensions[s]
            check(field.casci.energies[s][:k].mean(), point.average.spin_energy[s], 1.e-9)
        if roots == 'valence':
            assert min(point.average.valence_overlap.values()) > .99
            assert point.energy < x.energy
            # Stationarity with the internal rotations suppressed does
            # not imply a minimum when they are included. The free ion
            # has a symmetry-breaking instability in the s-d direction.
            k = np.zeros_like(mo)
            k[cols['3d'][0], cols['3s'][0]] = 1.
            k -= k.T
            low = [problem.evaluate(point.rotation @ expm(a*k)).energy
                   for a in (.001, -.001)]
            assert max(low) < point.energy - 1.e-9
        else:
            assert point.energy > x.energy



@pytest.mark.parametrize('name', ['ras', 'triplet', 'singlet'])
def test_orca_same_orbitals(name):
    """Both the iterated energy and the last CI can be checked on one frame."""
    import json
    from benchmarks.ailft_orbital_orca import DATA, molecule
    data = json.loads(DATA.read_text())
    mf = scf.ROHF(molecule('Ni2+'))
    row = data[name]
    cols = {'3s': [5], '3p': [6, 7, 8], '3d': list(range(9, 14))}
    mo = np.array(row['mo'])
    p = opt.Problem(mf, mo, cols, 16, core_holes=1)
    x = p.evaluate()
    check(x.energy, row['energy'], 5.e-9)
    check(x.grad_norm, row['gradient'], 2.e-8)
    assert np.linalg.norm(x.gradient[9:14, 5:9]) < 1.e-9
    alt = [opt.Problem(mf, mo, cols, 16, spins=[s],
                       core_holes=None if 2*s+1 in row['skip'] else 1).evaluate()
           for s in (1, 0)]
    check((alt[0].energy+alt[1].energy)/2, row['iter_energy'], 5.e-9)
    check(np.linalg.norm(alt[0].gradient+alt[1].gradient)/np.sqrt(8), row['iter_gradient'], 2.e-8)
    if name == 'ras':
        for i in (1, 2):
            plus, minus = (data[f'{sign}{i}']['energy'] for sign in ('pos', 'neg'))
            check((plus-minus)/(2*np.deg2rad(.01*i)), x.gradient[22, 9], 1.e-7)
        y = p.optimize(fit=False, conv_tol_grad=1.e-7).point
        check(y.energy, data['both']['energy'], 5.e-9)
        assert y.energy < x.energy - 1.e-4
