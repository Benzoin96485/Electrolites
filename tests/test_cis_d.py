"""RI-CIS(D), separate spin components and a determinant-space reference."""
import copy

import numpy as np
import pytest
from pyscf import df, fci, gto, scf

from benchmarks.cis_d import DATA, compare, reference
from benchmarks.triplet_grad import solve
from electrolites import cis_d, dh_td


@pytest.mark.parametrize('name', ['water', 'h2co'])
@pytest.mark.parametrize('singlet', [True, False])
def test_orca_components(name, singlet):
    td = reference(name, singlet, False)
    result = cis_d.analyze(td, auxbasis='def2-svp-ri', block_size=2)
    errors = compare(name, result)
    assert errors.pop('components') < 5.2e-6
    assert errors.pop('bare_cis') < 1e-8
    assert errors.pop('channels') < 2.2e-7
    assert max(errors.values()) < 3e-7
    assert list(result['channels']) == DATA['scale_order']
    assert result['backend'] == 'cpu'
    original = result['excitation'].copy()
    bare = cis_d.rescale(result, [0]*4)
    np.testing.assert_array_equal(bare['excitation'], td.e)
    np.testing.assert_array_equal(result['excitation'], original)
    td.xy = [(-x, y) for x, y in td.xy]
    reverse = cis_d.analyze(td, block_size=100, auxbasis='def2-svp-ri')
    np.testing.assert_allclose(reverse['components'], result['components'], atol=1e-12, rtol=0)


def _determinants(td, root, auxbasis, *, nonunit=False):
    """Project H|CIS> onto doubles and H|0> onto ground-state MP2 pairs."""
    mol = td.mol
    x, _ = td.xy[root]
    no, nv = x.shape
    n = no+nv
    nc = td._scf.mo_coeff.shape[1]-n
    c, eps = td._scf.mo_coeff[:, nc:], td._scf.mo_energy[nc:]
    nelec = (no, no)
    assert mol.nelec == (no+nc, no+nc)
    aux = df.addons.make_auxmol(mol, auxbasis)
    raw = df.incore.aux_e2(mol, aux, aosym='s1')
    mo = np.einsum('pi,qj,pqP->ijP', c, c, raw, optimize=True).reshape(n*n, -1)
    eri = (mo @ np.linalg.solve(aux.intor('int2c2e'), mo.T)).reshape((n,)*4)
    # Normal-order the fitted fluctuation potential relative to the
    # unperturbed reference, using its original orbital energies.
    h1 = np.diag(eps) - 2*np.einsum('pqii->pq', eri[:, :, :no, :no])
    h1 += np.einsum('piiq->pq', eri[:, :no, :no, :])
    h2 = fci.direct_spin1.absorb_h1e(h1, eri, n, nelec, .5)

    def action(ci):
        return fci.direct_spin1.contract_2e(h2, ci, n, nelec)

    def excite(ci):
        result = np.zeros_like(ci)
        for i in range(no):
            alpha = fci.addons.des_a(ci, n, nelec, i)
            beta = fci.addons.des_b(ci, n, nelec, i)
            for a in range(nv):
                up = fci.addons.cre_a(alpha, n, (no-1, no), a+no)
                down = fci.addons.cre_b(beta, n, (no, no-1), a+no)
                result += x[i, a]*(up+down if td.singlet else up-down)
        return result

    occ = fci.cistring.gen_occslst(range(n), no)
    holes = (occ >= no).sum(axis=1)
    energy = eps[occ].sum(axis=1)-eps[:no].sum()
    den = energy[:, None]+energy[None, :]
    ground = np.zeros_like(den)
    ground[0, 0] = 1
    singles = excite(ground)
    norm2 = np.sum(singles**2)
    if not nonunit:
        np.testing.assert_allclose(norm2, 1., atol=1e-13, rtol=0)
    hg, hs = action(ground), action(singles)
    doubles = holes[:, None]+holes[None, :] == 2
    opposite = (holes[:, None] == 1) & (holes[None, :] == 1)
    direct, indirect = [], []
    for mask in (doubles & ~opposite, opposite):
        mp2 = np.zeros_like(den)
        mp2[mask] = -hg[mask]/den[mask]
        indirect.append(np.sum(hs*excite(mp2))-norm2*np.sum(hg*mp2))
        direct.append(np.sum(hs[mask]**2/(td.e[root]-den[mask])))
    return indirect+direct


@pytest.mark.parametrize('singlet', [True, False])
def test_explicit_determinants(singlet):
    mol = gto.M(atom='Li 0 0 0; H .05 .03 1.58', basis='sto-3g', verbose=0)
    td = solve(mol, 'rhf', True, singlet=singlet)
    aux = 'def2-svp-ri'
    a = cis_d.analyze(td, auxbasis=aux, block_size=1)
    for i in [0, 3]:
        ref = _determinants(td, i, aux)
        np.testing.assert_allclose(a['components'][i], ref, atol=1e-10, rtol=0)


@pytest.mark.parametrize('singlet', [True, False])
def test_frozen_determinants(singlet):
    mol = gto.M(atom='Li 0 0 0; H .05 .03 1.58', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    td = mf.TDA().set(nstates=4, singlet=singlet, conv_tol=1e-9)
    aux = 'def2-svp-ri'
    active = cis_d.solve_frozen(td, 1)
    assert td.xy is None and td.frozen is None and active._scf is mf
    assert active.solver_used == 'dense'
    iterative = cis_d.solve_frozen(td, 1, solver='iterative')
    np.testing.assert_allclose(iterative.e, active.e, rtol=0, atol=1e-10)
    a = cis_d.analyze(active, auxbasis=aux)
    assert a['ncore'] == 1
    for i in range(2):
        np.testing.assert_allclose(a['components'][i], _determinants(active, i, aux),
                                   atol=1e-10, rtol=0)
    # One active occupied orbital cannot form a parallel-spin pair.
    np.testing.assert_allclose(a['components'][:, ::2], 0, atol=1e-13, rtol=0)
    for bad in (-1, 0, 2, 8):
        with pytest.raises(ValueError):
            cis_d.solve_frozen(td, bad)
    for bad in ([0], True, 1.5):
        with pytest.raises(NotImplementedError):
            cis_d.solve_frozen(td, bad)
    with pytest.raises(ValueError, match='fresh'):
        cis_d.solve_frozen(active, 1)
    with pytest.raises(ValueError, match='solver'):
        cis_d.solve_frozen(td, 1, solver='unknown')


@pytest.mark.parametrize('singlet', [True, False])
def test_forward_doubles_determinants(singlet):
    """The forward TD amplitudes in Grimme and Neese retain their own norm."""
    from pyscf import tdscf
    from benchmarks.triplet_grad import solve_response

    mol = gto.M(atom='Li 0 0 0; H .05 .03 1.58', basis='sto-3g', verbose=0)
    mf = dh_td.reference(mol, 'WB2PLYP').run(conv_tol=1e-11)
    td = tdscf.rks.TDDFT(mf)
    td.singlet, td.nstates = singlet, 2
    solve_response(td, False, dense=True)
    aux = 'def2-svp-ri'
    a = dh_td.analyze(td, 'WB2PLYP', projection='x', auxbasis=aux)
    x, y = td.xy[0]
    assert np.linalg.norm(y) > 1e-4 and 2*np.sum(x**2) > 1.
    ref = _determinants(td, 0, aux, nonunit=True)
    np.testing.assert_allclose(a['components'][0], ref, atol=1e-10, rtol=0)


@pytest.mark.parametrize('spin_sign', [1, -1])
def test_size_consistency(spin_sign):
    """Eq. (14) is unchanged by a noninteracting fragment with its own MP2 pairs."""
    rng = np.random.default_rng(124)
    # Two fragments in the order occupied A, occupied B, virtual A, virtual B.
    eps = np.array([-.8, -.6, -.9, -.7, -.5, .1, .4, .6, .3, .5])
    gap = eps[None, 5:]-eps[:5, None]
    factors = np.zeros((8, 10, 10))
    for aux, idx in [(slice(0, 3), [0, 1, 5, 6, 7]), (slice(3, 8), [2, 3, 4, 8, 9])]:
        block = rng.normal(scale=.2, size=(len(factors[aux]), 5, 5))
        factors[aux, np.array(idx)[:, None], idx] = block+block.transpose(0, 2, 1)
    b = np.zeros_like(gap)
    b[:2, :3] = rng.normal(size=(2, 3))
    b /= np.linalg.norm(b)
    idx = [0, 1, 5, 6, 7]
    alone = factors[:3, idx, :][:, :, idx]
    args = (spin_sign, np, 2, 1e-8)
    a = cis_d._pair_terms(alone, gap[:2, :3], .65, b[:2, :3], *args)[0]
    ab = cis_d._pair_terms(factors, gap, .65, b, *args)[0]
    np.testing.assert_allclose(ab, a, atol=1e-13, rtol=0)


def test_restrictions():
    mol = gto.M(atom='O 0 0 0; H .1 .77 .58; H 0 -.74 .53', basis='sto3g', verbose=0)
    td = solve(mol, 'rhf', True)
    for opts in [dict(scaling=[1, 2, 3]), dict(scaling=[0, 1, 0, np.nan]),
                 dict(block_size=False), dict(denom_tol=-1), dict(denom_tol=100)]:
        with pytest.raises(ValueError):
            cis_d.analyze(td, auxbasis='def2-svp-ri', **opts)
    other = copy.copy(td)
    other.singlet = not td.singlet
    with pytest.raises(ValueError, match='residual'):
        cis_d.analyze(other)
    with pytest.raises(NotImplementedError, match='frozen'):
        other.frozen = 1
        cis_d.analyze(other)
    with pytest.raises(NotImplementedError, match='TDA'):
        cis_d.analyze(solve(mol, 'rhf', False))
    with pytest.raises(NotImplementedError, match='RHF'):
        cis_d.analyze(solve(mol, 'pbe', True, dense=True, level=0))
    other = copy.copy(td)
    other.converged = np.zeros_like(td.converged)
    with pytest.raises(ValueError, match='converged'):
        cis_d.analyze(other)
