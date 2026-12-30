"""QRO block rotations, the frozen-core boundary and independent responses."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf

from benchmarks.dlpno_open_gradient_check import GEOMETRY, TIGHT
from benchmarks.hfld_led import CASES, inputs
from benchmarks.hfld_qro import ARCHIVE, NAMES
from electrolites.dlpno import led
from electrolites.dlpno.ref_uhf import qro
from electrolites.dlpno.reference_cpu import CPUUDLPNO


def test_orca_orbitals_and_energy_ledger():
    cases = json.loads(ARCHIVE.read_text())
    assert set(cases) == set(NAMES)
    for name, record in cases.items():
        e = record['energy']
        assert abs(e['hf'] + e['dispersion'] - e['total']) < 1e-9
        assert abs(e['local_dipole'] + e['cross'] + e['weak'] - e['dispersion']) < 2e-9
        assert abs(e['weak'] - (record['ump2_pao']-record['ump2_pno'])) < 2e-10
        if name in ('heoh', 'henh2', 'hech2', 'water_oh_limit', 'water_oh_fixed'):
            q = record['qro']
            assert q['off_block_density'] < 1e-11
            for block, mode in [('domo', 'beta'), ('somo', 'average'), ('virtual', 'alpha')]:
                assert max(q[block][mode].values()) < 2e-9
            assert q['domo']['average']['off_diagonal'] > 1e-2
            assert q['virtual']['average']['off_diagonal'] > 1e-2
    triplet = cases['hech2']['qro']
    assert triplet['ns'] == 2
    assert triplet['somo']['alpha']['off_diagonal'] > 1e-4
    assert triplet['somo']['beta']['off_diagonal'] > 1e-4


def _model(na=4, nb=2):
    """Exactly degenerate natural occupations in a nonorthogonal AO basis."""
    rng = np.random.default_rng(2027)
    n = 7
    a = rng.normal(size=(n, n))
    s = a.T @ a + np.eye(n)
    c = np.linalg.solve(np.linalg.cholesky(s).T, np.linalg.qr(a)[0])
    dm = np.array([c[:, :no] @ c[:, :no].T for no in (na, nb)])
    f = rng.normal(size=(2, n, n))
    f += f.transpose(0, 2, 1)
    mf = SimpleNamespace(mol=SimpleNamespace(nelec=(na, nb)),
                         make_rdm1=lambda: dm, get_ovlp=lambda: s,
                         get_fock=lambda dm: f)
    return mf, s, f, dm


def _check_block(c, f):
    projected = c.T @ f @ c
    np.testing.assert_allclose(projected, np.diag(np.diag(projected)), rtol=0, atol=2e-12)
    assert np.all(np.diff(np.diag(projected)) >= -2e-12)


@pytest.mark.parametrize('na,nb', [(4, 2), (2, 2), (2, 0), (7, 7)])
def test_qro_rotates_whole_blocks(na, nb):
    mf, s, f, dm = _model(na, nb)
    if na == nb:
        f[1] = f[0]
    default = qro(mf)[0]
    np.testing.assert_array_equal(default, qro(mf, qro_fock='average')[0])
    c, nd, ns = qro(mf, qro_fock='spin_blocks')
    assert (nd, ns) == (nb, na-nb)
    fav = f.mean(axis=0)
    for block, op in [(slice(nb), f[1]), (slice(nb, na), fav), (slice(na, None), f[0])]:
        _check_block(c[:, block], op)
        _check_block(default[:, block], fav)
    np.testing.assert_allclose(c.T @ s @ c, np.eye(len(c)), rtol=0, atol=1e-13)
    for no, density in zip((na, nb), dm):
        np.testing.assert_allclose(c[:, :no] @ c[:, :no].T, density, rtol=0, atol=1e-13)
    if na == nb:
        np.testing.assert_array_equal(default, c)
    elif nb:
        assert np.linalg.norm(np.outer(c[:, 0], c[:, 0])
                              - np.outer(default[:, 0], default[:, 0])) > 1e-4


def test_degenerate_fock_and_occupation_boundaries():
    mf, s, f, dm = _model()
    f[:] = s
    c, _, _ = qro(mf, qro_fock='spin_blocks')
    for no, density in zip(mf.mol.nelec, dm):
        np.testing.assert_allclose(c[:, :no] @ c[:, :no].T, density, rtol=0, atol=1e-13)
    # A beta spin in an orthogonal orbital leaves only one DOMO and
    # four unit occupations, so there is no distinguished second DOMO.
    dm[1] = c[:, [0, 5]] @ c[:, [0, 5]].T
    with pytest.raises(ValueError, match='occupation gap'):
        qro(mf, qro_fock='spin_blocks')
    dm[1] *= 0.
    with pytest.raises(ValueError, match='electron counts'):
        qro(mf, qro_fock='spin_blocks')


def test_invalid_qro_requests():
    mf, _, _, dm = _model()
    for value in ('beta', None, True, np.array(['spin_blocks'])):
        with pytest.raises(ValueError, match='qro_fock'):
            qro(mf, qro_fock=value)
        with pytest.raises(ValueError, match='qro_fock'):
            CPUUDLPNO(mf, reference='qro', qro_fock=value)
    with pytest.raises(ValueError, match='reference'):
        CPUUDLPNO(mf, reference='rohf', qro_fock='spin_blocks')
    mf.make_rdm1 = lambda: dm[0]
    with pytest.raises(ValueError, match='unrestricted'):
        qro(mf, qro_fock='spin_blocks')


def test_frozen_he_oh_singles_and_qro_determinant():
    mf, groups, opts = inputs('heoh')
    opts.update(localizer='boys', ensure_minimum=True)
    results = []
    for mode in ('average', 'spin_blocks'):
        s = CPUUDLPNO(mf, fragments=groups, triples=None, reference='qro', qro_fock=mode, **opts)
        s.fragment_plan.restrict_doubles(strong_model='pair_domain')
        s.kernel()
        with mf.mol.with_common_orig(mf.mol.atom_coords().mean(axis=0)):
            x = led._strong(s, mf.mol.intor_symmetric('int1e_r', comp=3))
        ld = x.dispersion.sum() + s.fragment_plan.weak_dispersion.sum()
        assert s.qro_fock == mode and s.ncore == 1
        assert abs(s.e['lccsd']-x.pairs[0, 1]-x.singles.sum()) < 2e-10
        assert abs(ld-CASES['heoh']['dispersion']) < 2e-8
        results.append((s.e_ref, x.singles.sum()-CASES['heoh']['singles']))
    assert abs(results[0][0]-results[1][0]) < 1e-11
    assert 1.2e-6 < results[0][1] < 1.3e-6
    assert abs(results[1][1]) < 3e-8


def _ccsd(dz, qro_fock='spin_blocks'):
    mol = gto.M(atom=GEOMETRY, spin=1, charge=1, basis='sto-3g', verbose=0)
    coords = mol.atom_coords()
    coords[1, 2] += dz
    mol.set_geom_(coords, unit='Bohr')
    mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=150)
    assert mf.converged
    d = CPUUDLPNO(mf, reference='qro', qro_fock=qro_fock, triples=None, **TIGHT)
    d.kernel()
    return d


def test_spin_block_core_response():
    """The core/valence response uses F_beta of the parent UHF solution."""
    base = _ccsd(0.)
    assert base.ncore == 1
    assert abs(base.e['tot']-_ccsd(0., 'average').e['tot']) > 1e-10
    g = base.nuc_grad_method().kernel()
    assert np.max(abs(g.sum(axis=0))) < 1e-9
    differences = []
    for h in (2e-4, 1e-4):
        plus, minus = _ccsd(h), _ccsd(-h)
        for d in (plus, minus):
            assert d.pl.pairs == base.pl.pairs
            np.testing.assert_array_equal(d.strong, base.strong)
            assert [x.shape for x in d.Xpno] == [x.shape for x in base.Xpno]
        differences.append((plus.e['tot']-minus.e['tot'])/(2*h))
    assert abs((4*differences[1]-differences[0])/3-g[1, 2]) < 1e-8
