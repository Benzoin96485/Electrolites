"""Iterative quadruples through independent operators, powers and limits."""

from copy import copy
import json

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pyscf import cc, df, fci, gto, lib, scf
from scipy.linalg import block_diag

try:
    import numba  # noqa: F401
except ImportError:
    pytest.skip('CCSDTQ requires numba', allow_module_level=True)

from benchmarks import ccsdtq_orca as oracle
from benchmarks import ccsdtq_orca_residuals as diagnostic
from benchmarks.ccsdtq_reference import Reference
from electrolites import ccsdtq
from electrolites._ccsdtq_space import Layout
from electrolites.ccsdtq import CCSDTQ


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    with lib.with_omp_threads(1):
        yield


def _solve(mf, frozen=None, **kwargs):
    calc = CCSDTQ(mf, frozen, **kwargs)
    calc.conv_tol, calc.conv_tol_residual = 1e-12, 1e-10
    calc.run()
    assert calc.converged and np.isfinite(calc.e_tot)
    e, r = calc.residual()
    assert e == pytest.approx(calc.e_corr, abs=1e-13)
    assert_allclose(np.linalg.norm(r), calc.residual_norm, atol=1e-14, rtol=0)
    return calc


@pytest.mark.parametrize('name', ['h4', 'h6', 'h6_plus', 'nh2', 'ch2', 'water', 'nh2_all', 'h8'])
def test_independent_action_and_fci(name):
    mf = oracle.reference(name)
    nf = oracle.CASES[name][3]
    calc = _solve(mf, nf)
    ref = Reference(mf, nf)
    f, high = ref.project(calc.amplitudes)
    assert_allclose(f[0], calc.e_corr, atol=3e-13, rtol=0)
    assert np.linalg.norm(f[1:]) < 1.1e-10
    # The CC result is FCI only when no higher rank is possible.
    plan = calc.estimate()
    diff = abs(ref.fci() - calc.e_tot)
    if plan.fci_size == plan.amplitudes + 1:
        assert diff < 2e-10 and high == 0.0
    else:
        assert diff > 2e-9 and high > 1e-6
    # Check arbitrary amplitudes, including genuinely populated quadruples.
    v = np.random.default_rng(842).normal(scale=0.012, size=len(calc.amplitudes))
    trial = calc.amplitudes + v
    u, _ = ref.project(trial)
    e, r = calc.residual(trial)
    assert_allclose(np.r_[e, r], u, atol=3e-13, rtol=0)
    if name == 'h8':
        assert plan.by_rank == (1, 32, 328, 1184, 1810, 1184, 328)
        assert plan.ket_size == 4867 and plan.fci_size == 4900
        assert np.linalg.norm(ref.project(trial, cut=4)[0] - u) > 1e-6
        assert np.linalg.norm(ref.project(trial, cut=5)[0] - u) > 1e-6
        assert_allclose(ref.project(trial, cut=6)[0], u, atol=3e-13, rtol=0)
        for ka in range(5):
            kb = 4 - ka
            block = calc.block(ka, kb)
            assert block.shape == (len(calc.strings(0, ka)), len(calc.strings(1, kb)))
            assert np.linalg.norm(block) > 1e-11


def test_factored_full_ci_reference():
    ref = Reference(oracle.reference('h8'))
    t = np.random.default_rng(83).normal(scale=0.01, size=len(ref.indices) - 1)
    direct, high = ref.project(t)
    ref.explicit_limit = 0
    factored, outside = ref.project(t)
    assert_allclose(direct, factored, atol=1e-13, rtol=0)
    assert_allclose(high, outside, atol=1e-13, rtol=0)


@pytest.mark.parametrize('name', ['h6_plus', 'nh2', 'nh2_all', 'ch2'])
def test_rohf_with_nonzero_spin_fov(name):
    mf = scf.ROHF(oracle.molecule(name)).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    nf = oracle.CASES[name][3]
    calc = _solve(mf, nf)
    ref = Reference(mf, nf)
    for f, o in zip(ref.fock, ref.nelec):
        assert np.max(abs(f[:o, o:])) > 1e-2
    assert calc.reference == 'ROHF'
    projected, high = ref.project(calc.amplitudes)
    assert_allclose(projected[0], calc.e_corr, atol=1e-13, rtol=0)
    assert np.linalg.norm(projected[1:]) < 1.1e-10
    if name == 'ch2':
        assert high == 0
        assert_allclose(calc.e_tot, ref.fci(), atol=1e-10, rtol=0)
    else:
        assert high > 1e-6
    with pytest.raises(ValueError, match='ROHF'):
        CCSDTQ(mf, frozen=[0]).estimate()


@pytest.mark.parametrize('name', ['water', 'nh2'])
def test_noncontiguous_occupation(name):
    mf = oracle.reference(name)
    e = _solve(mf, frozen=1).e_tot
    # Permute through the occupied-virtual boundary, preserving the order
    # of all occupied orbitals within their spin.
    perm = [6, 0, 1, 2, 3, 4, 5]
    mf.mo_coeff = mf.mo_coeff[..., perm]
    mf.mo_occ = mf.mo_occ[..., perm]
    mf.mo_energy = mf.mo_energy[..., perm]
    calc = _solve(mf, frozen=1)
    assert all(1 not in i for i in calc.active_indices)
    assert_allclose(calc.e_tot, e, atol=1e-11, rtol=0)


@pytest.mark.parametrize('name', ['h6', 'h6_plus', 'nh2_all'])
def test_exact_differential_and_newton(name):
    mf = oracle.reference(name)
    calc = CCSDTQ(mf)
    rng = np.random.default_rng(803)
    t, x = rng.normal(scale=0.017, size=(2, calc.estimate().amplitudes))
    de, dr = calc.jacobian_action(x, t)

    # The connected two-body similarity transform has polynomial degree
    # at most four. This projection is exact for a unit displacement.
    def value(a):
        e, r = calc.residual(t + a * x)
        return np.r_[e, r]

    expected = (value(-2) - 8 * value(-1) + 8 * value(1) - value(2)) / 12
    assert_allclose(np.r_[de, dr], expected, atol=8e-14, rtol=0)
    ref = Reference(mf)
    y = [ref.project(t + a * x)[0] for a in (-2, -1, 1, 2)]
    assert_allclose(np.r_[de, dr], (y[0] - 8 * y[1] + 8 * y[2] - y[3]) / 12, atol=8e-14, rtol=0)
    calc.newton_after = 0
    calc.conv_tol, calc.conv_tol_residual = 1e-13, 1e-12
    calc.run()
    assert calc.converged and any(row.update == 'newton' for row in calc.history)
    assert_allclose(calc.e_tot, _solve(mf).e_tot, atol=1e-10, rtol=0)


@pytest.mark.parametrize('name', ['h6', 'nh2'])
def test_orbital_invariance(name):
    mf = oracle.reference(name)
    nf = oracle.CASES[name][3]
    calc = _solve(mf, nf)
    e = calc.e_tot
    original = calc.amplitudes.copy()
    rng = np.random.default_rng(18)

    def rotate(c, o):
        no = np.count_nonzero(o)

        def q(k):
            return np.linalg.qr(rng.normal(size=(k, k)))[0]

        return c @ block_diag(np.eye(nf), q(no - nf), q(c.shape[1] - no))

    if calc.restricted:
        mf.mo_coeff = rotate(mf.mo_coeff, mf.mo_occ)
    else:
        mf.mo_coeff = np.array([rotate(*pair) for pair in zip(mf.mo_coeff, mf.mo_occ)])
    calc.run()
    assert calc.converged
    assert_allclose(calc.e_tot, e, atol=5e-10, rtol=0)
    assert np.linalg.norm(calc.amplitudes - original) > 1e-3
    f, _ = Reference(mf, nf).project(calc.amplitudes)
    assert np.linalg.norm(f[1:]) < 2e-10


def test_perturbation_coefficients():
    mf = oracle.reference('h6')
    ref = Reference(mf)
    t, q, exact = (ref.series(k) for k in (3, 4, None))
    assert_allclose(t[:5], q[:5], atol=1e-14, rtol=0)
    assert_allclose(q[:7], exact[:7], atol=1e-14, rtol=0)
    assert abs(t[5] - q[5]) > 1e-6 and abs(q[7] - exact[7]) > 1e-9
    # At weak coupling the converged nonlinear solution approaches the
    # independently generated Taylor polynomial.
    lam = 0.075
    calc = CCSDTQ(mf, coupling=lam)
    calc.newton_after = 0
    calc.conv_tol, calc.conv_tol_residual = 1e-14, 1e-13
    calc.run()
    assert calc.converged
    assert_allclose(calc.e_corr, np.polynomial.polynomial.polyval(lam, q), atol=3e-12, rtol=0)
    zero = _solve(mf, coupling=0)
    assert abs(zero.e_corr) < 1e-17


def test_size_consistency():
    m = oracle.molecule('h4')
    coords = m.atom_coords()
    dimer = np.vstack([coords, coords + [0.0, 0.0, 1500.0]])
    d = gto.M(atom=list(zip('H' * 8, dimer)), unit='Bohr', basis='sto-3g', verbose=0)
    a, b = (_solve(scf.RHF(x).run(conv_tol=1e-13, conv_tol_grad=1e-9)) for x in (m, d))
    assert abs(b.e_corr - 2 * a.e_corr) < 1e-10


def test_distinct_masks():
    # Three active electrons and only two excitable holes. The two
    # spins have different numbers of retained occupied and virtual MOs.
    mf = oracle.reference('h6_plus')
    frozen = ([0, 4, 5], [1, 5])
    calc = _solve(mf, frozen)
    assert calc.estimate().nocc == (2, 1)
    assert calc.estimate().nmo == (3, 4)
    ref = cc.UCCSD(mf, frozen=frozen).run(conv_tol=1e-12, conv_tol_normt=1e-10)
    assert ref.converged
    assert_allclose(calc.e_corr, ref.e_corr, atol=2e-10, rtol=0)


@pytest.mark.parametrize('u', [False, True])
@pytest.mark.parametrize('aux', ['auto', 'cc-pvdz-ri'])
def test_two_electron_fit(u, aux):
    m = gto.M(atom='He 0 0 0; H 0 .2 .92', charge=1, basis='6-31g', verbose=0)
    mf = (scf.UHF if u else scf.RHF)(m)
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)
    calc = _solve(mf, auxbasis=aux)
    # CCSD.density_fit(None) resets the auxiliary basis to the SCF default.
    fit = df.make_auxbasis(m, mp2fit=True) if aux == 'auto' else aux
    ref = cc.CCSD(mf).density_fit(auxbasis=fit)
    ref.run(conv_tol=1e-12, conv_tol_normt=1e-10)
    assert ref.converged
    assert_allclose(calc.e_corr, ref.e_corr, atol=5e-10, rtol=0)


@pytest.mark.parametrize('name', ['h6', 'nh2'])
@pytest.mark.parametrize('fit_scf', [False, True])
def test_fitted_hamiltonian(name, fit_scf):
    mf = oracle.reference(name)
    if fit_scf:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
        mf.run(conv_tol=1e-13, conv_tol_grad=1e-9)
    nf = oracle.CASES[name][3]
    calc = _solve(mf, nf, auxbasis='cc-pvdz-ri')
    ref = Reference(mf, nf, auxbasis='cc-pvdz-ri')
    f, high = ref.project(calc.amplitudes)
    assert_allclose(f[0], calc.e_corr, atol=2e-12, rtol=0)
    assert np.linalg.norm(f[1:]) < 1.1e-10 and high > 1e-6
    t = np.random.default_rng(92).normal(scale=0.01, size=len(calc.amplitudes))
    f, _ = ref.project(t)
    e, r = calc.residual(t)
    assert_allclose(np.r_[e, r], f, atol=2e-12, rtol=0)


def test_fully_polarized():
    mol = gto.M(atom=oracle.H4, spin=4, basis='6-31g', unit='Bohr', verbose=0)
    mf = scf.UHF(mol).run(conv_tol=1e-13, conv_tol_grad=1e-9)
    calc = _solve(mf)
    assert calc.block(4, 0).shape == (1, 1)
    e, _ = fci.FCI(mf).kernel()
    assert_allclose(calc.e_tot, e, atol=1e-10, rtol=0)


@pytest.mark.parametrize('module', ['rccsdtq', 'rccsdtq_highm'])
def test_independent_restricted_solver(module):
    solver = pytest.importorskip('pyscf.cc.' + module)
    mf = oracle.reference('h6')
    ref = solver.RCCSDTQ(mf)
    ref.conv_tol, ref.conv_tol_normt, ref.max_cycle = 1e-12, 1e-10, 150
    ref.kernel()
    assert ref.converged
    for reference in (mf, mf.to_uhf()):
        calc = _solve(reference)
        assert_allclose(calc.e_corr, ref.e_corr, atol=1e-10, rtol=0)


def test_stopped_iteration_and_restart():
    mf = oracle.reference('h6_plus')
    calc = CCSDTQ(mf)
    calc.max_cycle = 2
    e, t = calc.kernel()
    assert not calc.converged and calc.cycles == 2
    er, r = calc.residual()
    assert_allclose([er, np.linalg.norm(r)], [e, calc.residual_norm], atol=1e-13, rtol=0)
    calc.max_cycle = 80
    calc.damping = 0.8
    calc.level_shift = 0.15
    calc.newton_after = 6
    calc.run(initial=t)
    assert calc.converged
    assert_allclose(calc.e_tot, _solve(mf).e_tot, atol=2e-10, rtol=0)
    t = calc.amplitudes.copy()
    calc.run(initial=t)
    assert calc.converged and calc.cycles <= 3


def test_jacobi_and_rebuild():
    mf = oracle.reference('h4')
    calc = CCSDTQ(mf)
    calc.diis_space = 0
    calc.newton_after = None
    calc.max_cycle = 200
    calc.run()
    assert calc.converged
    assert all(row.update == 'jacobi' for row in calc.history[:-1])
    assert_allclose(calc.e_tot, _solve(mf).e_tot, atol=1e-10, rtol=0)
    t = calc.amplitudes.copy()
    calc.coupling = 0.0
    calc.run()
    assert calc.converged and abs(calc.e_corr) < 1e-17
    calc.coupling = 1.0
    calc.frozen = 1
    with pytest.raises(ValueError, match='packed'):
        calc.run(initial=t)
    assert calc.e_tot is None and not calc.converged


def test_preflight(monkeypatch):
    space = Layout((4, 4), (23, 23))
    plan = space.estimate(24, None, 8, 12, True)
    assert plan.ket_size == 33340897 and plan.amplitudes == 1821264
    assert plan.fci_size == 78411025
    assert 250 < plan.links_mb < 260 and plan.device_mb < 2000
    n2 = Layout((5, 5), (26, 26)).estimate(28, None, 8, 12, True, shared=True)
    assert n2.fci_size > 2**32 and n2.ket_size == 376779124
    assert n2.amplitudes == 7745885 and 9000 < n2.device_mb < 9500
    with pytest.raises(MemoryError, match='32-bit'):
        Layout((10, 10), (40, 40))
    with pytest.raises(MemoryError, match='one-spin links'):
        Layout((6, 0), (40, 40))
    with pytest.raises(ValueError, match='62'):
        Layout((3, 3), (63, 63))
    calc = CCSDTQ(oracle.reference('h6'))
    calc.max_memory = 0.0001
    monkeypatch.setattr(ccsdtq, '_integrals', lambda *args: pytest.fail('late admission check'))
    with pytest.raises(MemoryError, match='max_memory'):
        calc.run()


def test_reference_gap_and_reduced_budget(monkeypatch):
    mf = oracle.reference('h4')
    calc = CCSDTQ(mf).build()
    calc.max_memory = 0.001
    with pytest.raises(MemoryError, match='max_memory'):
        calc.residual()
    monkeypatch.setattr(mf, 'get_fock', lambda **kw: np.zeros_like(mf.get_ovlp()))
    with pytest.raises(ValueError, match='gap'):
        CCSDTQ(mf).build()


@pytest.mark.parametrize('frozen', [True, -1, 4, [6], [0, 0], [0, -1], [0.7], [True], [0, 1, 2]])
def test_invalid_frozen(frozen):
    with pytest.raises(ValueError):
        CCSDTQ(oracle.reference('h6'), frozen).estimate()


def test_reference_and_controls():
    mf = oracle.reference('h6')
    with pytest.raises(ValueError, match='converge'):
        CCSDTQ(scf.RHF(mf.mol))
    with pytest.raises(ValueError, match='Hartree-Fock'):
        CCSDTQ(mf.mol.RKS(xc='pbe'))
    bad = copy(mf)
    bad.mo_coeff = mf.mo_coeff.astype(complex)
    with pytest.raises(ValueError, match='real orbitals'):
        CCSDTQ(bad)
    with pytest.raises(ValueError, match='device'):
        CCSDTQ(mf, device='other')
    bad = copy(mf)
    bad.mo_coeff = mf.mo_coeff.copy()
    bad.mo_coeff[:, 1] *= 1.01
    with pytest.raises(ValueError, match='orthonormal'):
        CCSDTQ(bad).build()
    for name, value in [
        ('level_shift', -1),
        ('damping', 1.1),
        ('conv_tol', 0),
        ('conv_tol_residual', np.nan),
        ('newton_after', -1),
        ('newton_space', 0),
        ('diis_space', -0.1),
        ('max_cycle', False),
    ]:
        calc = CCSDTQ(mf)
        setattr(calc, name, value)
        with pytest.raises(ValueError, match=name):
            calc.estimate()
    calc = CCSDTQ(mf)
    with pytest.raises(ValueError, match='packed'):
        calc.run(initial=np.ones(2))
    with pytest.raises(ValueError, match='packed'):
        calc.jacobian_action(None)
    with pytest.raises(RuntimeError, match='run'):
        calc.block(1, 0)
    calc.run()
    with pytest.raises(ValueError, match='block'):
        calc.block(4, 0)
    with pytest.raises(ValueError, match='rank'):
        calc.strings(0, 5)


def test_orca_numerical_record_guard(tmp_path):
    path = tmp_path / 'synthetic.tmp'
    shape = (2, 2, 3)
    header = np.array([87119, 2, len(shape), *shape], '<i8')
    cube = np.arange(24, dtype='<f8').reshape(2, *shape)
    data = np.column_stack((np.tile(header.view('<f8'), (2, 1)), cube.reshape(2, -1)))
    data.tofile(path)
    assert_allclose(diagnostic._read(path, 2, shape), cube, atol=0, rtol=0)
    with pytest.raises(ValueError, match='dimensions'):
        diagnostic._read(path, 2, tuple(reversed(shape)))
    data[1, -1] = np.nan
    data.tofile(path)
    with pytest.raises(ValueError, match='nonfinite'):
        diagnostic._read(path, 2, shape)
    data.ravel()[:-1].tofile(path)
    with pytest.raises(ValueError, match='incomplete'):
        diagnostic._read(path, 2, shape)


def test_virtual_antisymmetrizer():
    # Antisymmetrized outer products are the corresponding minors.
    rng = np.random.default_rng(385)
    v = rng.normal(size=(4, 5))
    raw = np.einsum('a,b,c,d->abcd', *v)
    q = diagnostic._project(raw[None], 4)[0]
    for key in np.ndindex(q.shape):
        assert_allclose(q[key], np.linalg.det(v[:, key]) / 24, atol=1e-14, rtol=0)
    mixed = rng.normal(size=(3, 4, 4, 5, 5))
    ab = diagnostic._project(mixed, 2)
    assert_allclose(ab, -ab.swapaxes(1, 2), atol=1e-14, rtol=0)
    assert_allclose(ab, -ab.swapaxes(3, 4), atol=1e-14, rtol=0)
    assert_allclose(ab, diagnostic._project(ab, 2), atol=1e-14, rtol=0)


def test_orca_residual_samples():
    samples = json.loads(oracle.DATA.with_name('ccsdtq_orca7_residuals.json').read_text())
    for case, start in [('nh2_631g', 68), ('water_631g', 38)]:
        run = samples[case]
        assert run['input'] == oracle.orca_input(case, strict=True)
        assert max(d['c_error'] for d in run['layout'].values()) < 4e-6
        if case == 'nh2_631g':
            assert min(run['layout'][str(i)]['f_error'] for i in (25, 26, 30, 31, 32)) > 1.6
            assert run['trace']['82'][2] > 1e4 * run['trace']['40'][2]
            assert run['trace_diis8']['25'][2] > 1e3 * run['trace_diis8']['26'][2]
        block = run['layout']['29']
        assert block['rows'] == 1 and block['axes'] == [8, 8, 8, 8]
        assert [r['iteration'] for r in run['records']] == list(range(start, start + 5))
        for row in run['records']:
            assert row['block'] == 29 and row['row'] == 0
            assert row['repeated'] and len(set(row['virtual'])) < 4
            assert tuple(row['virtual']) == np.unravel_index(row['flat'], block['axes'])
            assert tuple(row['virtual'][::-1]) == np.unravel_index(
                row['flat'], block['axes'], order='F'
            )
            assert_allclose(row['raw'], row['printed'], atol=0, rtol=5.01e-6)
            assert row['raw'] == abs(row['signed_value'])
            assert row['projected'] < row['raw'] / 10
            assert row['amplitude_defect'] < 0.02 * row['amplitude_max']
            assert row['printed'] == run['trace'][str(row['iteration'])][2]


def test_orca_extraction_guards():
    # Synthetic successful exit with a residual below STol and a larger dE.
    log = """Program Version 7.0.0
SCF CONVERGED AFTER 9 CYCLES
Last Orbital Gradient ... 1.0e-10
Total Energy : -2.12345678900 Eh
0 (Full Canonical)
Internal orbitals alpha: 0 ... 1
Internal orbitals beta: 0 ... 1
Virtual orbitals alpha: 2 ... 3
Virtual orbitals beta: 2 ... 3
Convergence tolerance (max. residuum) ... 1.000e-10
Maximum depth of DIIS extrapolation ... 5
UHF CCSDTQ Iterations
  17   -0.055000000  -1.2345e-10   3.45678e-11   0.25
Calculation CONVERGED in 17 iterations
UHF CCSDTQ Energy
E(CORR) ... -0.055000000
FINAL SINGLE POINT ENERGY -2.178456789000
ORCA TERMINATED NORMALLY"""
    out = oracle._read(log, 'h4', 'CCSDTQ')
    assert out['delta_energy'] == -1.2345e-10
    assert out['max_residual'] == 3.45678e-11
    for before, after in [
        ('ORCA TERMINATED NORMALLY', ''),
        ('Calculation CONVERGED in', ''),
        ('17 iterations', '18 iterations'),
        ('Virtual orbitals beta: 2', 'Virtual orbitals beta: 3'),
        ('3.45678e-11', '3.45678e-9'),
        ('1.000e-10', '1.000e-6'),
        ('extrapolation ... 5', 'extrapolation ... 8'),
        ('-2.178456789000', '-2.178456780000'),
    ]:
        with pytest.raises(ValueError):
            oracle._read(log.replace(before, after), 'h4', 'CCSDTQ')


def test_orca_archive(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('the native solver must not delegate the equations')

    monkeypatch.setattr(cc, 'CCSD', forbidden)
    monkeypatch.setattr(fci.direct_uhf, 'contract_2e', forbidden)
    monkeypatch.setattr(fci.direct_spin1, 'kernel', forbidden)
    data = json.loads(oracle.DATA.read_text())
    assert data['program'] == 'ORCA 7.0.0 UHF AUTOCI'
    assert set(data['cases']) == set(oracle.CASES)
    samples = json.loads(oracle.DATA.with_name('ccsdtq_orca7_residuals.json').read_text())
    for name, run in samples.items():
        q = data['cases'][name]['CCSDTQ']
        corr, delta, rmax = run['trace'][str(q['iterations'])]
        assert abs(corr - (q['total'] - q['hf'])) < 5.1e-10
        assert (delta, rmax) == (q['delta_energy'], q['max_residual'])
    for name, entry in data['cases'].items():
        for method in oracle.METHODS:
            tol = oracle.tolerance(name, method)
            assert entry[method]['threshold'] == tol
            assert entry[method]['max_diis'] == 5
            assert np.isfinite(entry[method]['delta_energy'])
            assert entry[method]['max_residual'] <= tol * 1.001
        if entry['basis'] != 'sto-3g':
            continue
        mf = oracle.reference(name, unrestricted=True)
        calc = _solve(mf, entry['frozen'])
        assert_allclose(calc.e_tot, entry['CCSDTQ']['total'], atol=5e-10, rtol=0)
        assert_allclose(mf.e_tot, entry['CCSDTQ']['hf'], atol=5e-10, rtol=0)
