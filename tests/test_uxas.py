"""Independent checks of coupled spin windows and unrestricted CIS moments."""
from copy import copy

import numpy as np
import pytest
from pyscf import fci, gto, scf, tdscf

from benchmarks.uxas import CASES, build_reference, calculate, deviations
from electrolites import ops, xas


@pytest.fixture(scope='module')
def trimer():
    mol = gto.M(atom='H 0 0 0; H .75 .02 0; H .95 1.6 .16', basis='sto-3g', spin=1, verbose=0)
    return scf.UHF(mol).run(conv_tol=1e-12, conv_tol_grad=1e-10)


def _roots(mf, tda=True):
    td = mf.TDA() if tda else mf.TDHF()
    return td.set(nstates=4, conv_tol=1e-10, lindep=1e-18).run()


def _determinants(td):
    # Three electrons in three orbitals. Build signed excitations in
    # the full determinant basis independently for each spin.
    ref = np.zeros((3, 3))
    ref[0, 0] = 1.
    states = [ref]
    for (a, b), _ in td.xy:
        ci = np.zeros_like(ref)
        for i, v in np.ndindex(a.shape):
            hole = fci.addons.des_a(ref, 3, (2, 1), i)
            ci += a[i, v]*fci.addons.cre_a(hole, 3, (1, 1), v+2)
        for i, v in np.ndindex(b.shape):
            hole = fci.addons.des_b(ref, 3, (2, 1), i)
            ci += b[i, v]*fci.addons.cre_b(hole, 3, (2, 0), v+1)
        states.append(ci)
    return states


def test_determinant_moments_and_spin(trimer):
    td = _roots(trimer)
    c, s, mol = trimer.mo_coeff, trimer.get_ovlp(), td.mol
    states = _determinants(td)
    point = [.3, -.7, .6]
    r = ops.analyze(td, origin=point)
    t = ops.transient(td, 'all', origin=point, multipoles=True, semiclassical=True)
    expected = [fci.spin_op.spin_square(ci, 3, mol.nelec, c, s)[0] for ci in states]
    np.testing.assert_allclose(np.r_[r['reference_s2'], r['s2']], expected, rtol=0, atol=2e-12)
    assert t['singlet'] is None and len(t['energy']) == 6
    np.testing.assert_allclose(t['spin_overlap'].sum(axis=1), 0., atol=1e-12)
    assert abs(t['spin_overlap']).max() > .2
    with mol.with_common_orig(point):
        operators = dict(dipole=mol.intor_symmetric('int1e_r', comp=3),
                         velocity=-mol.intor('int1e_ipovlp', comp=3),
                         angular_momentum=mol.intor('int1e_cg_irxp', comp=3, hermi=2))
    for data, pairs in [(r, [(0, j) for j in range(1, 5)]), (t, zip(t['initial'], t['final']))]:
        for k, (i, j) in enumerate(pairs):
            dm = fci.direct_spin1.trans_rdm1s(states[i], states[j], 3, mol.nelec)
            ao = sum(u @ d @ u.T for u, d in zip(c, dm))
            assert abs(np.einsum('ij,ji->', s, ao)) < 1e-12
            for key, op in operators.items():
                np.testing.assert_allclose(data[key][k], np.einsum('xij,ji->x', op, ao),
                                           rtol=0, atol=1e-11)
    shifted = ops.transient(td, 'all', origin=[2., -3., .7], multipoles=True)
    for key in ('dipole', 'velocity', 'f_length', 'f_second_velocity', 'R_velocity'):
        np.testing.assert_allclose(shifted[key], t[key], rtol=0, atol=1e-11)
    one = ops.transient(td, 2)
    for key in ('dipole', 'velocity', 'spin_overlap'):
        np.testing.assert_allclose(one[key], t[key][t['initial'] == 2], rtol=0, atol=1e-11)


@pytest.mark.parametrize('tda', [True, False])
def test_all_orbitals(trimer, tda):
    td = _roots(trimer, tda)
    r = ops.analyze(td, semiclassical=True)
    for gauge in ('length', 'velocity'):
        np.testing.assert_allclose(r['f_'+gauge], td.oscillator_strength(gauge=gauge),
                                   atol=1e-11, rtol=0)
    fresh = (trimer.TDA() if tda else trimer.TDHF()).set(nstates=4, conv_tol=1e-10)
    a = xas.analyze(fresh, ((0, -1, -1, -1),)*2, multipoles=True, semiclassical=True)
    assert a['orbwin'] == ((0, 1, 2, 2), (0, 0, 1, 2)) and fresh.xy is None
    assert ('s2' in r) == tda
    for key in ('energy', 'f_length', 'f_velocity', 'f_semiclassical',
                'spin_weight', 'f_second_velocity', 'R_length', 'R_velocity'):
        np.testing.assert_allclose(a[key], r[key], rtol=0, atol=1e-11)
    np.testing.assert_allclose(r['spin_weight'].sum(axis=1), 1., atol=1e-12)
    if not tda:
        with pytest.raises(NotImplementedError, match='CIS/TDA'):
            ops.transient(td)


@pytest.mark.parametrize('tda', [True, False])
def test_asymmetric_windows(tda):
    case = CASES['hco-uhf-tda-partial']
    mf = build_reference(case)
    td = (mf.TDA() if tda else mf.TDHF()).set(nstates=5, conv_tol=1e-10)
    r = xas.analyze(td, case['window'])
    # Assemble the full coupled A and B independently, then select rows
    # and columns with different numbers of holes and particles per spin.
    slots, sizes = [], []
    for no, (i, j, p, q) in zip(mf.mol.nelec, case['window']):
        nv = mf.mol.nao-no
        slots.append(np.arange(no*nv).reshape(no, nv)[i:j+1, p-no:q-no+1].ravel()+sum(sizes))
        sizes.append(no*nv)
    idx = np.concatenate(slots)
    blocks = []
    for aa, ab, bb in tdscf.uhf.get_ab(mf):
        cross = ab.reshape(sizes)
        mat = np.block([[aa.reshape(sizes[0], -1), cross], [cross.T, bb.reshape(sizes[1], -1)]])
        blocks.append(mat[np.ix_(idx, idx)])
    a, b = blocks
    if tda:
        b *= 0.
    w, z = np.linalg.eig(np.block([[a, b], [-b, -a]]))
    keep = np.argsort(w)[len(idx):len(idx)+5]
    np.testing.assert_allclose(r['energy'], w[keep], rtol=0, atol=1e-10)
    xy = []
    for column in z[:, keep].T:
        x, y = np.split(column, 2)
        full = np.zeros((2, sum(sizes)))
        full[:, idx] = np.array([x, y])/np.sqrt(x@x-y@y)
        xy.append(tuple(tuple(v.reshape(n, -1) for n, v in zip(mf.mol.nelec, np.split(row, sizes[0:1])))
                        for row in full))
    td.e, td.xy = w[keep], xy
    for gauge in ('length', 'velocity'):
        np.testing.assert_allclose(r['f_'+gauge], td.oscillator_strength(gauge=gauge),
                                   atol=1e-10, rtol=0)
    assert [v.shape for v in r['donor_weight']] == [(5, 2), (5, 1)]


@pytest.mark.parametrize('tda', [True, False])
def test_complete_localized_shell(tda):
    case = CASES['peroxide-uhf-tda-both']
    mf = build_reference(case)
    c = mf.mo_coeff.copy()
    td = (mf.TDA() if tda else mf.TDHF()).set(nstates=5, conv_tol=1e-10)
    localized = xas.analyze(td, case['window'], xasloc=case['xasloc'])
    assert localized['core_fock'] == 'projected' and td.xy is None
    np.testing.assert_array_equal(c, mf.mo_coeff)
    canonical = xas.analyze(td, case['window'])
    for key in ('energy', 'f_length', 'f_velocity', 'spin_weight') + (('s2',) if tda else ()):
        np.testing.assert_allclose(localized[key], canonical[key], rtol=0, atol=1e-9)
    for s in (0, 1):
        u = localized['core_rotation'][s]
        np.testing.assert_allclose(u.T @ u, np.eye(2), atol=1e-12)
        assert abs(u[0, 1]) > .6
        np.testing.assert_array_equal(localized['core_atoms'][s], [0, 1])


@pytest.mark.parametrize('tda', [True, False])
def test_restricted_limit(tda):
    mol = gto.M(atom='O 0 0 0; H .02 .81 .61; H -.04 -.79 .63', basis='sto-3g', verbose=0)
    rhf = scf.RHF(mol).run(conv_tol=1e-12)
    uhf = rhf.to_uhf()
    w = (0, 0, -1, -1)
    r = xas.analyze((rhf.TDA() if tda else rhf.TDHF()).set(nstates=2), w)
    u = xas.analyze((uhf.TDA() if tda else uhf.TDHF()).set(nstates=4), (w, w))
    bright = np.flatnonzero(u['f_length'] > 1e-10)
    dark = np.flatnonzero(u['f_length'] <= 1e-10)
    assert len(bright) == len(dark) == 2
    for key in ('energy', 'f_length', 'f_velocity'):
        np.testing.assert_allclose(r[key], u[key][bright], atol=1e-10, rtol=0)
    assert max(u['f_velocity'][dark]) < 1e-18
    if tda:
        np.testing.assert_allclose(u['s2'][bright], 0., atol=1e-11)
        np.testing.assert_allclose(u['s2'][dark], 2., atol=1e-11)


@pytest.mark.parametrize('name', [
    'nh2-uhf-tda-core', 'ch2-pbe-td-core', 'hco-uhf-tda-partial',
    'hco-pbe0-td-partial', 'no2-pbe0-tda-loc1', 'peroxide-uhf-td-both',
    'ch2-uhf-tda-valence', 'hco-uhf-tda-core',
])
def test_orca(name):
    case = CASES[name]
    r = calculate(build_reference(case), case)
    err = deviations(r, case)
    assert err['energy'] < 5e-6
    assert max(err['f_length'], err['f_velocity']) < 5e-6
    assert err['reference_s2'] < 6e-7
    assert max(err['R_velocity_cgs'], err['R_length_cgs']) < .01
    if 's2' in case:
        assert err['s2'] < 2e-5
    if 'xasloc' in case:
        assert err['core_population'] < 6e-7
    if 'transient' in case:
        assert err['transient_energy'] < 2e-6
        assert err['transient_f_velocity'] < 2e-5
        assert err['diagnostic_f_length'] < 5e-6
        if name == 'hco-uhf-tda-core':
            # The public length form must retain the determinant result.
            assert err['transient_f_length'] > .04
            assert err['diagnostic_f_length'] < 1e-6


def test_invalid_inputs(trimer):
    td = trimer.TDA().set(nstates=2)
    w = (0, -1, -1, -1)
    with pytest.raises(ValueError, match='alpha and beta'):
        xas.analyze(td, w)
    with pytest.raises(ValueError, match='alpha and beta'):
        xas.analyze(td, (w, w), xasloc=(0, 1))
    with pytest.raises(ValueError, match='ranges'):
        xas.analyze(td, (w, (0, 1, -1, -1)))
    with pytest.raises(ValueError, match='root count'):
        xas.analyze(td.set(nstates=5), (w, w))
    with pytest.raises(ValueError, match='run the response'):
        ops.analyze(td)
    with pytest.raises(NotImplementedError, match='unfrozen'):
        xas.analyze(td.set(frozen=1), (w, w))
    td = _roots(trimer)
    with pytest.raises(ValueError, match='fresh'):
        xas.analyze(td, (w, w))
    invalid = copy(td)
    invalid.converged = [True, False, True, True]
    with pytest.raises(ValueError, match='converged'):
        ops.transient(invalid)
    invalid = copy(td)
    invalid.e = td.e+.1
    with pytest.raises(ValueError, match='residual'):
        ops.analyze(invalid)
    invalid = copy(td)
    invalid.xy = [((2*a, b), y) for (a, b), y in td.xy]
    with pytest.raises(ValueError, match='normalization'):
        ops.analyze(invalid)


@pytest.mark.parametrize('prefix', ['nh2-uhf', 'ch2-uhf', 'hco-pbe0', 'peroxide-uhf'])
def test_length_origin_control(prefix):
    cases = [CASES[f'{prefix}-tda-origin{i}'] for i in (0, 1)]
    mf = build_reference(cases[0])
    results = [calculate(mf, case) for case in cases]
    for r, case in zip(results, cases):
        err = deviations(r, case)
        assert err['diagnostic_f_length'] < 1e-5
        assert max(err['R_velocity_cgs'], err['R_length_cgs']) < .01
        assert err['transient_f_semiclassical'] < 2e-5
    # The reference program changes only its length-form transient
    # intensities under this displacement of the electric origin.
    x, y = [case['transient'] for case in cases]
    assert np.max(abs(np.subtract(x['f_length'], y['f_length']))) > .1
    np.testing.assert_allclose(x['f_velocity'], y['f_velocity'], atol=1e-12, rtol=0)
    for a, b in [results, [r['transient'] for r in results]]:
        for key in ('f_length', 'f_velocity', 'f_semiclassical', 'R_velocity_cgs'):
            np.testing.assert_allclose(a[key], b[key], atol=1e-10, rtol=0)


@pytest.mark.parametrize('name', ['ch2-uhf-tda-window', 'hco-uhf-tda-window',
                                  'nh2-uhf-tda-window', 'nh2-pbe0-tda-window'])
def test_skipped_virtual_diagnostic(name):
    case = CASES[name]
    mf = build_reference(case)
    result = calculate(mf, case)
    assert any(w[2] > n for w, n in zip(result['orbwin'], mf.mol.nelec))
    err = deviations(result, case)
    assert err['transient_f_length'] > 1e-4
    assert err['diagnostic_f_length'] < 5e-7
    if name == 'nh2-pbe0-tda-window':
        # Standard grids and native PBE parameters leave a measurable
        # offset. Apply the same tight check with matched PBE parameters
        # and unpruned grids. Retain both runs in the benchmark.
        assert 1e-6 < err['transient_f_velocity'] < 2e-5
        matched = CASES['nh2-pbe0-tda-matched']
        err = deviations(calculate(build_reference(matched), matched), matched)
        assert err['diagnostic_f_length'] < 5e-7
    assert err['transient_f_velocity'] < 1e-6


def test_nearby_sixth_root():
    short, long = [CASES['peroxide-uhf-tda-both'+suffix] for suffix in ('', '8')]
    mf = build_reference(short)
    a, b = calculate(mf, short), calculate(mf, long)
    assert 0 < b['energy_ev'][5]-b['energy_ev'][4] < .009
    for key in ('energy', 'f_length', 'f_velocity', 's2'):
        np.testing.assert_allclose(a[key], b[key][:5], atol=1e-10, rtol=0)
    # The fifth line in the external five-root run is sensitive to
    # truncation. Keep both inputs so the difference stays visible.
    assert deviations(a, short)['f_length'] > 8e-5
    assert deviations(b, long)['f_length'] < 1e-8
    assert deviations(b, long)['diagnostic_f_length'] < 1e-7
