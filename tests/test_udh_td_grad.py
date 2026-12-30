"""Spin-conserving UKS TDA/TD double-hybrid response derivatives."""
from copy import copy

import numpy as np
import pytest
from pyscf.tdscf.uks import TDDFT

from benchmarks import udh_td_grad as bench
from benchmarks.udh_td import dense
from electrolites import _cisd_ri, dh_td, dh_td_grad, excited_population, udh_td_grad as grad

AUX = bench.AUXBASIS


def roots(case, basis='sto-3g'):
    name, model, mode, state, window, projection, doubles = bench.options(case)
    td = bench.solve(bench.molecule(name, basis), model, mode == 'tda', window=window)
    return td, dict(model=model, state=state, auxbasis=AUX, projection=projection, doubles=doubles)


@pytest.mark.parametrize('case', ['global', 'full', 'forward', 'both', 'mask', 'nori', 'nori-mask'])
def test_determinant_derivatives(case):
    # Level 0 places a P86 quadrature node across the rs=1 join of
    # the displaced STO-3G densities. See the independent --p86-probe.
    r = bench.check(case, basis='sto-3g', determinant=True, level=int(case == 'nori-mask'))
    assert r['order'][3:] == ('uks', 'mp2', 'uncorrected', 'correction')
    assert max(map(abs, r['energy_errors'])) < 1.e-10
    assert max(r['orbital_residual'], r['response_residual'], r['rotation_residual'],
               r['root_residual'], r['translation']) < 1.e-8
    for point in r['checks']:
        assert point['min_overlap'] > .999
        assert max(map(abs, point['errors'])) < 2.e-7, point


@pytest.mark.parametrize('case', ['core', 'frozen', 'virtual', 'alpha', 'beta', 'lc-mask', 'nori-gp'])
def test_energy_and_spin_parts(case):
    td, opts = roots(case, '6-31g')
    r = grad.analyze(td, decompose=True, **opts)
    state = opts.pop('state')-1
    e = dh_td.analyze(td, **opts)
    assert r['reference'] == 'UKS' and r['singlet'] is None
    assert r['tda'] == e['tda'] and r['pair_count'] == td.pair_count
    assert r['reference_s2'] == pytest.approx(e['reference_s2'])
    if e['tda']:
        assert r['s2'] == pytest.approx(e['s2'][state], abs=1.e-10)
    else:
        assert r['s2'] is None
    for k in ('components', 'correction', 'uncorrected', 'excitation'):
        np.testing.assert_allclose(r[k], e[k][state], atol=1.e-11, rtol=0.)
    np.testing.assert_allclose(r['mp2_components'], bench._mp2(td, AUX), atol=1.e-11, rtol=0.)
    for k in ('energy', 'density', 'gradient', 'dipole'):
        parts = sum(a[k] for a in r['parts'].values())
        np.testing.assert_allclose(parts, r[k], atol=1.e-11, rtol=0.)
    for k in ('ground_density', 'density', 'difference'):
        dm = r[k]
        nelec = 0. if k == 'difference' else td.mol.nelec
        np.testing.assert_allclose(dm, dm.swapaxes(1, 2), atol=1.e-11, rtol=0.)
        np.testing.assert_allclose(np.einsum('sij,ij->s', dm, td._scf.get_ovlp()), nelec,
                                   atol=1.e-10, rtol=0.)
    with pytest.raises(ValueError, match='recompute'):
        dh_td.reweight(r, opts['model'])
    if case == 'nori-gp':
        np.testing.assert_array_equal(r['scaling'], np.ones(4))
        other = grad.analyze(td, state=state+1, **dict(opts, doubles='coulomb'))
        np.testing.assert_array_equal(other['ground_scaling'], [.36, .36])
        assert other['mp2'] == pytest.approx(.36*r['mp2'], abs=1.e-12, rel=0.)


@pytest.mark.parametrize('model,tda,mask,projection,doubles', [
    ('B2PLYP', True, False, 'x+y', 'coulomb'),
    ('B2PLYP', False, True, 'x', 'coulomb'),
    ('SCS/SOS-B2PLYP21', False, False, 'x+y', 'coulomb'),
    ('WB2PLYP', False, True, 'x+y', 'orca7-nori'),
])
def test_closed_shell_limit(model, tda, mask, projection, doubles):
    from pyscf.tdscf.rks import TDDFT as RTDDFT
    mol = bench.molecule('water', 'sto-3g')
    mf = dh_td.reference(mol, model)
    mf.small_rho_cutoff = 0.
    mf.grids.level = 0
    mf.run(conv_tol=1.e-12, conv_tol_grad=1.e-9)
    bench._polish(mf)
    uks = mf.to_uks().set(converged=True)
    keep = np.indices((5, 2)).sum(axis=0) % 3 != 0 if mask else None
    ut = uks.TDA() if tda else TDDFT(uks)
    u = dh_td.solve_window(ut.set(nstates=6), solver='dense', pair_mask=(keep, keep))
    opts = dict(model=model, auxbasis=AUX, projection=projection, doubles=doubles)
    for singlet in (True, False):
        rt = mf.TDA() if tda else RTDDFT(mf)
        r = dh_td.solve_window(rt.set(singlet=singlet, nstates=1), solver='dense', pair_mask=keep)
        index = int(abs(u.e-r.e[0]).argmin())
        assert abs(u.e[index]-r.e[0]) < 1.e-10
        a = dh_td_grad.analyze(r, **opts)
        b = grad.analyze(u, state=index+1, **opts)
        for k in ('energy', 'gradient', 'grid', 'ground_gradient', 'ground_dipole', 'dipole',
                  'ri_gradient', 'components', 'shift_derivative'):
            np.testing.assert_allclose(a[k], b[k], atol=5.e-9, rtol=0.)
        for k in ('density', 'ground_density', 'difference'):
            for spin in b[k]:
                np.testing.assert_allclose(spin, .5*a[k], atol=3.e-9, rtol=0.)


@pytest.mark.parametrize('case', ['global', 'full', 'frozen', 'nori'])
def test_native_and_parent_density(case):
    td, opts = roots(case)
    mf = td._scf
    if case == 'frozen':
        other = dh_td.solve_frozen(TDDFT(mf).set(nstates=3), 1, solver='dense')
    else:
        other = dense(mf, case == 'global', 3)
    r = dh_td_grad.analyze(td, decompose=True, **opts)
    b = grad.analyze(other, decompose=False, **opts)
    for k in ('energy', 'gradient', 'dipole', 'density', 'ground_density'):
        np.testing.assert_allclose(b[k], r[k], atol=1.e-9, rtol=0.)
    parent = excited_population.densities(other, opts['state'], relaxed=True)
    np.testing.assert_allclose(r['parts']['uks']['density']+r['parts']['uncorrected']['density'],
                               parent['relaxed'], atol=2.e-9, rtol=0.)


def test_swap_spins_and_reverse_phase():
    td, opts = roots('nori-mask')
    mol = td.mol.copy()
    mol.spin *= -1
    mirror = dh_td.reference(mol, opts['model'])
    mirror.grids.level, mirror.small_rho_cutoff = 0, 0.
    mf = td._scf
    mirror.mo_coeff, mirror.mo_occ, mirror.mo_energy = (
        np.array(a[::-1]) for a in (mf.mo_coeff, mf.mo_occ, mf.mo_energy))
    mirror.converged, mirror.e_tot = True, mf.e_tot
    mirror.grids.build()
    reverse = dh_td.solve_window(TDDFT(mirror).set(nstates=3), pair_mask=td.pair_mask[::-1])
    reverse.xy = [(tuple(-v for v in x), tuple(-v for v in y)) for x, y in reverse.xy]
    a = grad.analyze(td, block_size=1, **opts)
    b = grad.analyze(reverse, block_size=10, **opts)
    for k in ('energy', 'gradient', 'dipole', 'ri_gradient', 'grid', 'shift_derivative'):
        np.testing.assert_allclose(a[k], b[k], atol=1.e-9, rtol=0.)
    np.testing.assert_allclose(a['density'], b['density'][::-1], atol=1.e-9, rtol=0.)


def test_static_only_and_fixed_grid(monkeypatch):
    td, opts = roots('nori')
    moving = grad.analyze(td, **opts)
    fixed = grad.analyze(td, grid_response=False, grid_block=512, **opts)
    for prefix in ('', 'ground_'):
        assert not np.any(fixed[prefix+'grid'])
        np.testing.assert_allclose(moving[prefix+'gradient']-moving[prefix+'grid'],
                                   fixed[prefix+'gradient'], atol=1.e-9, rtol=0.)

    def forbid(*args, **kwargs):
        pytest.fail('unexpected nuclear derivative')

    monkeypatch.setattr(grad._Hybrid, 'nuclear', forbid)
    monkeypatch.setattr(_cisd_ri, 'gradient', forbid)
    np.testing.assert_allclose(grad.dipole(td, decompose=True, **opts), moving['dipole'],
                               atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(dh_td_grad.dipole(td, **opts), moving['dipole'], atol=1.e-10)


def test_charge_and_negative_frequency():
    mol = bench.molecule('water', 'sto-3g')
    mol.charge, mol.spin = 1, 1
    model = 'B2PLYP'
    mf = bench.solve(mol, model, False)._scf
    ma, mb = [np.zeros((n, mol.nao-n), dtype=bool) for n in mol.nelec]
    mb[-1, 0] = True
    td = dh_td.solve_window(TDDFT(mf).set(nstates=1), pair_mask=(ma, mb))
    r = grad.analyze(td, model, auxbasis=AUX)
    origin = np.array([.32, -.13, .95])
    p = grad.analyze(td, model, auxbasis=AUX, origin=origin, gradient=False)
    assert r['pair_count'] == 1
    assert r['root_gap'] == pytest.approx(2*r['uncorrected'], abs=1.e-12)
    assert r['response_norm'] > 1.e-7
    for k in ('dipole', 'ground_dipole'):
        np.testing.assert_allclose(p[k], r[k]-origin, atol=1.e-10, rtol=0.)
    np.testing.assert_allclose(p['excitation_dipole'], r['excitation_dipole'], atol=1.e-10)


def test_guards_and_forward_residual():
    td, opts = roots('forward')
    for changes in ({'projection': 'unit'}, {'doubles': 'orca7-nori'}, {'model': 'WB2PLYP'},
                    {'state': 0}, {'grid_block': 0}, {'grid_response': 'no'}, {'denom_tol': 100.}):
        with pytest.raises(ValueError):
            grad.analyze(td, **dict(opts, **changes))
    with pytest.raises(MemoryError):
        grad.analyze(td, max_memory=.001, **opts)
    with pytest.raises(NotImplementedError, match='degenerate TD root'):
        grad.analyze(td, min_gap=100., **opts)
    with pytest.raises(NotImplementedError, match='conventional'):
        grad.analyze(TDDFT(td._scf.density_fit()), **opts)
    other = copy(td)
    other.xy = [(x, tuple(-v for v in y)) for x, y in td.xy]
    with pytest.raises(RuntimeError, match='TD eigenvector residual'):
        grad.analyze(other, **opts)
    other.xy = [(tuple(2*v for v in x), y) for x, y in td.xy]
    with pytest.raises(ValueError, match='normalization'):
        grad.analyze(other, **opts)
    ref = dh_td.reference(bench.molecule('water', 'sto-3g'), 'B2PLYP')
    with pytest.raises(ValueError, match='unrestricted'):
        grad.analyze(ref.TDA(), 'B2PLYP')


def test_orca_keyword_and_mp2_conventions():
    import json
    from benchmarks.udh_td_grad_orca import DEFAULTS, model_data
    controls = json.loads(DEFAULTS.read_text())
    data = controls['cases']
    assert len(data) == 28
    assert set(k.split('/')[1].replace('_', '/') for k in data if k.startswith('nh2/')) == set(dh_td.MODELS)
    for case, row in data.items():
        model = case.split('/')[1].replace('_', '/')
        family, weights = model_data(model)
        convention = 'orca7-nori' if family == 'nori' else 'coulomb'
        np.testing.assert_array_equal(dh_td._model(model, convention)[2], weights)
        np.testing.assert_array_equal(row['scaling'], weights[:2])
        for mode in ('td', 'tda'):
            assert len(row[mode]) == 3
            np.testing.assert_allclose(row[mode], row['default_'+mode], atol=5.e-9, rtol=0.)
            # NoRI on the method line also defaults to conventional ground MP2.
            assert abs(row['energies'][1]-row['default_mp2_'+mode]) > 1.e-6


def test_orca_derivative_components():
    from benchmarks.udh_td_grad_orca import compare
    cases = ('nh2/SCS-RSX-QIDH/td-frozen', 'ch2/B2PLYP/tda-frozen')
    rows = list(compare(cases=cases, roots=(1,)))
    assert tuple(r['case'] for r in rows) == cases
    nh2, ch2 = rows
    assert nh2['s2'] is None
    assert ch2['s2'] == pytest.approx(2.031513, abs=3.e-5)
    for row in rows:
        assert max(row['root_residual'], row['response_residual']) < 1.e-9
        for v in row['errors'].values():
            assert abs(v['total']-v['ground']-v['excitation']) < 1.e-10
            assert abs(v['excitation']-v['uncorrected']-v['correction']) < 1.e-10
            assert abs(v['ground']-v['uks']-v['mp2']) < 1.e-10
    assert max(abs(v['total']) for v in nh2['errors'].values()) < 5.e-6
    assert max(abs(v['correction']) for v in nh2['errors'].values()) < 1.e-7
    # The coarser level 3 CH2 discrepancy is already present without (D).
    z = ch2['errors']['f2']
    assert abs(z['total']) < 6.e-4
    assert abs(z['ground']) < 1.e-6
    assert abs(z['correction']) < 2.e-5


def test_orca_step_and_grid_controls():
    import json
    from benchmarks.udh_td_grad_orca import ARCHIVE, CHECKS, PROBES, inputs, sensitivity
    main = json.loads(ARCHIVE.read_text())
    assert len(main['cases']) == len(PROBES) == 15
    assert sum(len(v['energies']) for v in main['cases'].values()) == len(list(inputs())) == 375
    for row in main['cases'].values():
        assert row['min_weight'] > .7 and row['min_parent_gap'] > .005
        assert row['max_s2_change'] < .001
        assert np.isfinite(list(row['energies'].values())).all()
    checks = json.loads(CHECKS.read_text())['checks']
    for case, sample in checks['step']['cases'].items():
        points = main['cases'][case]['points']
        assert sample['points'] == points
        assert checks['scf']['cases'][case]['points'][1] == points[1]
        assert checks['response']['cases'][case]['points'][0] == points[0]
    rows = {(r['case'], r['state'], r['axis']): r for r in sensitivity(main, checks)}
    assert len(rows) == 18
    ch2 = rows['ch2/B2PLYP/td', 1, 'f2']
    assert np.ptp(ch2['extrapolated']) < 1.e-8
    p86 = rows['nh2/SCS-WPBEPP86/td', 1, 'g1']
    assert np.ptp(p86['extrapolated']) > 2.e-5
    assert abs(p86['grid']['scf']-p86['grid']['response']) > 4.e-5


def test_orca_radial_slopes_exclude_incomplete_samples():
    import json
    from benchmarks.udh_td_grad_orca import ARCHIVE, RADIAL, radial_slopes
    primary = json.loads(ARCHIVE.read_text())
    controls = json.loads(RADIAL.read_text())['controls']
    assert set(controls) == {'trah7', 'trah8', 'trah9', 'soscf8', 'diis7', 'diis9'}
    for group in controls.values():
        for case, row in group['cases'].items():
            assert all(key not in row['energies'] for key, _ in row['failed'])
            if row['energies']:
                assert row['pairs'] == primary['cases'][case]['pairs']
                assert row['points'][1] == primary['cases'][case]['points'][1]
                assert np.isfinite(list(row['energies'].values())).all()
    slopes = list(radial_slopes(primary, controls))
    for sample in slopes:
        group = primary if sample['tag'] == 'primary' else controls[sample['tag']]
        energies = group['cases'][sample['case']]['energies']
        x = sample['axis']
        state = sample['state']
        values = [np.sum(np.asarray(energies[f'{x}-{i}'])[[0, 1, state+1]]) for i in range(4)]
        h = primary['nuclear_step_bohr'] if x[0] == 'g' else -primary['field_step_au']
        np.testing.assert_allclose(sample['total'], np.dot([1, -8, 8, -1], values)/(6*h),
                                   rtol=0., atol=1.e-9)
    z = {v['tag']: v for v in slopes if v['case'] == 'nh2/WB2PLYP/td'
         and v['state'] == 3 and v['axis'] == 'f2'}
    assert abs(z['soscf8']['total']-z['primary']['total']) > 8.e-4
    assert abs(z['trah7']['uncorrected']-z['primary']['uncorrected']) > 1.e-3
    assert abs(z['trah7']['correction']-z['primary']['correction']) < 2.e-5
    # The collector must skip a probe if just one half-step failed.
    del controls['trah7']['cases']['nh2/WB2PLYP/td']['energies']['f2-1']
    assert not any(v['axis'] == 'f2' and v['tag'] == 'trah7'
                   for v in radial_slopes(primary, controls))
