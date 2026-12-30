"""Independent spin-conserving quadratic ESA checks."""
from copy import copy
from hashlib import sha256
import json

import numpy as np
import pytest
from numpy.testing import assert_allclose

from benchmarks import td_esa
from benchmarks.utd_esa import H3, MODELS, NH2, driven, realtime, reference
from benchmarks.utd_esa_orca import DATA, decks, grid_decks
from benchmarks.utd_population import dense
from electrolites import _utd_esa, excited_population, ops


@pytest.fixture(scope='module')
def three():
    return dense(reference(atom=H3), False, nroots=4)


def test_realtime(three):
    r = ops.transient(three, 1, method='quadratic', return_density=True)
    coarse = realtime(three, 0, 2, .001)
    fine = realtime(three, 0, 2, .0005)
    expected = (4*fine-coarse)/3
    assert_allclose(r['spin_transition_density'][:, 1], expected, atol=2.e-8, rtol=0.)
    assert np.linalg.norm(expected-expected.swapaxes(1, 2)) > .1


@pytest.mark.parametrize('xc', ['uhf', 'lda,vwn', 'pbe', 'pbe0', 'camb3lyp', 'tpss'])
def test_driven(xc):
    td = dense(reference(xc, atom=NH2), False, nroots=4)
    result = ops.transient(td, 1, method='quadratic', return_density=True)
    expected = driven(td, 0, 1)
    assert_allclose(result['spin_transition_density'][:, 0], expected, atol=2.e-6, rtol=0.)
    assert_allclose(result['transition_density'][0], expected.sum(axis=0), atol=3.e-6, rtol=0.)


@pytest.mark.parametrize('xc', ['uhf', 'lda,vwn', 'pbe', 'pbe0', 'camb3lyp', 'tpss'])
def test_zero_frequency_lagrangian(xc):
    td = dense(reference(xc, atom=NH2), False, nroots=4)
    no = td.mol.nelec
    e, r = _utd_esa.validate(td, no, td.mol.nao, 1.e-4, 512)
    rows = np.array([0, 2])
    for method in ('unrelaxed', 'quadratic'):
        dm, info = _utd_esa.density(td, no, e, r, rows, rows, method, 1.e-7, 1.e-4, 512)
        assert_allclose(info['spin_overlap'].sum(axis=1), 1., atol=1.e-11)
        for n, index in enumerate(rows):
            ref = excited_population.densities(td, state=index+1, relaxed=True)
            target = ref['difference'] if method == 'unrelaxed' else ref['relaxed']-ref['ground']
            assert_allclose(dm[:, n], target, atol=5.e-10, rtol=0.)
            assert_allclose(dm[:, n], dm[:, n].swapaxes(1, 2), atol=1.e-11, rtol=0.)


@pytest.mark.parametrize('xc', ['hf', 'pbe', 'pbe0'])
def test_closed_shell_spin_sectors_and_dalton(xc):
    mf = td_esa.dalton_reference(xc, level=3)
    channels = [td_esa.roots(mf, 3, sg) for sg in (True, False)]
    td = mf.to_uhf().TDHF() if xc == 'hf' else mf.to_uks(xc=mf.xc).TDDFT()
    td.xy, td.nstates = [], 6
    td.e = np.concatenate([t.e for t in channels])
    td.converged = np.ones(6, bool)
    for t, sign in zip(channels, (1, -1)):
        td.xy.extend([((x, sign*x), (y, sign*y)) for x, y in t.xy])
    mixed = ops.transient(td, 'all', method='quadratic', return_density=True)
    forbidden = (mixed['initial'] > 3) != (mixed['final'] > 3)
    assert forbidden.sum() == 9
    assert_allclose(mixed['transition_density'][forbidden], 0., atol=3.e-10, rtol=0.)
    assert abs(mixed['spin_transition_density'][:, forbidden]).max() > .01
    for t, offset, name in zip(channels, (0, 3), (xc, xc+'-t')):
        rows = (~forbidden) & ((mixed['initial'] > 3) == bool(offset))
        expected = ops.transient(t, 'all', method='quadratic', return_density=True)
        dm = mixed['spin_transition_density'][:, rows]
        assert_allclose(dm[0], dm[1], rtol=0., atol=2.e-10)
        assert_allclose(dm.sum(axis=0), expected['transition_density'], atol=3.e-10, rtol=0.)
        # The archived Dalton runs report restricted singlet and triplet
        # residues. Use them only in this closed-shell limit.
        data = {k: mixed[k][rows] for k in ('dipole', 'velocity', 'f_length', 'f_velocity')}
        data.update(initial=mixed['initial'][rows]-offset, final=mixed['final'][rows]-offset,
                    root_energy=t.e)
        err = td_esa.errors(data, name)
        assert err['energy'] < 1.e-6
        assert err['dipole'] < 3.e-5 and err['velocity'] < 5.e-6
        assert max(err['f_length'], err['f_velocity']) < 3.e-6


@pytest.mark.parametrize('method', ['quadratic', 'unrelaxed'])
def test_signs_order_and_density(three, method):
    settings = dict(method=method, return_density=True, multipoles=True,
                    semiclassical=True, angular_points=26)
    ref = ops.transient(three, 'all', **settings)
    assert ref['backend'] == 'cpu' and ref['singlet'] is None and ref['tda'] is False
    assert ref['method'] == method and len(ref['energy']) == 6
    assert ('pole_distance' in ref) == (method == 'quadratic')
    assert np.all(np.diff(ref['energy']) > 0)
    dm = ref['spin_transition_density']
    assert_allclose(dm.sum(axis=0), ref['transition_density'], atol=1.e-14)
    assert_allclose(np.einsum('snij,ji->sn', dm, three._scf.get_ovlp()), 0., atol=2.e-13)
    assert abs(ref['spin_overlap']).max() > .1
    assert_allclose(ref['spin_overlap'].sum(axis=1), 0., atol=1.e-12)
    m = three.mol.intor('int1e_ipovlp')
    assert_allclose(-np.einsum('xij,snji->nx', m, dm), ref['velocity'], atol=1.e-12)
    new = copy(three)
    order = np.array([2, 0, 3, 1])
    signs = np.array([-1., 1., 1., -1.])
    new.xy = [tuple(tuple(signs[k]*c for c in xy) for xy in three.xy[k]) for k in order]
    new.e = three.e[order]
    x = ops.transient(new, 'all', **settings)
    for key in ('initial', 'final'):
        assert_allclose(order[x[key]-1]+1, ref[key])
    phase = signs[ref['initial']-1]*signs[ref['final']-1]
    for key in ('energy', 'f_length', 'f_velocity', 'f_second_velocity', 'f_semiclassical',
                'R_length', 'R_velocity'):
        assert_allclose(ref[key], x[key], atol=2.e-12, rtol=0.)
    for key in ('dipole', 'velocity', 'angular_momentum', 'spin_overlap'):
        assert_allclose(x[key], ref[key]*phase[:, None], atol=2.e-12)
    assert_allclose(x['spin_transition_density'], dm*phase[None, :, None, None], atol=2.e-12)
    shifted = ops.transient(three, 1, origin=(1., 2., -3.), **settings)
    take = ref['initial'] == 1
    for key in ('dipole', 'f_length', 'f_velocity', 'f_second_velocity', 'f_semiclassical'):
        assert_allclose(shifted[key], ref[key][take], atol=2.e-12)


def test_guard_on_an_omitted_root():
    # NH2, y coordinate of the second H near the physical 3-1=2 crossing.
    atom = NH2.replace('-.84 ', '-.841325978 ')
    td = dense(reference(atom=atom), False, nroots=4)
    tiny = copy(td)
    tiny.e, tiny.xy = td.e[[0, 2]], [td.xy[0], td.xy[2]]
    tiny.nstates, tiny.converged = 2, np.ones(2, bool)
    assert abs(tiny.e[1]-tiny.e[0]-td.e[1]) < 1.e-8
    with pytest.raises(ValueError, match='Spin-conserving'):
        ops.transient(tiny, 1, method='quadratic')
    q = ops.transient(tiny, 1, method='unrelaxed')
    assert 'nearest_pole' not in q
    assert np.isfinite(q['f_length']).all()


def test_warning_and_tolerance():
    atom = NH2.replace('-.84 ', '-.841 ')
    td = dense(reference(atom=atom), False, nroots=3)
    with pytest.warns(RuntimeWarning, match='spin-conserving pole'):
        res = ops.transient(td, 1, method='quadratic')
    assert 1.e-4 < res['pole_distance'][1] < 1.e-3
    assert_allclose(res['nearest_pole'][1], td.e[1], atol=1.e-12)
    with pytest.raises(ValueError, match='pole'):
        ops.transient(td, 1, method='quadratic', pole_tol=.001)


def test_guards(three):
    for kwargs in ({'pole_tol': 0.}, {'pole_tol': np.nan}, {'block_size': True},
                   {'block_size': 0}, {'root_tol': -1.}, {'initial': 0}):
        with pytest.raises(ValueError):
            ops.transient(three, method='quadratic', **kwargs)
    with pytest.raises(NotImplementedError, match='full X,Y'):
        ops.transient(three._scf.TDA(), method='quadratic')
    with pytest.raises(NotImplementedError, match='CIS/TDA'):
        ops.transient(three)
    with pytest.raises(ValueError, match='run the response'):
        ops.transient(three._scf.TDHF(), method='quadratic')
    with pytest.raises(ValueError, match='residual'):
        ops.transient(copy(three).set(e=three.e+.001), method='unrelaxed')
    with pytest.raises(ValueError, match='converged'):
        ops.transient(copy(three).set(converged=[True]*3+[False]), method='quadratic')
    with pytest.raises(ValueError, match='normalization'):
        ops.transient(copy(three).set(xy=[three.xy[0], *three.xy[:-1]]), method='quadratic')
    with pytest.raises(ValueError, match='alpha and beta'):
        ops.transient(copy(three).set(xy=[(x, 0.) for x, y in three.xy]), method='quadratic')
    with pytest.raises(NotImplementedError, match='real X,Y'):
        ops.transient(copy(three).set(xy=[(x, tuple(1j*t for t in y)) for x, y in three.xy]),
                      method='quadratic')
    with pytest.raises(NotImplementedError, match='unfrozen'):
        ops.transient(copy(three).set(frozen=1), method='quadratic')


def test_curvature_boundary():
    # H3 has just one beta orbital. Extrapolate from the interior of
    # the kinetic energy density bound for the finite-difference test.
    td = dense(reference('tpss'), False, nroots=4)
    dm = ops.transient(td, 1, method='quadratic', return_density=True)
    q = dm['spin_transition_density'][:, 1]
    for offset in (2.e-5, 5.e-6):
        expected = driven(td, 0, 2, interior=offset, eps=offset/3, step=.0002, eta=.0001)
        assert_allclose(q, expected, rtol=0., atol=4.e-6)


def test_reference_checks(three):
    td = copy(three)
    mf = td._scf = copy(three._scf)
    mf.mo_energy = np.array(three._scf.mo_energy)
    mf.mo_energy[1, -1] = np.inf
    with pytest.raises(ValueError, match='orbital energies'):
        ops.transient(td, method='quadratic')
    mf.mo_energy[1, -1] = mf.mo_energy[1, 0]
    with pytest.raises(ValueError, match='positive orbital gap'):
        ops.transient(td, method='quadratic')
    mf.mo_coeff = np.array(three._scf.mo_coeff)
    mf.mo_coeff[1, :, 0] *= 1.01
    with pytest.raises(ValueError, match='orthonormal'):
        ops.transient(td, method='quadratic')


def test_spin_swap():
    td = dense(reference('pbe0'), False, nroots=4)
    other = copy(td)
    mf = other._scf = copy(td._scf)
    mol = mf.mol = other.mol = td.mol.copy()
    mol.spin = -td.mol.spin
    for key in ('mo_coeff', 'mo_energy', 'mo_occ'):
        setattr(mf, key, getattr(td._scf, key)[::-1].copy())
    other.xy = [(x[::-1], y[::-1]) for x, y in td.xy]
    a, b = [ops.transient(t, 'all', method='quadratic', return_density=True) for t in (td, other)]
    assert_allclose(a['spin_transition_density'], b['spin_transition_density'][::-1],
                    atol=2.e-10, rtol=0.)
    for key in ('f_length', 'f_velocity', 'pole_distance'):
        assert_allclose(a[key], b[key], atol=2.e-10, rtol=0.)


@pytest.mark.parametrize('xc', MODELS)
def test_complete_matrices(monkeypatch, xc):
    td = dense(reference(xc, atom=NH2), False, nroots=4)
    mats = []
    original = _utd_esa._td_esa._resolvent

    def record(a, b, *args):
        mats.append((a.copy(), b.copy()))
        return original(a, b, *args)

    monkeypatch.setattr(_utd_esa._td_esa, '_resolvent', record)
    kwargs = dict(method='quadratic', return_density=True, block_size=513)
    a = ops.transient(td, 'all', **kwargs)
    assert a['response_builder'] == 'in-core'
    assert max(a['matrix_residual']) < 1.e-10
    monkeypatch.setattr(_utd_esa, '_in_core', lambda *args: False)
    b = ops.transient(td, 'all', **kwargs)
    assert b['response_builder'] == 'directional'
    assert_allclose(mats[0], mats[1], atol=1.e-10, rtol=0.)
    assert_allclose(a['spin_transition_density'], b['spin_transition_density'],
                    atol=2.e-9, rtol=0.)


def test_memory_and_matrix_guards(three, monkeypatch):
    assert _utd_esa._in_core(three._scf, 4, 4096, np)
    assert not _utd_esa._in_core(copy(three._scf).set(max_memory=.001), 4, 4096, np)
    original = _utd_esa._matrices

    def corrupt(*args):
        a, b = original(*args)
        a += .001*np.eye(len(a))
        return a, b

    monkeypatch.setattr(_utd_esa, '_matrices', corrupt)
    with pytest.raises(RuntimeError, match='in-core'):
        ops.transient(three, method='quadratic')


def test_uhf_reuse_and_skew(monkeypatch):
    td = dense(reference(atom=NH2), False, nroots=4)
    mf = td._scf
    c = np.asarray(mf.mo_coeff)
    jk = _utd_esa._integrals(mf, 0., np, True)
    optimized = _utd_esa._potential(mf, c, np, jk)
    direct = _utd_esa._potential(mf, c, np)
    d = np.random.default_rng(83).normal(size=(2, 65, mf.mol.nao, mf.mol.nao))
    for u in (d, d-d.swapaxes(-2, -1)):
        assert_allclose(optimized(u), direct(u), atol=1.e-12, rtol=0.)
    calls = []
    build = _utd_esa._integrals

    def count(*args):
        calls.append(args[1])
        return build(*args)

    monkeypatch.setattr(_utd_esa, '_integrals', count)
    a = ops.transient(td, 'all', method='quadratic', return_density=True)
    assert calls == [0.]
    monkeypatch.setattr(_utd_esa, '_in_core', lambda *args: False)
    b = ops.transient(td, 'all', method='quadratic', return_density=True)
    assert calls == [0.]
    assert_allclose(a['spin_transition_density'], b['spin_transition_density'],
                    atol=3.e-10, rtol=0.)


def _lift_singlets(mf, count):
    singlet = td_esa.roots(mf, count, True)
    td = mf.to_uhf().TDHF()
    td.nstates, td.e, td.converged = count, singlet.e, singlet.converged
    td.xy = [((x, x), (y, y)) for x, y in singlet.xy]
    return td


def test_omitted_instability():
    # Constrained RHF at dissociation has positive singlet roots and a
    # triplet instability. A full UHF resolvent must see the instability.
    mf = td_esa.reference('H 0 0 0; H 0 0 2.4', '6-31g', 'Angstrom', 'hf', False, 0)
    td = _lift_singlets(mf, 2)
    assert np.all(td.e > 0.)
    assert np.isfinite(ops.transient(td, method='unrelaxed')['f_length']).all()
    with pytest.raises(ValueError, match='positive definite|nonpositive squared'):
        ops.transient(td, method='quadratic')


def test_pi_rotation():
    mf = td_esa.reference('Li 0 0 0; H 0 0 1.6', 'sto-3g', 'Angstrom', 'hf', False, 0)
    td = _lift_singlets(mf, 4)
    x = ops.transient(td, 'all', method='quadratic')
    rot = np.array([[.6, -.8], [.8, .6]])
    modes = np.einsum('ij,jksab->iksab', rot, td.xy[1:3])
    td.xy[1:3] = [tuple(map(tuple, u)) for u in modes]
    y = ops.transient(td, 'all', method='quadratic')
    np.testing.assert_array_equal(np.sort(x['skipped_pairs']), [[2, 3]])
    for key in ('f_length', 'f_velocity'):
        for index, label in [('initial', 1), ('final', 4)]:
            assert_allclose(x[key][x[index] == label].sum(), y[key][y[index] == label].sum(),
                            atol=2.e-11, rtol=0.)


def test_mirror_and_batches():
    def lines(sign):
        atom = f'O 0 0 0; O 0 0 1.452; H .94 0 -.16; H -.31 {sign*.8} 1.6'
        td = dense(reference('pbe0', atom=atom, charge=1), False, nroots=4)
        return ops.transient(td, 'all', method='quadratic', multipoles=True,
                             angular_points=26, semiclassical=True)
    x, y = lines(1), lines(-1)
    assert abs(x['R_velocity']).max() > .001
    for key in ('f_length', 'f_velocity', 'f_second_velocity', 'f_semiclassical'):
        assert_allclose(x[key], y[key], atol=2.e-7, rtol=1.e-6)
    for key in ('R_length', 'R_velocity'):
        assert_allclose(x[key], -y[key], atol=2.e-7, rtol=1.e-6)

    td = dense(reference('pbe0', atom=NH2), False, nroots=7)
    options = dict(method='quadratic', return_density=True)
    full = ops.transient(td, 'all', **options)
    assert len(full['energy']) == 21
    selected = ops.transient(td, 1, block_size=223, **options)
    assert_allclose(full['spin_transition_density'][:, full['initial'] == 1],
                    selected['spin_transition_density'], atol=3.e-11, rtol=0.)


def test_orca_controls():
    info = json.loads(DATA.read_text())
    assert info['version'] == '7.0.0'
    rows = info['controls']
    assert len(rows) == len(list(decks())) == 48
    for name, deck in decks():
        row = rows[name]
        assert row['input_sha256'] == sha256(deck.encode()).hexdigest()
        assert len(row['energy']) == 5
        assert row['returncode'] == 0
        if name.endswith('-tda'):
            assert row['normal'] and row['tda'] == 'operative'
            assert row['transient_headers'] > 0 and row['excited_rows'] >= 40
            continue
        root = '-'.join(name.split('-')[:2])
        assert row['energy'] == rows[root+'-full']['energy']
        assert row['tda'] == 'deactivated' and row['rpa_densities']
        assert row['transient_headers'] == row['excited_rows'] == 0
        if name.endswith('-full'):
            assert row['normal'] and row['diagnostic'] is None
        else:
            assert not row['normal'] and 'SE>SE' in row['diagnostic']

    assert len(info['grids']) == len(list(grid_decks())) == 10
    for name, deck in grid_decks():
        row = info['grids'][name]
        assert row['input_sha256'] == sha256(deck.encode()).hexdigest()
        assert row['normal'] and row['tda'] == 'deactivated'
        points = 243748 if name.endswith('11') else 99475
        assert row['grid_points'] == [points, points]
        standard = rows[name.rsplit('-', 1)[0]]
        assert_allclose(row['energy'], standard['energy'], atol=1.01e-6, rtol=0.)


@pytest.mark.parametrize('xc', ['uhf', 'pbe', 'pbe0'])
def test_iterative_uks_and_casida(xc):
    mf = reference(xc)
    solver = mf.TDHF() if xc == 'uhf' else mf.TDDFT()
    td = solver.set(nstates=2, conv_tol=1.e-8, lindep=1.e-18).run()
    a = ops.transient(td, method='quadratic')
    b = ops.transient(dense(mf, False, nroots=2), method='quadratic')
    assert_allclose(a['energy'], b['energy'], atol=1.e-9)
    assert_allclose(a['f_length'], b['f_length'], atol=1.e-9)
