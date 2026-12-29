"""Relaxed numerical gradients, exact state overlaps and branch guards."""
import json
from itertools import combinations

import numpy as np
from numpy.testing import assert_allclose
from pyscf import scf
from pyscf.fci import cistring
import pytest

from benchmarks.csf_ropt2 import reference
from benchmarks.csf_ropt2_gradient import DATA, torque
from electrolites import _csf_numgrad as fd
from electrolites import csf_rohf as cr
from electrolites import csf_ropt2 as pt

RUNS = json.loads(DATA.read_text())['runs']
FINE = RUNS['gradientfine']


@pytest.mark.parametrize('closed,nelec', [(0, (2, 1)), (1, (1, 0)), (2, (2, 2)), (3, (3, 1))])
def test_signed_overlap_with_closed_shells(closed, nelec):
    n = sum(nelec)
    rng = np.random.default_rng(59)
    overlap = np.linalg.qr(rng.normal(size=(n+closed,)*2))[0]*.99

    def occupied(k):
        blocks = []
        for indices in combinations(range(n), k):
            bits = sum(1 << p for p in indices)
            rows = [*range(closed), *(p+closed for p in indices)]
            blocks.append((cistring.str2addr(n, k, bits), rows))
        return [rows for _, rows in sorted(blocks)]

    alpha, beta = map(occupied, nelec)
    a, b = rng.normal(size=(2, len(alpha), len(beta)))
    expected = 0.
    for i, j, k, m in np.ndindex(*a.shape, *b.shape):
        da = np.linalg.det(overlap[np.ix_(alpha[i], alpha[k])])
        db = np.linalg.det(overlap[np.ix_(beta[j], beta[m])])
        expected += a[i, j]*b[k, m]*da*db
    assert_allclose(fd._overlap(overlap, closed, nelec, a, b), expected, atol=5.e-13, rtol=0)


def test_open_shell_signs_and_correspondence():
    ref = np.eye(6)
    shells = [slice(1, 3), slice(3, 5)]
    point = ref[:, [0, 2, 1, 4, 3, 5]]*np.array([1., -1., 1., -1., -1., 1.])
    c, sv = fd._align(ref, point, ref, shells, .95)
    assert_allclose(c, ref)
    assert sv == (1., 1.)
    point[:, [1, 4]] = point[:, [4, 1]]
    with pytest.raises(ValueError, match='open shell'):
        fd._align(ref, point, ref, shells, .95)
    with pytest.raises(ValueError, match='singular projected'):
        fd._guess(ref, np.zeros_like(ref), ref)


def test_counts_of_negative_external_denominators():
    active = pt._Active(np.array([[.07]]), np.zeros((1,)*4), '+')
    active.internal(1.e-10, .9, 'error')
    ec, ev = np.array([-1.2, .25]), np.array([-.71, .63])
    h, g = np.zeros((3, 3)), np.zeros((3,)*4)
    _, signed, dims, closest, nneg = pt._external(
        active, active.ci, h, g, ec, ev, 1.e-10, 1.e-10, 1)
    x = (ev[:, None]-ec).ravel()
    d = (x[:, None]+x)[np.triu_indices(len(x))]
    assert len(d) == dims['Vijab']
    assert signed['Vijab'] == pytest.approx(d.min())
    assert closest['Vijab'] == pytest.approx(abs(d).min())
    assert nneg['Vijab'] == np.count_nonzero(d < 0.)


@pytest.mark.parametrize('name', ['ch_exact', 'ch2t_ri', 'hnos_ri_fc_cisd'])
def test_same_step_as_tighter_orca(name):
    mf, ref, kw = reference(FINE, name)
    original = ref['mo_coeff'].copy()
    xyz = mf.mol.atom_coords().copy()
    out = pt.numerical_gradient(mf, ref, order=2, return_info=True, **kw)
    expected = FINE['cases'][name]['gradient']
    assert_allclose(out['gradient'], expected, atol=2.e-6, rtol=0)
    assert len(out['samples']) == 6*mf.mol.natm
    assert out['min_overlap'] > .999
    assert out['max_residual'] < 1.1e-10
    assert_allclose(out['external_gradient'], sum(out['class_gradients'].values()), atol=5.e-13)
    assert_allclose(out['gradient'], out['reference_gradient']+out['internal_gradient']
                    + out['external_gradient'], atol=5.e-11, rtol=0)
    assert_allclose(mf.mol.atom_coords(), xyz, atol=0., rtol=0)
    assert_allclose(ref['mo_coeff'], original, atol=0., rtol=0)


def test_displaced_scf_controls():
    # Keep the exact and RI HNO NumGrad discrepancies visible. The
    # independently rerun displaced single points isolate their source.
    for key, name in [('cisd11', 'hnos_cisd'), ('ri11', 'hnos_ri_fc_cisd')]:
        direct, residuals = [], []
        for group in ('hnobase', 'hnoctrl'):
            data = RUNS[group]
            values, errors = [], []
            for side in ('p', 'm'):
                mf, ref, kw = reference(data, key+side)
                out = pt.kernel(mf, ref, stationarity_tol=.01, **kw)
                energy = data['cases'][key+side]['e_tot']
                assert abs(out['e_tot']-energy) < 1.e-9
                values.append(energy)
                errors.append(out['residual'])
            direct.append((values[0]-values[1])/.01)
            residuals.append(max(errors))
        assert abs(direct[0]-RUNS['gradient']['cases'][name]['gradient'][1][1]) < 1.e-9
        assert abs(direct[1]-FINE['cases'][name]['gradient'][1][1]) < 5.e-6
        assert abs(direct[0]-direct[1]) > .009
        assert residuals[0] > 1.e-5 and residuals[1] < 1.e-7


def test_fourth_order_independent_high_spin_direction():
    mf, ref, kw = reference(FINE, 'ch2t_ri')
    start = cr.scf(mf, ref['csf'], mo_coeff=ref['mo_coeff'], conv_tol_grad=1.e-10)
    out = pt.numerical_gradient(mf, start, step=.008, order=4, conv_tol_grad=1.e-10,
                                projector='sparse', return_info=True, **kw)
    assert_allclose(out['reference_gradient'], cr.gradient(mf, start), atol=2.e-9, rtol=0)
    assert torque(mf.mol, out['gradient']) < 2.e-8
    assert np.linalg.norm(out['gradient'].sum(0)) < 2.e-8
    direction = np.array([[.1, -.6, .1], [.15, .5, .2], [.1, .1, -.4]])

    def energy(x):
        mol = mf.mol.set_geom_(mf.mol.atom_coords()+x*direction, unit='Bohr', inplace=False)
        other = scf.ROHF(mol).run(conv_tol=1.e-13)
        assert other.converged
        fresh = cr.scf(other, '++', conv_tol_grad=1.e-10)
        return pt.kernel(other, fresh, projector='dense', **kw)['e_tot']

    step = .003
    expected = (8*(energy(step)-energy(-step))-(energy(2*step)-energy(-2*step)))/(12*step)
    assert abs(np.sum(direction*out['gradient'])-expected) < 3.e-8


def test_cepa0_derivative_by_cisd_resolvent():
    mf, ref, kw = reference(FINE, 'lih')
    step = .003
    out = pt.numerical_gradient(mf, ref, order=2, step=step, atmlst=[1], internal='cepa0',
                                return_info=True, **kw)
    assert out['atoms'] == (1,) and out['gradient'].shape == (1, 3)
    assert out['min_overlap'] > .999

    def energy(x):
        xyz = mf.mol.atom_coords()
        xyz[1, 2] += x
        mol = mf.mol.set_geom_(xyz, unit='Bohr', inplace=False)
        trial = scf.ROHF(mol)
        c = ref['mo_coeff']
        metric = c.T @ trial.get_ovlp() @ c
        guess = c @ np.linalg.inv(np.linalg.cholesky(metric).T)
        point = cr.scf(trial, '+-', mo_coeff=guess, conv_tol_grad=1.e-10)
        result = pt.kernel(trial, point, cisd_thresh=0.)
        corr = 1/np.sum(result['cisd_weights']/result['cisd_energies'])
        return result['e_ref']+result['e_ext']+corr

    expected = (energy(step)-energy(-step))/(2*step)
    assert abs(out['gradient'][0, 2]-expected) < 1.e-7


def test_partial_gradient_and_fallback():
    mf, ref, kw = reference(FINE, 'lih')
    with pytest.warns(RuntimeWarning, match='using the lowest') as notices:
        partial = pt.numerical_gradient(mf, ref, atmlst=[1, 0], order=2, **kw)
    assert len(notices) == 1
    assert_allclose(partial, FINE['cases']['lih']['gradient'][::-1], atol=3.e-7, rtol=0)


@pytest.mark.parametrize('option,value', [('order', 1), ('step', np.inf), ('atmlst', [1, 1]),
                                         ('atmlst', []), ('atmlst', [-1]), ('max_cycle', True),
                                         ('min_overlap', 0.), ('root_gap_tol', 0.),
                                         ('conv_tol_grad', np.nan)])
def test_invalid_gradient_parameters(option, value):
    mf, ref, kw = reference(FINE, 'ch_exact')
    with pytest.raises(ValueError):
        pt.numerical_gradient(mf, ref, **kw, **{option: value})


def test_state_change_and_scf_failure(monkeypatch):
    mf, ref, kw = reference(FINE, 'ch_exact')
    with pytest.raises(RuntimeError, match='atom 1, axis x.*SCF not converged'):
        pt.numerical_gradient(mf, ref, max_cycle=1, atmlst=[1], **kw)
    original = pt.kernel

    def changed(trial, *args, **kwargs):
        out = original(trial, *args, **kwargs)
        if trial is not mf:
            v = out['cisd_ci']
            x = np.roll(v, 1)
            x -= np.vdot(v, x)*v
            out['cisd_ci'] = x/np.linalg.norm(x)
        return out

    monkeypatch.setattr(pt, 'kernel', changed)
    with pytest.raises(RuntimeError, match='atom 1.*many-electron overlap'):
        pt.numerical_gradient(mf, ref, atmlst=[1], **kw)


def test_near_poles_ranks_and_fallback_changes():
    mf, ref, kw = reference(FINE, 'ch_exact')
    ci = pt.kernel(mf, ref, **kw)
    for change, message in [
            (dict(cisd_energies=np.zeros_like(ci['cisd_energies'])), 'near-degenerate CISD'),
            (dict(cisd_weights=np.ones_like(ci['cisd_weights'])), 'ambiguous CISD'),
            (dict(frozen_gap=1.e-9), 'frozen'), (dict(abs_gaps={'Va': 1.e-10}), 'external')]:
        with pytest.raises(ValueError, match=message):
            fd._isolated(dict(ci, **change), 1.e-6)
    for change, message in [(dict(cisd_fallback_used=True), 'fallback'),
                            (dict(cisd_root=ci['cisd_root']+1), 'CISD root'),
                            (dict(dimensions={}), 'external projection rank'),
                            (dict(cisd_dimension=0), 'internal projection rank'),
                            (dict(negative_gaps={}), 'sign count')]:
        with pytest.raises(ValueError, match=message):
            fd._same_branch(ci, dict(ci, **change))
    cepa = pt.kernel(mf, ref, internal='cepa0', **kw)
    with pytest.raises(ValueError, match='near-zero CEPA'):
        fd._isolated(dict(cepa, cepa0_min_abs_gap=1.e-10), 1.e-6)
    signed = cepa['cepa0_denominators'].copy()
    signed[0] *= -1
    with pytest.raises(ValueError, match='CEPA.*sign count'):
        fd._same_branch(cepa, dict(cepa, cepa0_denominators=signed))


def test_symmetry_lowering():
    # A point-group label at the center need not apply after displacement.
    mf, ref, kw = reference(FINE, 'ch2t_ri')
    mol = mf.mol.copy()
    mol.symmetry = 'C2v'
    mol.build(False, False)
    sym = scf.ROHF(mol)
    g = pt.numerical_gradient(sym, ref, order=2, atmlst=[1], **kw)
    assert_allclose(g[0], FINE['cases']['ch2t_ri']['gradient'][1], atol=3.e-7, rtol=0)
    assert mol.symmetry == 'C2v'


@pytest.mark.parametrize('cache_jk', [False, True], ids=['direct', 'cached'])
def test_gpu_gradient(cache_jk):
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip('no GPU')
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip('no GPU')
    for name, method in [('ch2t_ri', 'cisd'), ('lih', 'cepa0')]:
        results = []
        for gpu in (False, True):
            mf, ref, kw = reference(FINE, name, gpu=gpu)
            result = pt.numerical_gradient(mf, ref, order=2, atmlst=[1], internal=method,
                                           projector='sparse', return_info=True,
                                           cache_jk=gpu and cache_jk, **kw)
            results.append(result)
        a, b = results
        assert_allclose(a['gradient'], b['gradient'], atol=3.e-8, rtol=0)
        assert a['min_overlap'] == pytest.approx(b['min_overlap'], abs=1.e-7, rel=0)


def test_rotated_open_shells_and_signed_root(monkeypatch):
    mf, ref, options = reference(FINE, 'hnos_ri_fc_cisd')
    c = ref['mo_coeff'].copy()
    closed = (mf.mol.nelectron-len(ref['csf']))//2
    rng = np.random.default_rng(9)
    for group in (c[:, :closed], c[:, closed:closed+2], c[:, closed+2:closed+4],
                  c[:, closed+4:]):
        group[:] = group @ np.linalg.qr(rng.normal(size=(group.shape[1],)*2))[0]

    kw = dict(order=2, atmlst=[1], return_info=True, **options)
    expected = pt.numerical_gradient(mf, ref, **kw)
    original = pt.kernel

    def flipped(trial, *args, **kwargs):
        result = original(trial, *args, **kwargs)
        if trial is not mf:
            result['cisd_ci'] *= -1.
        return result

    monkeypatch.setattr(pt, 'kernel', flipped)
    test = pt.numerical_gradient(mf, dict(ref, mo_coeff=c), projector='sparse', **kw)
    assert min(s['state_overlap'] for s in expected['samples']) > .999
    assert max(s['state_overlap'] for s in test['samples']) < -.999
    assert_allclose(test['gradient'], expected['gradient'], atol=1.e-7, rtol=0)


@pytest.mark.parametrize('name,i,j', [('ch', 0, 2), ('lih', 0, 2), ('h4', 0, 0), ('h4', 1, 1)])
def test_cepa_displaced_blocks(name, i, j):
    from benchmarks.csf_ropt2_gradient import cepa_pair

    derivative = RUNS['gradientcepa']['cases'][name]['gradient'][i][j]
    pair, linear, product, stored = cepa_pair(dict(runs=RUNS), name, i, j)
    assert abs(linear-derivative) > 1.e-4
    assert abs(pair-derivative) < 1.e-7
    assert abs(stored-pair) < 1.e-8
    if name != 'ch':
        assert abs(product-derivative) > 1.e-6


@pytest.mark.parametrize('kind', ['cepa', 'cisd'])
def test_transverse_ch_switch(kind):
    from pyscf import gto
    from benchmarks.csf_ch_branch import transverse

    points, rotated, derivative = transverse(RUNS, kind, 50, 'y')
    mf, ref, _ = reference(FINE, 'ch_exact')
    for point in points:
        assert point['overlap'] < .45
        assert point['shell'] < .8
        assert point['weight'] < .54
        assert point['scf'] < ref['e_tot']-.013
        cross = gto.intor_cross('int1e_ovlp', mf.mol, point['mf'].mol)
        with pytest.raises(ValueError, match='open shell 1'):
            fd._align(ref['mo_coeff'], point['occupied'], cross, [slice(2, 4), slice(4, 5)], .95)
    assert rotated > .997
    if kind == 'cepa':
        reported = RUNS['gradientcepa']['cases']['ch']['gradient'][0][1]
        assert abs(derivative-reported) < 1.e-7
        assert derivative < -.11
    else:
        assert abs(derivative) < 1.e-7
        assert not FINE['cases']['ch_exact']['fallback']


def test_pivoted_storage_sign_dependence():
    from benchmarks.csf_ch_branch import doublet_block, contractions

    archive = RUNS['chtransverse']
    mf, ref, kw = reference(archive, 'cepa50yp')
    c = ref['mo_coeff'].copy()
    c[:, 2] *= -1
    results = []
    for r in (ref, dict(ref, mo_coeff=c)):
        linear, stored, pivots = contractions(*doublet_block(mf, r))
        assert pivots[0] == 2
        out = pt.kernel(mf, r, internal='cepa0', **kw)
        assert abs(linear-out['e_internal']) < 1.e-10
        results.append((linear, stored, out['e_tot']))
    (l0, s0, t0), (l1, s1, t1) = results
    assert abs(l0-l1) < 1.e-12
    assert abs(t0-t1) < 1.e-12
    assert abs(s0-archive['cases']['cepa50yp']['e_internal']) < 1.e-10
    assert abs(s1-s0) > .001


def test_held_out_ch_rotations():
    from benchmarks.csf_ch_branch import point

    group = RUNS['chrot']
    points = [point(group, 'r38t0'), point(group, 'r38t1')]
    p, q = points
    assert abs(p['scf']-q['scf']) < 1.e-10
    assert abs(p['linear']-q['linear']) < 1.e-6
    assert abs(p['internal']-q['internal']) > .001
    for p in points:
        assert abs(p['internal']-p['storage']) < 1.e-10


def test_cached_jk_and_limits():
    mf, ref, kw = reference(FINE, 'hnos_ri_fc_cisd')
    original = mf.get_jk
    cached = fd._cached_scf(mf, np)
    rng = np.random.default_rng(1723)
    d = rng.normal(size=(4, mf.mol.nao, mf.mol.nao))
    d += d.transpose(0, 2, 1)
    j, k = original(mf.mol, d, hermi=1)
    cj, ck = cached.get_jk(mf.mol, d, hermi=1)
    assert_allclose(cj, j, atol=2.e-11, rtol=0)
    assert_allclose(ck, k, atol=2.e-11, rtol=0)
    assert mf.get_jk == original
    with pytest.raises(ValueError, match='same geometry'):
        cached.get_jk(mf.mol.copy(), d)
    with pytest.raises(ValueError, match='plain molecular HF'):
        fd._cached_scf(cached, np)
    with pytest.raises(ValueError, match='boolean'):
        pt.numerical_gradient(mf, ref, cache_jk='yes', **kw)
    mf.max_memory = 1.
    with pytest.raises(MemoryError, match='disable cache_jk'):
        fd._cached_scf(mf, np)


@pytest.mark.parametrize('name,method', [('hnos_ri_fc_cisd', 'cisd'), ('lih', 'cepa0')])
def test_cached_scf_relaxation(name, method):
    mf, ref, kw = reference(FINE, name)
    options = dict(atmlst=[1], order=2, internal=method, return_info=True, **kw)
    direct = pt.numerical_gradient(mf, ref, **options)
    cached = pt.numerical_gradient(mf, ref, cache_jk=True, **options)
    assert_allclose(cached['gradient'], direct['gradient'], atol=3.e-8, rtol=0)
    assert cached['min_overlap'] == pytest.approx(direct['min_overlap'], abs=1.e-7, rel=0)
    assert cached['max_residual'] < 1.1e-10


def test_cached_scf_rechecks_original_residual(monkeypatch):
    mf, ref, kw = reference(FINE, 'ch2t_ri')
    original = pt.kernel

    def unconverged(trial, *args, **kwargs):
        out = original(trial, *args, **kwargs)
        if trial is not mf:
            out['residual'] = 2.e-10
        return out

    monkeypatch.setattr(pt, 'kernel', unconverged)
    with pytest.raises(RuntimeError, match='original J/K'):
        pt.numerical_gradient(mf, ref, atmlst=[1], order=2, cache_jk=True, **kw)


def test_packed_ao_limit():
    from pyscf import gto

    atoms = ['N 0 0 0', 'N 0 0 1.15', 'H .1 0 1.9', 'H 0 .2 -.8']
    basis = {'N': 'def2-tzvp', 'H': 'sto-3g'}
    mol = gto.M(atom=atoms[:3], basis=basis, spin=1, verbose=0)
    # A 63-AO packed pair of kernels costs 62.016 MiB. Check all elements
    # of J and K using random symmetric densities, including f functions.
    assert mol.nao == 63
    mf = scf.ROHF(mol)
    dm = np.random.default_rng(197).normal(size=(3, mol.nao, mol.nao))
    dm += dm.transpose(0, 2, 1)
    jk = fd._cached_scf(mf, np).get_jk(mol, dm)
    assert_allclose(jk, mf.get_jk(mol, dm), atol=2.e-11, rtol=0.)
    large = gto.M(atom=atoms, basis=basis, verbose=0)
    assert large.nao == 64
    with pytest.raises(MemoryError, match='64 MiB'):
        fd._cached_scf(scf.ROHF(large), np)
