"""Fixed-site GFN energies, gradients, response and external controls."""
from copy import copy, deepcopy
import os

import numpy as np
import pytest

from benchmarks import gfn_point_charges as ref
from electrolites import gfn0_data, xtb
from electrolites.xtb import PointCharges
import test_gfn as common
from test_gfn import require_data, system


gfn = common.gfn
DATA = ref.read()
VALID = [k for k in ref.SERIES if 'error' not in DATA['rows'][k+'/file']]
MIXED = ('orca/hot', 'orca/spin', 'orca/spin1', 'orca/anion2', 'orca/alpb1',
         'orca/alpb2', 'xtb/gfn1-water-cosmo-soft', 'xtb/gfn2-water-cosmo-soft')


def test_archive():
    rows = DATA['rows']
    assert len(VALID) == 31
    assert len(rows) == 481
    assert sum(k.startswith('orca/') for k in rows) == 210
    assert sum(row.get('error') == ref.MOIST for row in rows.values()) == 6
    assert sum(row.get('error') == ref.INLINE for row in rows.values()) == 12
    for key in VALID:
        row = rows[key+'/file']
        dx = ref.stencil(DATA, key, 'mm')
        dq = ref.stencil(DATA, key, 'charge')
        fd = ref.stencil(DATA, key, 'qm')
        if key in ref.NATIVE1:
            bare = rows[key+'/zero']
            for field in ('energy', 'dipole', 'charges'):
                assert row[field] == bare[field]
            assert dx == dq == 0.
            assert abs(row['sites'][0][0]) > 1.e-4
            assert abs(row['gradient'][1][0]-fd) > 1.e-4
            assert abs(bare['gradient'][1][0]-fd) < 5.e-8
            continue
        if key.startswith('orca/'):
            bare = rows[key+'/zero']
            assert abs(row['energy']-bare['energy']) > 1.e-4
        assert abs(dx-row['sites'][0][0]) < 5.e-9
        assert abs(fd-row['gradient'][1][0]) < 5.e-8
        assert abs(dq) > 1.e-4
    assert rows['orca/gfn1/file']['energy'] == -5.768690631326
    assert rows['orca/gfn1/file']['sites'][0][0] == -.003145210843
    assert rows['xtb/gfn1-water-gas/file']['energy'] == -5.780083882469


def test_guarded_archive(tmp_path):
    for key, field, value in (
            ('orca/gfn2/file', 'sites', [[1., 0., 0.]]),
            ('orca/pv/file', 'returncode', 0),
            ('orca/gfn1/inline', 'error', ref.MOIST),
            ('orca/alpb2/doeq', 'energy', 0.),
            ('xtb/gfn1-water-gas/file', 'charges', [0., 0., .5]),
            ('xtb/gfn1-water-gas-soft/file', 'occupations', [3., 1.]),
            ('xtb/gfn2-water-gas/file', 'deck', {})):
        changed = deepcopy(DATA)
        changed['rows'][key][field] = value
        with pytest.raises(ValueError):
            ref._validate(changed)
    with pytest.raises(ValueError, match='both'):
        ref.generate(tmp_path, orca='unused')
    (tmp_path/'existing').write_text('keep\n')
    with pytest.raises(ValueError, match='empty'):
        ref.generate(tmp_path, 'unused', 'unused')


def require_case(key):
    s = ref.SERIES[key]
    if s.base.spin or s.model == 'alpb':
        require_data()
    if s.model == 'cosmo' and not gfn0_data.archive_path().is_file():
        pytest.skip('use python -m electrolites.gfn0_data --download for COSMO data')


def verify(key, device):
    require_case(key)
    result = ref.compare(key, DATA, device)
    assert result['translation'] < 5.e-11
    if key in ref.NATIVE1:
        # Native GFN1 emits radial forces but the file leaves the SCC
        # energy unchanged. Require that discrepancy, with both mixers.
        legacy = result['legacy']
        assert legacy['energy_change'] == legacy['energy_slope'] == 0.
        assert legacy['qm_radial'] < 1.e-9 and legacy['mm_radial'] < 3.e-10
        assert abs(legacy['pcgrad']) > 1.e-4
        assert abs(result['energy']) > 1.e-3
        return
    native = key.startswith('orca/')
    assert abs(result['energy']) < (9.e-8 if native else 4.e-9)
    assert result['qm'] < 3.e-8 and result['mm'] < 3.e-9
    assert result['charges'] < (6.e-7 if native else 3.e-8)
    assert abs(result['qm_slope']) < 4.e-8
    if native:
        assert result['dipole'] < 6.e-8
    else:
        assert result['occupations'] < 1.e-9
    if key == ref.SADDLE:
        assert abs(result['mm_slope']) < 2.e-10 and abs(result['charge_slope']) < 1.e-9
        return
    assert result['residual'] < 1.e-9 and result['curvature'] > 1.e-4
    for field in ['charge', 'mm']+(['hardness'] if key.endswith('-soft') else []):
        value = result[field+'_response']
        assert abs(value['slope']) < (1.e-8 if native else 2.e-9)
        assert abs(value['second']) < 3.e-6
        assert value['qm'] < 4.e-8 and value['mm'] < 5.e-9
        if native:
            assert value['dipole'] < 6.e-7


@pytest.mark.parametrize('key', VALID)
def test_controls(gfn, key):
    verify(key, 'cpu')


def test_oh_branches(gfn):
    # xTB retains two 1.5 occupations at 300 K. Resolving their degeneracy
    # lowers the functional but leaves a free orbital rotation.
    saddle = ref.solve(ref.SADDLE, resolve_degeneracy=False)
    split = ref.solve(ref.SADDLE)
    stable = ref.solve(ref.SADDLE+'-600')
    assert np.max(abs(saddle.mo_occ[2:4]-1.5)) < 1.e-10
    assert -.59 < saddle.stability().eigenvalues[0] < -.58
    assert abs(split.initial_energy-saddle.e_tot) < 1.e-12
    assert .00028 < saddle.e_tot-split.e_tot < .00029
    assert abs(split.stability().eigenvalues[0]) < 1.e-9
    for mf in (saddle, split):
        with pytest.raises(RuntimeError, match='stable regular'):
            mf.point_charge_response(charges=[1., 0.])
    assert stable.point_charge_response(charges=[1., 0.]).lowest_curvature > .20


def displaced(mf, direction, amount):
    point = copy(mf)
    pc = mf.point_charges
    d = direction*amount
    point.point_charges = PointCharges(pc.coords+d[:, :3], pc.charges+d[:, 3],
                                       pc.hardness+d[:, 4])
    return point.run(mf.make_rdm1())


def mixed(key, device):
    require_case(key)
    pc = PointCharges([[-3.8, 1.2, .8], [4., -2., .3]], [.32, -.29], [.38, .63])
    mf = ref.solve(key, device, point_charges=pc, conv_tol=2.e-13,
                   field=(.001, -.002, .003), qfield=(0., .0002, 0., -.0001, 0., .0001))
    directions = np.random.default_rng(237).normal(size=(3, 2, 5))*.2
    directions[1, :, 3:] = 0
    directions[2, :, :3] = 0
    params = dict(coords=directions[..., :3], charges=directions[..., 3],
                  hardness=directions[..., 4])
    tangent = mf.point_charge_response(**params, method='dense')
    alt = mf.point_charge_response(**params, method='iterative')
    h = tangent.hessian
    assert np.max(abs(h-h.T)) < 1.e-11
    assert np.max(abs(h-alt.hessian)) < 2.e-10
    assert np.max(abs(tangent.d_charges.sum(1))) < 2.e-12
    assert np.max(abs(tangent.d_occupations.sum(-1))) < 2.e-12
    assert np.max(abs(tangent.d_gradient-alt.d_gradient)) < 5.e-10
    assert tangent.d_mo_density.shape == (3, 2, mf.basis.nao, mf.basis.nao)
    assert np.max(abs(tangent.d_density-alt.d_density)) < 1.e-9
    np.testing.assert_allclose(mf.point_charge_gradient(), mf.point_charge_properties().gradient)
    # Compare the entire mixed action to moving all sites at once.
    step = .0001
    first = directions[0]
    minus, plus = [displaced(mf, first, k*step) for k in (-1., 1.)]
    props = [p.point_charge_properties() for p in (minus, plus)]

    def check(analytic, values, atol=3.e-9):
        num = (np.array(values[1])-values[0])/(2*step)
        np.testing.assert_allclose(analytic, num, atol=atol, rtol=2.e-7)

    check(tangent.d_energy[0], [p.e_tot for p in (minus, plus)])
    check(tangent.d_gradient[0], [p.gradient() for p in (minus, plus)])
    check(tangent.d_dipole[0], [p.dipole() for p in (minus, plus)], 1.e-8)
    check(tangent.d_charges[0], [p.charges for p in (minus, plus)], 1.e-8)
    check(tangent.d_density[0], [p.make_rdm1(spin_resolved=True) for p in (minus, plus)], 1.e-8)
    check(tangent.d_occupations[0], [p.occupations for p in (minus, plus)], 1.e-8)
    check(tangent.d_point_charge_gradient[0], [v.gradient for v in props])
    check(tangent.d_potential[0], [v.potential for v in props])
    check(tangent.d_hardness[0], [v.d_hardness for v in props])
    # Reciprocal test of the QM-site block by moving the QM atoms.
    w = np.random.default_rng(78).normal(size=mf.xyz.shape)*.1
    e = []
    for k in (-1, 1):
        geom = copy(mf)
        geom.mol = mf.mol.set_geom_(mf.xyz+k*step*w, unit='bohr', inplace=False)
        prop = geom.run(mf.make_rdm1()).point_charge_properties()
        deriv = np.column_stack((prop.gradient, prop.potential, prop.d_hardness))
        e.append(np.sum(first*deriv))
    check(np.sum(w*tangent.d_gradient[0]), e)
    # Check both site derivatives of the uniform-field observables.
    ir, raman = mf.ir_response(), mf.raman_response()
    assert ir.charge_error < 2.e-10 and raman.translation_error < 2.e-9
    dr = directions[1, :, :3]
    np.testing.assert_allclose(np.einsum('ix,ixj->j', dr, ir.point_charge_derivative),
                               tangent.d_dipole[1], atol=1.e-10, rtol=0.)
    for frozen in (False, True) if mf.solvent else (False,):
        resp = mf.raman_response(freeze_solvent=True) if frozen else raman
        alpha = [displaced(mf, directions[1], k*step).electric_response(
            freeze_solvent=frozen, tol=1.e-11).polarizability for k in (-1., 1.)]
        check(np.einsum('ix,ixjk->jk', dr, resp.point_charge_derivative), alpha, 4.e-8)


@pytest.mark.parametrize('key', MIXED)
def test_mixed(gfn, key):
    mixed(key, 'cpu')


def test_site_files_and_immutable_arrays(tmp_path):
    sta = np.array([[-1.95, .43, .53], [2.22, -1.4, -.76]])/ref.BOHR
    q = np.array([.41, -.31])
    pc = PointCharges(sta, q)
    sta.fill(0.)
    q.fill(0.)
    assert pc.size == 2 and pc.hardness[1] == 1000.
    assert pc.charges[0] == .41 and pc.coords[1, 2] < 0.
    path = tmp_path/'charges.pc'
    path.write_text(DATA['rows']['orca/gfn1/file']['deck']['charges'])
    np.testing.assert_allclose(PointCharges.from_orca(path).coords, pc.coords, atol=1.e-15)
    pc.write_xtb(path)
    assert PointCharges.from_xtb(path) == pc
    for array in (pc.coords, pc.charges, pc.hardness):
        with pytest.raises(ValueError):
            array.setflags(write=True)
    for text in ('', '0\n', '2\n1 0 0 0\n', '1\n1 0 0 0 .3\n', '1\nnan 0 0 0\n'):
        path.write_text(text)
        with pytest.raises(ValueError):
            PointCharges.from_orca(path)
    with pytest.raises(ValueError):
        PointCharges.from_xtb(path)
    for x, q, h in (([], [], 1.), ([0., 1., 2.], [.1], 1.),
                    ([[0., False, 1.]], [.2], 1.), ([[0., 1., 2.]], [.2], -1.),
                    ([[0., 1., 2.]], [.2], [True]), ([[0., 1., 2.]], [.2], [1., 2.]),
                    ([[0., 1., 2.]], [complex(.4)], 1.), ([[0., 1., 2.]], [np.inf], 1.)):
        with pytest.raises(ValueError):
            PointCharges(x, q, h)


def test_state_and_direction_guards(gfn):
    pc = PointCharges([[3., -1., -.4]], [.3])
    mol = system('water')
    with pytest.raises(ValueError, match='PointCharges'):
        gfn(mol, point_charges=([.1], [[3., -1., 0.]]))
    for extra in (dict(pv=0.), dict(gostshyp=1.), dict(model='moist-cpcm', solvent='water')):
        with pytest.raises(ValueError, match='point charges'):
            gfn(mol, point_charges=pc, **extra)
    for driver in (dict(gfn=0, backend='native'), dict(gfn=0, backend='xtb'),
                   dict(backend='xtb', model='cpcmx'), dict(backend='tblite')):
        with pytest.raises(ValueError, match='point charges'):
            xtb.run(mol, point_charges=pc, **driver)
    mf = gfn(mol).run()
    with pytest.raises(ValueError, match='point_charges'):
        mf.point_charge_properties()
    mf.point_charges = pc
    with pytest.raises(RuntimeError, match='rerun'):
        mf.gradient()
    mf.run()
    for kw in ({}, dict(coords=[]), dict(coords=[[.1, 0.]]), dict(charges=[.1, .1]),
               dict(charges=[[.1], [.1]], hardness=[.1]), dict(hardness=[np.inf])):
        with pytest.raises(ValueError):
            mf.point_charge_response(**kw)
    for method in (mf.ir_spectrum, mf.raman_spectrum):
        with pytest.raises(ValueError, match='fixed sites'):
            method()
    mf.point_charges = PointCharges(pc.coords, pc.charges, .4)
    with pytest.raises(RuntimeError, match='rerun'):
        mf.point_charge_gradient()


@pytest.mark.parametrize('level', (1, 2))
def test_zero_charge_and_permutation(gfn, level):
    # A zero charge at the first QM atom is a valid probe of the finite
    # softened potential. It produces no coordinate or hardness gradient.
    x = np.array([[0., 0., 0.], [-3.5, .2, 1.], [1.1, 2.3, -2.1]])
    q = np.array([0., .21, -.13])
    h = np.array([.45, .66, .28])
    mol = system('water')

    def run(x, q, h):
        return gfn(mol, level, point_charges=PointCharges(x, q, h), conv_tol=1.e-12).run()

    mf = run(x, q, h)
    bare = run(x[1:], q[1:], h[1:])
    prop = mf.point_charge_properties()
    assert abs(mf.e_tot-bare.e_tot) < 2.e-12
    assert abs(q@prop.potential-prop.energy) < 2.e-13
    assert not prop.gradient[0].any() and prop.d_hardness[0] == 0.
    assert abs(prop.potential[0]) > 1.e-5
    np.testing.assert_allclose(mf.gradient(), bare.gradient(), atol=2.e-12)
    t = mf.point_charge_response(charges=np.eye(3))
    np.testing.assert_allclose(t.d_energy, prop.potential, atol=1.e-13)
    np.testing.assert_allclose(t.hessian, t.d_potential, atol=1.e-13)
    assert np.max(np.linalg.eigvalsh(t.hessian)) < 2.e-11
    a = np.array([2, 0, 1])
    other = run(x[a], q[a], h[a])
    assert abs(mf.e_tot-other.e_tot) < 2.e-12
    np.testing.assert_allclose(other.point_charge_gradient(), prop.gradient[a], atol=2.e-12)
    np.testing.assert_allclose(other.point_charge_response(charges=np.eye(3)).hessian,
                               t.hessian[a][:, a], atol=3.e-11)


def check_blocks(monkeypatch, device):
    from electrolites import gfn_point_charges as pcmod
    key = 'orca/gfn2'
    base = ref.solve(key, device)
    sites = base.point_charges
    # Replicate each charge at the same location and divide its weight.
    # Force multiple blocks through the differentiable geometry path.
    reps = 5
    pc = PointCharges(np.repeat(sites.coords, reps, axis=0),
                      np.repeat(sites.charges/reps, reps), np.repeat(sites.hardness, reps))
    monkeypatch.setattr(pcmod, '_BLOCK_PAIRS', 12)
    other = ref.solve(key, device, point_charges=pc)
    assert other._model.embedding.block < pc.size
    assert abs(base.e_tot-other.e_tot) < 2.e-12
    np.testing.assert_allclose(other.gradient(), base.gradient(), atol=2.e-12)
    t = base.point_charge_response(charges=np.eye(2))
    u = other.point_charge_response(charges=np.repeat(np.eye(2)/reps, reps, axis=1))
    np.testing.assert_allclose(u.hessian, t.hessian, atol=2.e-12)
    np.testing.assert_allclose(u.d_gradient, t.d_gradient, atol=2.e-12)
    np.testing.assert_allclose(u.d_point_charge_gradient.reshape(2, 2, reps, 3).sum(2),
                               t.d_point_charge_gradient, atol=2.e-12)
    assert other.ir_response().charge_error < 1.e-11
    assert other.raman_response().translation_error < 1.e-10


def test_blocked(gfn, monkeypatch):
    check_blocks(monkeypatch, 'cpu')


@pytest.mark.parametrize('level', (1, 2))
@pytest.mark.parametrize('backend', ('native', 'xtb'))
def test_driver_and_central(gfn, level, backend, tmp_path):
    pc = PointCharges([[-3., 1., .4]], [.32], .4)
    kw = dict(gfn=level, backend=backend, point_charges=pc, accuracy=.001)
    if backend == 'xtb':
        exe = os.environ.get('ELECTROLITES_XTB')
        if not exe:
            pytest.skip('set ELECTROLITES_XTB to an xTB 6.8.0 executable')
        kw.update(executable=exe, scratch=tmp_path)
    mol = system('water')
    result = xtb.run(mol, grad=True, **kw)
    numerical = xtb.run(mol, grad='central', step=.0001, **kw)
    assert result.gradient_method == 'analytic' and numerical.gradient_method == 'central'
    assert abs(result.energy-numerical.energy) < 2.e-9
    np.testing.assert_allclose(result.gradient, numerical.gradient, atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(result.point_charge_gradient, numerical.point_charge_gradient,
                               atol=1.e-8, rtol=0.)
    reference = gfn(mol, level, point_charges=pc, conv_tol=1.e-12).run()
    assert abs(result.energy-reference.e_tot) < 1.e-9
    np.testing.assert_allclose(reference.point_charge_gradient(), result.point_charge_gradient,
                               atol=5.e-10, rtol=0.)
    if backend == 'native':
        assert abs(result.point_charge_energy-pc.charges@result.point_charge_potential) < 1.e-13
    else:
        assert result.point_charge_energy is None and result.point_charge_potential is None
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('level', (1, 2))
@pytest.mark.parametrize('model', ('alpb', 'cosmo'))
def test_solvation(gfn, level, model):
    key = f'xtb/gfn{level}-water-{model}-soft'
    require_case(key)
    mf = ref.solve(key)
    opts = dict(gfn=level, model=mf.model, solvent='water', point_charges=mf.point_charges,
                grad=True, backend='native', accuracy=.001)
    expected = xtb.solvation(mf.mol, **opts)
    bare = ref.solve(f'xtb/gfn{level}-water-gas-soft')
    np.testing.assert_allclose(expected.point_charge_gradient,
                               mf.point_charge_gradient()-bare.point_charge_gradient(), atol=1.e-11)
    exe = os.environ.get('ELECTROLITES_XTB')
    if exe:
        opts.update(backend='xtb', model=model, executable=exe)
        external = xtb.solvation(mf.mol, **opts)
        assert abs(external.energy-expected.energy) < 3.e-9
        np.testing.assert_allclose(external.gradient, expected.gradient, atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(external.point_charge_gradient, expected.point_charge_gradient,
                                   atol=5.e-10, rtol=0.)


@pytest.mark.parametrize('name', ref.DRIVER)
def test_orca_external(gfn, tmp_path, name):
    level, mode = ref.DRIVER[name]
    row = DATA['driver'][name]
    pc = None
    if mode != 'zero':
        path = tmp_path/'charges.pc'
        path.write_text(row['deck']['charges'])
        pc = PointCharges.from_orca(path, external_gfn=level)
        assert np.all(pc.hardness == {1: .476106, 2: .461493}[level])
        assert PointCharges.from_orca(path).hardness[0] == 1000.
        for bad in (dict(external_gfn=0), dict(external_gfn=True), dict(external_gfn=1, hardness=.3)):
            with pytest.raises(ValueError, match='external_gfn'):
                PointCharges.from_orca(path, **bad)
    mf = ref.solve(f'orca/gfn{level}', point_charges=pc)
    assert abs(mf.e_tot-row['energy']) < 1.e-10
    np.testing.assert_allclose(mf.gradient(), row['gradient'], atol=4.e-7, rtol=0.)
    if mode != 'zero':
        np.testing.assert_allclose(mf.point_charge_gradient(), row['sites'], atol=2.e-8, rtol=0.)
        assert abs(row['energy']-DATA['driver'][f'driver/gfn{level}/zero']['energy']) > .005
    if mode == 'doeq':
        for field in ('energy', 'gradient', 'sites'):
            assert row[field] == DATA['driver'][f'driver/gfn{level}/file'][field]


def test_external_site_guards(monkeypatch, tmp_path):
    from pathlib import Path
    import subprocess
    from sys import executable

    pc = PointCharges([[-3., 1., .4]], [.32], .4)
    mol = system('water')
    opts = dict(backend='xtb', grad=True, point_charges=pc, executable=executable, scratch=tmp_path)
    monkeypatch.setattr(xtb, '_parse', lambda *args: None)

    def invoke(args, cwd, **kwargs):
        assert '--input' in args
        p = Path(cwd)
        assert PointCharges.from_xtb(p/'charges.pc') == pc
        if values:
            (p/'pcgrad').write_text(values)
        return subprocess.CompletedProcess(args, 0, output)

    monkeypatch.setattr(subprocess, 'run', invoke)
    valid = 'PC potential true\n# point charges 1\nsum of PC 0.3200000 e\n'
    for output in ('', valid.replace('true', 'false'), valid.replace('1', '2'),
                   valid.replace('.32', '.13')):
        values = None
        with pytest.raises(RuntimeError, match='confirm'):
            xtb.run(mol, **opts)
    output = valid
    for values in (None, 'oops\n', '.1 .2\n', '.1 .2 nan\n'):
        with pytest.raises(RuntimeError, match='pcgrad'):
            xtb.run(mol, **opts)
    assert not list(tmp_path.iterdir())
