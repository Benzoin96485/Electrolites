"""Open-shell charge transport, numerical pullbacks and optional fitted models."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pyscf import gto, scf
from pyscf.data import nist

from benchmarks.draco_hessian import EXAMPLE, RADICAL, _values
from benchmarks.draco_open_ceh import MOLECULES
from electrolites import _draco_external as external
from electrolites import draco, draco_data, draco_hessian, moist


@pytest.fixture
def synthetic(monkeypatch):
    """Exercise the xTB protocol with a differentiable invented charge model."""
    calls = []

    def run(cmd, cwd, **kw):
        assert cmd[1:3] == ['solute.xyz', '--chrg']
        assert cmd[4] == '--uhf' and cmd[6] == '--ceh'
        assert cmd[7:] in ([], ['grad', '0.002'])
        charge, u = int(cmd[3]), int(cmd[5])
        folder = Path(cwd)
        lines = (folder/'solute.xyz').read_text().splitlines()[2:]
        assert [row.split()[0] for row in lines] == ['N', 'H', 'H']
        x = np.array([row.split()[1:] for row in lines], dtype=float)/nist.BOHR
        calls.append((charge, u, bool(cmd[7:]), folder))
        d = x[1]-x[0]
        dq = np.array([-.02*d, .02*d, np.zeros(3)])
        weights = np.array([1., -.6, -.4])
        q = charge/3.+weights*(.08*u+.01*(d@d))
        np.savetxt(folder/'ceh.charges', q)
        if cmd[7:]:
            jac = weights[:, None, None]*dq
            np.savetxt(folder/'ceh.charges.numgrad', jac.ravel())
        return SimpleNamespace(returncode=0, stdout='normal termination of xtb')

    monkeypatch.setattr(external.subprocess, 'run', run)
    charges = external.XTBCharges('dummy', .002)
    return draco.Draco(EXAMPLE, acidity=.1, charges=charges), calls


def test_interleaved_states_and_delayed_pullbacks(synthetic):
    provider, calls = synthetic
    mol = gto.M(atom=RADICAL, basis='sto-3g', spin=3, verbose=0)
    z, x = mol.atom_charges(), mol.atom_coords()
    r, high = provider(mol)
    r_negative, reverse = provider.evaluate(z, x, spin=np.int64(-3))
    mol.spin = 1
    lower, low = provider(mol)
    x[0] -= .2
    extra, ion = provider.evaluate(z, x, charge=-1, spin=2)
    x[:] = 0.
    np.testing.assert_array_equal(r, r_negative)
    assert min(abs(r-lower).max(), abs(r-extra).max()) > .01
    assert [row[:3] for row in calls] == [(0, 3, False)]*2+[(0, 1, False), (-1, 2, False)]
    bar = np.array([1., 2., -3.])
    response = low(bar)
    assert abs(ion(bar)-response).max() > 1.e-3
    np.testing.assert_array_equal(reverse(bar), high(bar))
    assert abs(high(bar)-response).max() > 1.e-3
    assert [row[:3] for row in calls[4:]] == [(0, 1, True), (-1, 2, True)]+[(0, 3, True)]*2
    assert len({row[3] for row in calls}) == 8
    assert all(not row[3].exists() for row in calls)


@pytest.mark.parametrize('z,charge,spin,message', [
    ([7, 1, 1], 0, 2, 'even'), ([6, 1, 1], 0, 1, 'even'),
    ([7, 1, 1], 1, -1, 'even'), ([3], 0, 3, 'valence'), ([2], 0, 2, 'valence'),
    ([7, 1, 1], 0, 7, 'valence'), ([6, 1], .5, 1, 'integer charge'),
    ([6, 1], 0, 1.5, 'integer spin'), ([6, 1], 0, True, 'integer spin'),
    ([87, 1], 0, 2, '86'), ([6, 1], 0, np.inf, 'integer spin'), ([6, 1], np.nan, 1, 'integer charge'),
])
def test_invalid_occupations_never_run(z, charge, spin, message):
    with pytest.raises(ValueError, match=message):
        external.XTBCharges('missing', .002)(z, np.zeros((len(z), 3)), charge, spin=spin)


def test_occupation_boundaries():
    with pytest.raises(NotImplementedError, match='f-in-core'):
        external._ceh_state(np.array([58, 1]), 0, 1)
    for z, charge, spin in ((1, 0, 1), (6, 0, 4), (8, -1, 1), (26, 0, 6), (53, 0, 1)):
        assert external._ceh_state(np.array([z]), charge, -spin) == (charge, spin)


def test_ceh_may_terminate_without_a_derivative_file(monkeypatch):
    # Observed with the 6.7.1 CLI, including for an explicit quartet.
    def run(cmd, cwd, **kw):
        assert cmd[4:6] == ['--uhf', '3']
        np.savetxt(Path(cwd)/'ceh.charges', [.2, -.1, -.1])
        return SimpleNamespace(returncode=0, stdout='normal termination of xtb')

    monkeypatch.setattr(external.subprocess, 'run', run)
    provider = external.XTBCharges('dummy', .001)
    mol = gto.M(atom=RADICAL, spin=3, basis='sto-3g', verbose=0)
    _, pull = provider(mol.atom_charges(), mol.atom_coords(), 0, spin=3)
    with pytest.raises(RuntimeError, match='did not return CEH derivatives'):
        pull(np.ones(3))


def test_tblite_json_spin_ecp_and_cache(monkeypatch):
    calls = []
    mol = gto.M(atom='I .2 0 .1; H 0 0 1.7', basis='def2-svp', ecp={'I': 'def2-svp'},
                charge=1, spin=1, verbose=0)
    assert mol.atom_charge(0) != 53
    offset = .1234567891234567

    def run(cmd, cwd, **kw):
        assert cmd[1:] == ['guess', '--method', 'ceh', '--etemp-guess', '4000',
                            '--charge', '1', '--spin', '1', '--json', 'ceh.json', 'solute.xyz']
        assert kw['env']['OMP_NUM_THREADS'] == '1' and kw['timeout'] == 60.
        folder = Path(cwd)
        lines = (folder/'solute.xyz').read_text().splitlines()[2:]
        assert [row.split()[0] for row in lines] == ['I', 'H']
        x = np.array([row.split()[1:] for row in lines], dtype=float)/nist.BOHR
        calls.append(folder)
        q = offset+.03*np.sum((x[0]-x[1])**2)
        (folder/'ceh.json').write_text(json.dumps(dict(version='0.8.0', charges=[q, 1.-q])))
        return SimpleNamespace(returncode=0, stdout='')

    monkeypatch.setattr(external.subprocess, 'run', run)
    monkeypatch.setattr(draco_data, 'parameters', lambda *a: (EXAMPLE, None))
    monkeypatch.setenv('ELECTROLITES_XTB', 'missing')
    provider = draco.Draco.from_archive(charges='ceh', tblite='python', step=.0005)
    _, response = provider(mol)
    assert len(calls) == 1
    assert abs(response(np.ones(2))).max() > 1.e-4
    response(np.array([1., -1.]))
    assert len(calls) == 13
    x = mol.atom_coords()
    q, pull = provider.charges([53, 1], x, 1, spin=-1)
    d = x[0]-x[1]
    x[:] = 0.
    assert q[0] == pytest.approx(offset+.03*d@d, abs=1.e-14, rel=0.)
    np.testing.assert_allclose(pull([1., 0.]), np.array([.06*d, -.06*d]), atol=1.e-12, rtol=0.)
    np.testing.assert_allclose(pull([1., 1.]), 0., atol=1.e-12)
    assert len(calls) == len(set(calls)) == 26
    assert all(not p.exists() for p in calls)


@pytest.mark.parametrize('bad', [None, [], dict(version='0.4.0', charges=[0.]),
                                 dict(version='0.8.0'), dict(version='0.8.0', charges=[np.nan]),
                                 dict(version='0.8.0', charges=[0., 0.]),
                                 dict(version='0.8.0', charges=[1.])])
def test_tblite_output_guards(monkeypatch, bad):
    def run(cmd, cwd, **kw):
        if bad is not None:
            (Path(cwd)/'ceh.json').write_text(json.dumps(bad))
        return SimpleNamespace(returncode=0, stdout='')

    monkeypatch.setattr(external.subprocess, 'run', run)
    with pytest.raises(RuntimeError if bad is None else ValueError, match='tblite'):
        external.TBLiteCharges('x', .001)([1], np.zeros((1, 3)), 0, spin=1)


def test_tblite_options():
    with pytest.raises(ValueError, match='positive'):
        external.TBLiteCharges('missing', 0.)
    with pytest.raises(ValueError, match='positive'):
        external.XTBCharges('missing', .001, timeout=np.inf)
    with pytest.raises(ValueError, match='choose'):
        draco.Draco.from_archive(charges='ceh', xtb='a', tblite='b')
    with pytest.raises(ValueError, match='choose'):
        draco.Draco.from_archive(tblite='a')
    with pytest.raises(ValueError, match='supplies its own'):
        draco.attach(None, charges='ceh', executable='a', tblite='b')
    with pytest.raises(FileNotFoundError, match='TBLITE'):
        draco.Draco.from_archive(charges='ceh', tblite='no-such-binary')


def _check_direction(mol, build, tol, step=.004, outer=.002, order=2):
    target = build(mol)
    h = draco_hessian.analyze(target, method='gradient', step=outer, order=order)
    x = mol.atom_coords()
    direction = np.random.default_rng(888).normal(size=x.shape)
    direction /= np.linalg.norm(direction)
    p, m, pp, mm = (_values(build(mol.set_geom_(x+k*step*direction, unit='Bohr',
                                                inplace=False))) for k in (1., -1., 2., -2.))
    fd = (8.*(p-m)-pp+mm)/(12.*step)
    d2 = (16.*(p[0]+m[0])-pp[0]-mm[0]-30.*float(target.energy_tot()))/(12.*step**2)
    hv = np.einsum('abxy,by->ax', h['hessian'], direction)
    assert abs((h['gradient']*direction).sum()-fd[0]) < 3.e-7
    assert abs((hv*direction).sum()-d2) < tol
    assert abs(hv.ravel()-fd[1:-3]).max() < 1.e-5
    assert abs(np.einsum('axy,ax->y', h['dipole_derivative'], direction)-fd[-3:]).max() < 1.e-5
    assert h['minimum_overlap'] > .999
    return h


def _converge(mf):
    mf.run(conv_tol=1.e-13, conv_tol_grad=1.e-9, max_cycle=350)
    assert mf.converged
    return mf


def test_synthetic_open_shell(synthetic):
    provider, calls = synthetic
    mol = gto.M(atom=RADICAL, basis='sto-3g', spin=3, verbose=0)

    def build(m):
        return _converge(moist.attach(scf.UHF(m), cavity='ISWIG', radii=provider,
                                      point_potential=True, lebedev_order=11))

    _check_direction(mol, build, 5.e-6, step=.0015, outer=.0005, order=4)
    assert {row[:3] for row in calls} == {(0, 3, False), (0, 3, True)}


@pytest.mark.parametrize('low,high', [('nh2', 'nh24'), ('ch2', 'ch23')])
@pytest.mark.parametrize('program', ['XTB', 'TBLITE'])
def test_multiplet_and_jacobian(low, high, program):
    if not os.getenv('ELECTROLITES_'+program):
        pytest.skip('optional '+program)
    cls = external.XTBCharges if program == 'XTB' else external.TBLiteCharges
    provider = cls(external.program(None, program), .0005)
    q = []
    for name in (low, high):
        charge, mult, atoms = MOLECULES[name]
        mol = gto.M(atom=atoms, basis='sto-3g', charge=charge, spin=mult-1, verbose=0)
        z, x = mol.atom_charges(), mol.atom_coords()
        values, pull = provider(z, x, charge, spin=mol.spin)
        q.append(values)
        v = np.random.default_rng(888).normal(size=x.shape)
        v /= np.linalg.norm(v)
        step = .002
        p, m, pp, mm = (provider(z, x+k*step*v, charge, spin=-mol.spin)[0]
                        for k in (1., -1., 2., -2.))
        ref = (8.*(p-m)-pp+mm)/(12.*step)
        jac = np.array([pull(row) for row in np.eye(mol.natm)])
        assert abs(np.einsum('iax,ax->i', jac, v)-ref).max() < 1.e-5
        assert abs(jac.sum(axis=0)).max() < 2.e-6
    assert abs(q[0]-q[1]).max() > .08


@pytest.mark.parametrize('program', ['XTB', 'TBLITE'])
def test_fitted_open_shell(program):
    path = os.getenv('ELECTROLITES_'+program)
    if not path or not draco_data.archive_path().is_file():
        pytest.skip('optional CEH and DRACO data')
    mol = gto.M(atom=RADICAL, basis='sto-3g', spin=1, verbose=0)

    def build(m):
        return _converge(draco.attach(scf.UHF(m), charges='ceh', step=.002,
                                      **{program.lower(): path}))

    _check_direction(mol, build, 6.e-5)
