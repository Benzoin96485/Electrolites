"""Native GFN energy, derivatives, spin and degenerate occupation checks."""
from importlib.util import find_spec
import json

import numpy as np
from pyscf import gto
import pytest

from benchmarks import gfn_fod, gfn_parameters
from electrolites import gfn_data, xtb


GAS = json.loads(gfn_parameters.ARCHIVE.read_text())
FOD = json.loads(gfn_fod.ARCHIVE.read_text())


def system(name, rotation=None, translation=None):
    q, mult, geom = gfn_parameters.MOLECULES[name]
    rows = [row.split() for row in geom.split(';')]
    xyz = np.array([r[1:] for r in rows], float)/gfn_parameters.BOHR
    if rotation is not None:
        xyz = xyz@rotation
    if translation is not None:
        xyz = xyz+translation
    return gto.M(atom=list(zip([r[0] for r in rows], xyz)), charge=q,
                 spin=mult-1, unit='Bohr', basis=[[0, [1., 1.]]], verbose=0)


def require_data():
    if not gfn_data.archive_path().is_file():
        pytest.skip('use python -m electrolites.gfn_data --download for optional data')


@pytest.fixture
def gfn():
    for dep in ('torch', 'dxtb', 'tad_mctc', 'tad_dftd4', 'dftd3'):
        if find_spec(dep) is None:
            pytest.skip('install electrolites[gfn]')
    from electrolites.gfn import GFN
    return GFN


def test_archive_consistency():
    assert set(FOD) == {f'{m}_{n}_{t}' for m, n, t in gfn_fod.cases()}
    assert len(FOD) == 36
    for method, name, t in gfn_fod.cases():
        r = FOD[f'{method}_{name}_{t}']
        nval = {'water': 8, 'fecl2': 22, 'oh': 7}[name]
        assert abs(sum(r['fod_charge_column'])+r['fod']-nval) < 3.e-6
        if r['fod_by_spin']:
            assert abs(sum(r['fod_by_spin'])-r['fod']) < 2.e-6
        key = f'{method}_{name}'
        if t == 300 and key in GAS:
            assert abs(r['energy']-GAS[key]['modes']['builtin']['energy']) < 1.e-9


def test_data_requires_verified_archive(tmp_path, monkeypatch):
    p = tmp_path/'archive'
    monkeypatch.setenv('ELECTROLITES_TBLITE_DATA', str(p))
    with pytest.raises(FileNotFoundError, match='download'):
        gfn_data.spin_constants()
    p.write_bytes(b'invalid')
    with pytest.raises(ValueError, match='SHA256'):
        gfn_data.spin_constants()
    with pytest.raises(ValueError, match='SHA256'):
        gfn_data.download()
    assert p.read_bytes() == b'invalid'


@pytest.mark.parametrize('key', list(GAS))
def test_gas(gfn, key):
    method, name = key.split('_')
    sp = method.startswith('sp')
    if sp:
        require_data()
    ref = GAS[key]['modes']['builtin']
    mf = gfn(system(name), int(method[-1]), spin_polarized=sp).run()
    assert mf.converged and mf.residual < mf.conv_tol
    assert abs(mf.e_tot-ref['energy']) < 1.7e-8
    assert abs(sum(mf.components.values())-mf.e_tot) < 1.e-13
    grad = mf.gradient()
    np.testing.assert_allclose(grad, ref['gradient'], atol=1.e-8, rtol=0)
    np.testing.assert_allclose(grad.sum(0), 0., atol=2.e-12)
    np.testing.assert_allclose(np.cross(mf.xyz, grad).sum(0), 0., atol=3.e-9)
    pop = np.array(ref['populations'])
    np.testing.assert_allclose(mf.charges, pop[:, 0], atol=6.e-7, rtol=0)
    if sp:
        np.testing.assert_allclose(mf.spins, pop[:, 1], atol=1.e-6, rtol=0)
    occ, eps = np.moveaxis(np.array(ref['orbitals']), -1, 0)
    np.testing.assert_allclose(np.atleast_2d(mf.mo_energy), eps, atol=6.e-7, rtol=0)
    np.testing.assert_allclose(np.atleast_2d(mf.mo_occ), occ, atol=6.e-5, rtol=0)
    dm, s = mf.make_rdm1(spin_resolved=True), mf.get_ovlp()
    np.testing.assert_allclose(np.einsum('sij,ij->s', dm, s), mf.nelec, atol=1.e-11, rtol=0)
    np.testing.assert_allclose(mf.get_fock()@mf.mo_coeff, (s@mf.mo_coeff)*mf.mo_energy[..., None, :],
                               atol=1.e-11, rtol=0)


@pytest.mark.parametrize('key', list(FOD))
def test_temperatures(gfn, key):
    method, name, temp = key.split('_')
    sp = method.startswith('sp')
    if sp:
        require_data()
    mf = gfn(system(name), int(method[-1]), temperature=int(temp), spin_polarized=sp).run()
    r = FOD[key]
    assert abs(mf.e_tot-r['energy']) < 9.e-8
    np.testing.assert_allclose(mf.gradient(), r['gradient'], atol=4.e-8, rtol=0)
    density, s = mf.fod(), mf.get_ovlp()
    trace = np.einsum('...ij,ij->...', density, s)
    assert abs(trace.sum()-r['fod']) < 2.e-5
    if r['fod_by_spin']:
        np.testing.assert_allclose(trace, r['fod_by_spin'], atol=2.e-5, rtol=0)
    ao = (density.reshape(-1, *s.shape).sum(0)*s).sum(1)
    atom = np.bincount(mf.basis.ao_atom, ao)
    val = np.bincount(mf.basis.atom, mf.basis.refs)
    np.testing.assert_allclose(val-atom, r['fod_charge_column'], atol=2.e-5, rtol=0)
    if name == 'oh' and method.endswith('2'):
        assert (mf.initial_energy is not None) == (int(temp) < 500)
        if int(temp) == 300:
            assert abs(mf.initial_energy-mf.e_tot-.000282704) < 2.e-10


@pytest.mark.parametrize('sp', [False, True])
def test_degenerate_oh(gfn, sp):
    if sp:
        require_data()
    mol = system('oh')
    a = gfn(mol, 2, spin_polarized=sp, resolve_degeneracy=False).run()
    b = gfn(mol, 2, spin_polarized=sp).run()
    assert a.residual < 1.e-10 and b.residual < 1.e-10
    np.testing.assert_allclose(a.occupations[1, 2:4], .5, atol=1.e-9)
    np.testing.assert_allclose(b.occupations[1, 2:4], [.94364519, .05635481], atol=1.e-7)
    assert abs(a.e_tot-b.initial_energy) < 1.e-12
    restart = gfn(mol, 2, spin_polarized=sp).run(b.make_rdm1())
    assert abs(restart.e_tot-b.e_tot) < 1.e-12
    np.testing.assert_allclose(a.gradient(), b.gradient(), atol=1.e-10, rtol=0)


@pytest.mark.parametrize('name', ['water', 'scf3', 'agcl', 'cuh', 'ticl4', 'fecl2', 'znh2', 'auf'])
def test_gfn1_expansions(gfn, name):
    require_data()
    pytest.importorskip('tblite.library')
    mol = system(name)
    ref = xtb.run(mol, 1, grad=True, accuracy=.001)
    shared = gfn(mol, 1, expansion='shared').run()
    assert abs(shared.e_tot-ref.energy) < 3.e-10
    np.testing.assert_allclose(shared.gradient(), ref.gradient, atol=1.e-9, rtol=0)
    np.testing.assert_allclose(shared.dipole(), ref.dipole, atol=3.e-8, rtol=0)
    separate = GAS['GFN1_'+name]['modes']['builtin']['energy']
    if name == 'scf3':
        assert 1.28e-5 < ref.energy-separate < 1.30e-5
    elif name in ('water', 'auf'):
        assert abs(ref.energy-separate) < 1.e-9


@pytest.mark.parametrize('i,name,spin,temp', [
    (1, 'water', False, 300.), (1, 'agcl', False, 300.),
    (2, 'ticl4', False, 300.), (2, 'cuhp', True, 300.),
    (1, 'fecl2', True, 5000.), (2, 'fecl2', False, 5000.), (2, 'oh', True, 300.)])
def test_cartesian_gradient(gfn, i, name, spin, temp):
    if spin:
        require_data()
    mol = system(name)
    kw = dict(spin_polarized=spin, temperature=temp, conv_tol=1.e-11)
    x = mol.atom_coords()
    v = np.random.default_rng(1974).normal(size=x.shape)
    v /= np.linalg.norm(v)
    mf = gfn(mol, i, **kw).run()
    def energy(h):
        moved = mol.set_geom_(x+h*v, unit='Bohr', inplace=False)
        return gfn(moved, i, **kw).kernel()
    h = 2.e-4
    numeric = (8*(energy(h)-energy(-h))-energy(2*h)+energy(-2*h))/(12*h)
    assert abs(numeric-np.sum(v*mf.gradient())) < 3.e-9


@pytest.mark.parametrize('i', [1, 2])
def test_invariance_and_charge(gfn, i):
    q, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(3, 3)))
    shift = np.array([3., 10., -5.])
    a = gfn(system('cuhp'), i).run()
    b = gfn(system('cuhp', q, shift), i).run()
    assert abs(a.e_tot-b.e_tot) < 1.e-11
    np.testing.assert_allclose(b.gradient(), a.gradient()@q, atol=1.e-10, rtol=0)
    np.testing.assert_allclose(b.dipole(), a.dipole()@q+shift, atol=1.e-10, rtol=0)


@pytest.mark.parametrize('i', [1, 2])
def test_one_electron(gfn, i):
    mol = gto.M(atom='H 0 0 0', spin=1, verbose=0)
    mf = gfn(mol, i).run()
    assert abs(mf.e_tot-mf.params['element']['H']['levels'][0]/27.21138505) < 1.e-11
    np.testing.assert_allclose(mf.get_ovlp(), np.eye(mf.basis.nao), atol=1.e-12)
    np.testing.assert_allclose(mf.gradient(), 0., atol=1.e-14)


def test_json_and_scanner(gfn, tmp_path):
    mol = system('water')
    mf = gfn(mol, 1).run()
    p = tmp_path/'custom.json'
    from electrolites.gfn_parameters import write_parameters
    mf.params['element']['O']['levels'][0] += .1
    with pytest.raises(RuntimeError, match='rerun'):
        mf.gradient()
    write_parameters(p, 1, mf.params)
    changed = gfn(mol, 1, parameters=p).run()
    assert abs(mf.e_tot-changed.e_tot) > .001
    result = xtb.run(mol, 1, backend='native', grad='central')
    assert result.backend == 'native'
    assert abs(result.energy-mf.e_tot) < 1.e-12
    analytic = xtb.run(mol, 1, backend='native', grad=True)
    np.testing.assert_allclose(result.gradient, analytic.gradient, atol=2.e-8, rtol=0)
    assert analytic.gradient_method == 'analytic'
    assert result.gradient_method == 'central'


def test_guards(gfn):
    m = system('water')
    for kw in [dict(gfn=0), dict(spin_polarized='yes'), dict(device='meta'),
               dict(gfn=2, expansion='shared'), dict(resolve_degeneracy=2)]:
        with pytest.raises(ValueError):
            gfn(m, **kw)
    for kw in [dict(backend='native', gfn=0, spin_polarized=True),
               dict(backend='native', executable='xtb'),
               dict(backend='tblite', device='cuda')]:
        with pytest.raises(ValueError):
            xtb.run(m, **kw)
    with pytest.raises(ValueError, match='density'):
        gfn(m).kernel(np.zeros((3, 3)))
    mf = gfn(m, max_cycle=1)
    with pytest.raises(RuntimeError, match='did not converge'):
        mf.run()
    with pytest.raises(RuntimeError, match='converged'):
        mf.gradient()
    mf.max_cycle = 250
    mf.run()
    m.set_geom_(m.atom_coords()*1.1, unit='Bohr')
    with pytest.raises(RuntimeError, match='rerun'):
        mf.gradient()


@pytest.mark.parametrize('i,name,sp', [(1, 'scf3', False), (2, 'water', False),
                                         (1, 'cuhp', True), (2, 'oh', True),
                                         (2, 'fecl2', True)])
def test_cuda(gfn, i, name, sp):
    import torch
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    if sp:
        require_data()
    mol = system(name)
    cpu = gfn(mol, i, spin_polarized=sp).run()
    gpu = gfn(mol, i, spin_polarized=sp, device='cuda').run()
    assert gpu._model.h.is_cuda
    assert abs(cpu.e_tot-gpu.e_tot) < 1.e-11
    np.testing.assert_allclose(cpu.gradient(), gpu.gradient(), atol=1.e-9, rtol=0)
    np.testing.assert_allclose(cpu.spins, gpu.spins, atol=1.e-9, rtol=0)


def test_halogen_and_three_body(gfn):
    require_data()
    pytest.importorskip('tblite.library')
    mol = gto.M(atom='H 0 0 -1.41; Br 0 0 0; O .12 -.34 2.8; '
                'H .83 .21 3.1; H -.63 .12 3.27', verbose=0)
    for i in (1, 2):
        mf = gfn(mol, i, expansion='shared' if i == 1 else 'separate').run()
        if i == 1:
            assert mf.components['halogen'] < -1.e-3
        else:
            assert abs(mf.components['atm']) > 1.e-10
        ref = xtb.run(mol, i, grad=True, accuracy=.001)
        assert abs(mf.e_tot-ref.energy) < 1.e-9
        np.testing.assert_allclose(mf.gradient(), ref.gradient, atol=1.e-8, rtol=0)


def test_lanthanum_fluoride(gfn):
    mol = gto.M(atom='La 0 0 0; F .05 .03 2.05; F 0 1.8 -1.03; F 0 -1.8 -1.03',
                basis=[[0, [1., 1.]]], verbose=0)
    mf = gfn(mol, 1).run()
    assert mf.cycles <= mf.max_cycle
    # Independent tblite 0.8 reference, separate 6s and 6p contractions.
    assert abs(mf.e_tot + 16.237565154427354) < 1.e-9
    assert abs(mf.charges[0]-1.1901388125) < 1.e-6


def test_fock_derivative(gfn):
    """Vary an off-stationary density, including spin and all multipoles."""
    require_data()
    mf = gfn(system('cuhp'), spin_polarized=True).run()
    m = mf._model
    rng = np.random.default_rng(3)
    dm = mf.make_rdm1()

    def pert():
        u = rng.normal(size=dm.shape)
        return m.value(.5*(u+u.swapaxes(-2, -1)))

    d, v = m.value(dm)+.005*pert(), pert()
    f = m.fock(m.populations(d))

    def e(h):
        return float(sum(m.energy(d+h*v).values()))

    h = 2.e-5
    diff = (8*(e(h)-e(-h))-e(2*h)+e(-2*h))/(12*h)
    assert abs(diff-float((f*v).sum())) < 1.e-9


def test_cuh2_mixer_archive():
    from benchmarks import gfn_cuh2 as cu
    d = json.loads(cu.ARCHIVE.read_text())
    assert len(d) == 60
    assert set(d) == {f'{k}_{mode}' for k, mode in cu.cases()}
    assert {k for k, r in d.items() if not r['converged']} == {'5_tight', '5_tightstd'}
    a, b = d['0_tight'], d['0_tightstd']
    for k in range(4):
        assert abs(d[f'{k}_tight']['energy']-a['energy']) < 5.e-11
        assert abs(d[f'{k}_tightstd']['energy']-b['energy']) < 5.e-11
        assert abs(d[f'{k}_minimal']['energy']-d[f'{k}_print']['energy']) < 5.e-11
    assert a['gap'] < -.46 and b['gap'] > .29
    assert a['energy']-b['energy'] > 2.14
    for step, g in cu.derivatives(d, 'tight'):
        assert abs(g+3.015) < .002
        assert abs(g-a['gradient'][1][2]) > 2.92
    for step, g in cu.derivatives(d, 'tightstd'):
        assert abs(g-b['gradient'][1][2]) < 5.e-7


def test_cuh2_orbitals(gfn):
    from benchmarks import gfn_alpb, gfn_cuh2 as cu
    d = json.loads(cu.ARCHIVE.read_text())
    a, b = d['0_tight'], d['0_tightstd']
    mf = gfn(gfn_alpb.molecule('startup', 'cuh2')).run()
    assert abs(mf.e_tot-b['energy']) < 3.e-9
    np.testing.assert_allclose(mf.gradient(), b['gradient'], atol=2.e-9, rtol=0)
    np.testing.assert_allclose(mf.charges, b['charges'], atol=6.e-7, rtol=0)
    high, low = (cu.rebuild(mf, r) for r in (a, b))
    assert high['metric_error'] < 2.e-6 and low['metric_error'] < 2.e-6
    assert abs(high['energy']-a['energy']) > .86
    assert abs(low['energy']-b['energy']) < 3.e-9
    assert abs(high['q_cu']-a['charges'][0]) > .42
    assert abs(low['q_cu']-b['charges'][0]) < 2.e-6
    assert high['fock_error'] > .37
    assert low['fock_error'] < 6.e-7
